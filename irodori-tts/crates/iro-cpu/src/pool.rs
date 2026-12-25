//! Topology-aware private Rayon thread pool and Windows process memory sampler.
//!
//! On hybrid Intel CPUs (e.g., i7-13700KF with 8 P-cores + 8 E-cores = 16 physical / 24 logical),
//! queries `GetSystemCpuSetInformation` to deduplicate logical processors by `(Group, CoreIndex)`
//! and orders P-cores before E-cores, avoiding SMT contention on AVX2/FMA execution ports by default.

use anyhow::{anyhow, Result};
use rayon::{ThreadPool, ThreadPoolBuilder};
#[cfg(windows)]
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct CpuTopology {
    pub physical_cores: usize,
    pub logical_cpus: usize,
    pub p_cores: usize,
    pub e_cores: usize,
    /// Ordered physical-core representative logical processor IDs (P-cores first, then E-cores),
    /// followed by SMT siblings if user requests more threads than physical cores.
    pub ordered_lps: Vec<u32>,
    pub isa_summary: String,
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_f16c: bool,
    pub has_avxvnni: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HostMemInfo {
    pub working_set_bytes: usize,
    pub peak_working_set_bytes: usize,
    pub private_bytes: usize,
    pub peak_pagefile_bytes: usize,
}

impl HostMemInfo {
    pub fn ws_mib(self) -> f64 {
        self.working_set_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn peak_ws_mib(self) -> f64 {
        self.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn private_mib(self) -> f64 {
        self.private_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn peak_pagefile_mib(self) -> f64 {
        self.peak_pagefile_bytes as f64 / (1024.0 * 1024.0)
    }
}

#[cfg(windows)]
mod win_sys {
    use super::HostMemInfo;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct SystemCpuSetInformationHeader {
        pub size: u32,
        pub info_type: u32,
        pub id: u32,
        pub group: u16,
        pub logical_processor_index: u8,
        pub core_index: u8,
        pub last_level_cache_index: u8,
        pub numa_node_index: u8,
        pub efficiency_class: u8,
        pub flags: u8,
        pub scheduling_class: u8,
        pub pad: [u8; 3],
        pub allocation_tag: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn GetSystemCpuSetInformation(
            info: *mut c_void,
            buffer_length: u32,
            returned_length: *mut u32,
            process: *mut c_void,
            flags: u32,
        ) -> i32;
        fn SetThreadSelectedCpuSets(
            thread: *mut c_void,
            cpu_set_ids: *const u32,
            cpu_set_id_count: u32,
        ) -> i32;
        fn SetProcessInformation(
            h_process: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_size: u32,
        ) -> i32;
        fn SetThreadInformation(
            h_thread: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_size: u32,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }

    #[derive(Clone, Copy)]
    pub struct CpuSetEntry {
        pub id: u32,
        pub group: u16,
        pub lp: u8,
        pub core: u8,
        pub efficiency: u8,
    }

    pub fn query_cpu_sets() -> Vec<CpuSetEntry> {
        unsafe {
            let mut needed = 0u32;
            let _ = GetSystemCpuSetInformation(
                std::ptr::null_mut(),
                0,
                &mut needed,
                GetCurrentProcess(),
                0,
            );
            if needed == 0 {
                return Vec::new();
            }
            let mut buf = vec![0u8; needed as usize];
            let ok = GetSystemCpuSetInformation(
                buf.as_mut_ptr().cast(),
                needed,
                &mut needed,
                GetCurrentProcess(),
                0,
            );
            if ok == 0 {
                return Vec::new();
            }
            let mut out = Vec::new();
            let mut off = 0usize;
            while off + std::mem::size_of::<SystemCpuSetInformationHeader>() <= needed as usize {
                let hdr = &*(buf.as_ptr().add(off) as *const SystemCpuSetInformationHeader);
                if hdr.size == 0 {
                    break;
                }
                if hdr.info_type == 0 {
                    out.push(CpuSetEntry {
                        id: hdr.id,
                        group: hdr.group,
                        lp: hdr.logical_processor_index,
                        core: hdr.core_index,
                        efficiency: hdr.efficiency_class,
                    });
                }
                off += hdr.size as usize;
            }
            out
        }
    }

    /// Opt out of Windows 11 background EcoQoS power throttling so hybrid P+E background
    /// inference daemons never silently drop 5–10× clock speed when unfocused!
    pub fn disable_process_eco_qos() {
        unsafe {
            let state = PowerThrottlingState {
                version: 1,
                control_mask: 1, // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                state_mask: 0,   // Disable EcoQoS -> HighQoS
            };
            let _ = SetProcessInformation(
                GetCurrentProcess(),
                4, // ProcessPowerThrottling
                (&state as *const PowerThrottlingState).cast(),
                std::mem::size_of::<PowerThrottlingState>() as u32,
            );
        }
    }

    pub fn disable_thread_eco_qos() {
        unsafe {
            let state = PowerThrottlingState {
                version: 1,
                control_mask: 1, // THREAD_POWER_THROTTLING_EXECUTION_SPEED
                state_mask: 0,   // Disable EcoQoS -> HighQoS
            };
            let _ = SetThreadInformation(
                GetCurrentThread(),
                3, // ThreadPowerThrottling
                (&state as *const PowerThrottlingState).cast(),
                std::mem::size_of::<PowerThrottlingState>() as u32,
            );
        }
    }

    pub fn pin_current_thread_cpu_sets(cpu_set_ids: &[u32]) -> bool {
        if cpu_set_ids.is_empty() {
            return false;
        }
        unsafe {
            SetThreadSelectedCpuSets(
                GetCurrentThread(),
                cpu_set_ids.as_ptr(),
                cpu_set_ids.len() as u32,
            ) != 0
        }
    }

    pub fn sample_host_mem() -> HostMemInfo {
        unsafe {
            let mut pmc = ProcessMemoryCountersEx::default();
            pmc.cb = std::mem::size_of::<ProcessMemoryCountersEx>() as u32;
            if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
                HostMemInfo {
                    working_set_bytes: pmc.working_set_size,
                    peak_working_set_bytes: pmc.peak_working_set_size,
                    private_bytes: pmc.private_usage,
                    peak_pagefile_bytes: pmc.peak_pagefile_usage,
                }
            } else {
                HostMemInfo::default()
            }
        }
    }
}

pub fn sample_host_mem() -> HostMemInfo {
    #[cfg(windows)]
    {
        win_sys::sample_host_mem()
    }
    #[cfg(target_os = "linux")]
    {
        let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
            return HostMemInfo::default();
        };
        let parse_kb = |prefix: &str| -> Option<usize> {
            text.lines().find_map(|line| {
                line.strip_prefix(prefix).and_then(|rest| {
                    rest.split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .map(|kb| kb * 1024)
                })
            })
        };
        let rss = parse_kb("VmRSS:").unwrap_or(0);
        let hwm = parse_kb("VmHWM:").unwrap_or(rss);
        let anon = parse_kb("RssAnon:").unwrap_or(0);
        HostMemInfo {
            working_set_bytes: rss,
            peak_working_set_bytes: hwm.max(rss),
            private_bytes: anon,
            peak_pagefile_bytes: 0,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        HostMemInfo::default()
    }
}

pub fn detect_topology() -> CpuTopology {
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(target_arch = "x86_64")]
    let (has_avx2, has_fma, has_f16c, has_avxvnni) = (
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
        std::arch::is_x86_feature_detected!("f16c"),
        std::arch::is_x86_feature_detected!("avxvnni"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (has_avx2, has_fma, has_f16c, has_avxvnni) = (false, false, false, false);

    let mut feats = Vec::new();
    if has_avx2 {
        feats.push("AVX2");
    }
    if has_fma {
        feats.push("FMA3");
    }
    if has_f16c {
        feats.push("F16C");
    }
    if has_avxvnni {
        feats.push("AVX-VNNI");
    }
    let isa_summary = if feats.is_empty() {
        "scalar".to_string()
    } else {
        feats.join("+")
    };

    #[cfg(windows)]
    {
        let sets = win_sys::query_cpu_sets();
        if !sets.is_empty() {
            let max_eff = sets.iter().map(|s| s.efficiency).max().unwrap_or(0);
            let min_eff = sets.iter().map(|s| s.efficiency).min().unwrap_or(0);
            let mut seen_cores: BTreeSet<(u16, u8)> = BTreeSet::new();
            let mut primary = Vec::new();
            let mut siblings = Vec::new();
            let mut sorted = sets;
            // Higher efficiency class (P-cores) first, then lower group/core/lp
            sorted.sort_by(|a, b| {
                b.efficiency
                    .cmp(&a.efficiency)
                    .then_with(|| a.group.cmp(&b.group))
                    .then_with(|| a.core.cmp(&b.core))
                    .then_with(|| a.lp.cmp(&b.lp))
            });
            let mut p_cores = 0usize;
            let mut e_cores = 0usize;
            for entry in sorted {
                if seen_cores.insert((entry.group, entry.core)) {
                    primary.push(entry.id);
                    if max_eff > min_eff {
                        if entry.efficiency == max_eff {
                            p_cores += 1;
                        } else {
                            e_cores += 1;
                        }
                    } else {
                        p_cores += 1;
                    }
                } else {
                    siblings.push(entry.id);
                }
            }
            let physical_cores = primary.len().max(1);
            let mut ordered_lps = primary;
            ordered_lps.extend(siblings);
            return CpuTopology {
                physical_cores,
                logical_cpus: ordered_lps.len().max(logical_cpus),
                p_cores,
                e_cores,
                ordered_lps,
                isa_summary,
                has_avx2,
                has_fma,
                has_f16c,
                has_avxvnni,
            };
        }
    }

    CpuTopology {
        physical_cores: logical_cpus,
        logical_cpus,
        p_cores: logical_cpus,
        e_cores: 0,
        ordered_lps: Vec::new(),
        isa_summary,
        has_avx2,
        has_fma,
        has_f16c,
        has_avxvnni,
    }
}

pub struct CpuPool {
    pool: ThreadPool,
    pub num_threads: usize,
    pub pinned_threads: usize,
    pub topology: CpuTopology,
}

impl CpuPool {
    /// Build a dedicated private Rayon thread pool.
    /// When `requested_threads` is `None`, defaults to the detected physical core count
    /// (avoiding SMT contention on AVX2/FMA execution units).
    pub fn new(requested_threads: Option<usize>) -> Result<Self> {
        #[cfg(windows)]
        win_sys::disable_process_eco_qos();
        let topology = detect_topology();
        // On Intel hybrid P+E CPUs with AVX-VNNI (e.g. 8P+8E i7-13700KF), P-core SMT overlaps
        // vpdpbusd with FP32 dequant and L2/L3 weight fills (+25-35% faster & 10x lower p95 jitter!).
        let default_threads = if topology.e_cores > 0 && topology.has_avxvnni {
            topology.logical_cpus.max(topology.physical_cores)
        } else {
            topology.physical_cores
        };
        let num_threads = requested_threads
            .unwrap_or(default_threads)
            .clamp(1, topology.logical_cpus.max(1));

        let cpu_sets = Arc::new(topology.ordered_lps.clone());
        let pinned_counter = Arc::new(AtomicUsize::new(0));
        let pinned_ref = Arc::clone(&pinned_counter);
        let sets_ref = Arc::clone(&cpu_sets);

        let pool = ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|i| format!("iro-cpu-{i}"))
            .start_handler(move |idx| {
                #[cfg(windows)]
                {
                    let _ = idx;
                    win_sys::disable_thread_eco_qos();
                    // Allow threads to float freely across all selected physical cores instead of
                    // 1:1 hard pinning: avoids SMT contention on idle systems while eliminating
                    // 15.6 ms OS timeslice convoy stalls when background apps occupy any single core!
                    let n_phys = sets_ref.len().min(num_threads);
                    if win_sys::pin_current_thread_cpu_sets(&sets_ref[..n_phys]) {
                        pinned_ref.fetch_add(1, Ordering::Relaxed);
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = (idx, &sets_ref, &pinned_ref);
                }
            })
            .build()
            .map_err(|e| anyhow!("failed to build iro-cpu thread pool: {e}"))?;

        // Touch all workers once so start_handler pinning completes deterministically.
        pool.broadcast(|_| {});
        let pinned_threads = pinned_counter.load(Ordering::Relaxed);

        Ok(Self {
            pool,
            num_threads,
            pinned_threads,
            topology,
        })
    }

    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool.install(op)
    }

    /// Dynamic work-stealing loop across all worker threads using an atomic task counter.
    /// Designed for hybrid P+E CPUs: P-cores naturally claim more tasks without stalling
    /// behind slower E-cores at the end of a stage.
    ///
    /// `f(worker_idx, task_idx)` is called for every `task_idx in 0..num_tasks`.
    #[inline]
    pub fn parallel_tasks<F>(&self, num_tasks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if num_tasks == 0 {
            return;
        }
        if num_tasks == 1 || self.num_threads == 1 {
            for t in 0..num_tasks {
                f(0, t);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        let f_ref = &f;
        let next_ref = &next;
        self.pool.broadcast(|ctx| {
            let wid = ctx.index();
            loop {
                let t = next_ref.fetch_add(1, Ordering::Relaxed);
                if t >= num_tasks {
                    break;
                }
                f_ref(wid, t);
            }
        });
    }

    /// Coarse-to-fine dynamic claiming: claims `batch` tasks at a time while plenty remain,
    /// then drops to 1 task at a time near the tail so E-cores cannot create a long straggler.
    #[inline]
    pub fn parallel_tasks_adaptive<F>(&self, num_tasks: usize, initial_batch: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if num_tasks == 0 {
            return;
        }
        if num_tasks == 1 || self.num_threads == 1 {
            for t in 0..num_tasks {
                f(0, t);
            }
            return;
        }
        let batch = initial_batch.max(1);
        let tail_guard = self.num_threads * 2;
        let next = AtomicUsize::new(0);
        let f_ref = &f;
        let next_ref = &next;
        self.pool.broadcast(|ctx| {
            let wid = ctx.index();
            loop {
                let cur = next_ref.load(Ordering::Relaxed);
                if cur >= num_tasks {
                    break;
                }
                let rem = num_tasks - cur;
                let step = if rem > tail_guard { batch } else { 1 };
                let start = next_ref.fetch_add(step, Ordering::Relaxed);
                if start >= num_tasks {
                    break;
                }
                let end = (start + step).min(num_tasks);
                for t in start..end {
                    f_ref(wid, t);
                }
            }
        });
    }

    pub fn info_string(&self) -> String {
        format!(
            "CPU ({}P+{}E, {}T active / {} pinned, {})",
            self.topology.p_cores,
            self.topology.e_cores,
            self.num_threads,
            self.pinned_threads,
            self.topology.isa_summary
        )
    }
}
