//! High-performance CPU GEMM & 1D Convolution kernels (AVX2 + FMA3 + F16C).
//!
//! Layout convention:
//! - Activations `X`: row-major `[M, K]` f32 (time-major `[T, C]` for audio).
//! - Packed weights `W[N, K]`: blocked `[n_blocks, K, 16]` where `n_blocks = N.div_ceil(16)`,
//!   with tail columns in the last block zero-padded.
//! - Output `Y`: row-major `[M, N]` f32.
//!
//! Includes:
//! - Route B reference GEMM (`gemm 0.19.0`, single-threaded per tile)
//! - Route A hand-tuned AVX2+FMA3 `6x16` microkernels for `F32`, `Bf16`, `F16`, and `I8Wo`
//! - Zero-im2col implicit 7-tap dilated Conv1d (`conv1d_k7_implicit`) with fused bias + optional Snake1d
//! - Zero-col2im direct polyphase ConvTranspose1d (`conv_transpose_polyphase`)
//! - Fused Conv1d k=1 + bias + optional residual add (`conv1d_k1`)
//! - Fused AVX2 Snake1d + mono k=7 + tanh (`conv7_mono_tanh`)

use crate::math::{round_bf16, silu_f32};
#[cfg(target_arch = "x86_64")]
use crate::math::{round_bf16_vec8_avx2, silu_vec8_avx2, sum_sq_row_avx2};
use crate::pool::CpuPool;
use crate::snake::{
    snake1d_bias_inv_row, snake1d_bias_row, snake1d_inv_row, snake1d_row, snake_scalar,
};
#[cfg(target_arch = "x86_64")]
use crate::snake::snake_vec8_inv_avx2;
use half::{bf16, f16};
use std::cell::RefCell;

pub const NR: usize = 16;
pub const MR: usize = 6;
/// Group size along K for AVX-VNNI (`vpdpbusd`) per-group block-FWHT W8A8 GEMM.
/// Divides 1280 evenly (10 groups of H_128) and splits 3680 cleanly into 28×H_128 + H_64 + H_32 (30 groups),
/// halving per-group FP32 dequant overhead and weight scale RAM vs G=64!
pub const VNNI_G: usize = 128;

/// Number of block-FWHT K-groups for inner dimension `k` (full 128-elem groups + up to two 64/32 tail groups).
#[inline(always)]
pub fn vnni_num_groups(k: usize) -> usize {
    let full = k / VNNI_G;
    let rem = k % VNNI_G;
    if rem == 0 {
        full
    } else if rem <= 64 {
        full + 1
    } else {
        full + 2
    }
}

/// Return `(k0, g_len)` for K-group index `g in 0..vnni_num_groups(k)`.
#[inline(always)]
pub fn vnni_group_span(k: usize, g: usize) -> (usize, usize) {
    let full = k / VNNI_G;
    if g < full {
        (g * VNNI_G, VNNI_G)
    } else {
        let base = full * VNNI_G;
        let rem = k - base;
        if g == full {
            (base, rem.min(64))
        } else {
            (base + 64, rem - 64)
        }
    }
}

/// Reusable activation quantization buffer for `VnniG64` GEMMs (eliminates 1,100+ `Vec<u8>` allocs/utterance!).
#[derive(Default)]
pub struct VnniActScratch {
    pub qa: Vec<u8>,
    pub sa_xmin: Vec<[f32; 2]>,
}

impl VnniActScratch {
    #[inline]
    pub fn ensure(&mut self, m: usize, k: usize) -> usize {
        let n_groups = vnni_num_groups(k);
        let need_q = m * k;
        let need_s = m * n_groups;
        if self.qa.len() < need_q {
            self.qa.resize(need_q, 0);
        }
        if self.sa_xmin.len() < need_s {
            self.sa_xmin.resize(need_s, [0.0; 2]);
        }
        n_groups
    }
}

/// Reusable per-worker scratch buffers (zero heap allocations inside parallel task closures!).
struct WorkerScratch {
    b_scratch: Vec<f32>,
    c_tile: Vec<[f32; NR]>,
    zero_row: Vec<f32>,
    mono_act: Vec<f32>,
    fused_mid: Vec<f32>,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            b_scratch: Vec::new(),
            c_tile: Vec::new(),
            zero_row: Vec::new(),
            mono_act: Vec::new(),
            fused_mid: Vec::new(),
        }
    }

    #[inline]
    fn ensure_c_tile(&mut self, rows: usize) {
        if self.c_tile.len() < rows {
            self.c_tile.resize(rows, [0.0f32; NR]);
        }
    }

    #[inline]
    fn ensure_zero_row(&mut self, len: usize) -> *const f32 {
        if self.zero_row.len() < len {
            self.zero_row.resize(len, 0.0);
        }
        self.zero_row.as_ptr()
    }
}

thread_local! {
    static WORKER_SCRATCH: RefCell<WorkerScratch> = RefCell::new(WorkerScratch::new());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightStorage {
    F32,
    Bf16,
    F16,
    I8Wo,
}

/// Packed 2D weight matrix `[N, K]` stored in `[n_blocks][K][16]` block layout.
pub enum PackedMatrix {
    #[cfg(haidass_mlx)]
    Mlx { n: usize, k: usize, weight: crate::mlx::Weight },
    F32 {
        n: usize,
        k: usize,
        data: Vec<f32>,
    },
    Bf16 {
        n: usize,
        k: usize,
        /// Raw BF16 bit patterns (`u16`), converted to f32 via `vpmovzxwd + vpslld 16`.
        data: Vec<u16>,
    },
    F16 {
        n: usize,
        k: usize,
        /// Raw IEEE FP16 bit patterns (`u16`), converted to f32 via F16C `vcvtph2ps`.
        data: Vec<u16>,
    },
    I8Wo {
        n: usize,
        k: usize,
        /// Symmetric per-output-channel quantized `i8` values in `[n_blocks][K][16]`.
        qdata: Vec<i8>,
        /// Per-output-channel scales padded to `n_blocks * 16` (stored as f32 converted from BF16 scale).
        scale: Vec<f32>,
    },
    /// AVX-VNNI (`vpdpbusd`) per-group (`VNNI_G = 64`) block-FWHT + asymmetric-u8 W8A8 weights `[N, K]`:
    /// `qdata` packed in `[n_blocks][K/4][2_halves][8_lanes][4_k]` (64 bytes per `(nb, k4)` step)
    /// after orthogonal block Walsh-Hadamard rotation (`H_64` on full groups, `H_32` on 32-elem tail),
    /// so `vmovdqu` loads 8 lanes × 4 consecutive K-bytes directly into `vpdpbusd` with zero shuffles!
    VnniG64 {
        n: usize,
        k: usize,
        n_groups: usize,
        qdata: Vec<i8>,
        /// `[n_blocks * n_groups * 16]` per-group per-output-channel weight scales (includes `1/g_len` FWHT norm).
        w_scale: Vec<f32>,
        /// `[n_blocks * n_groups * 16]` precomputed `w_scale * sum_{k in g} q_w[n, k]` for asymmetric u8 shift `xmin`!
        w_scaled_sum: Vec<f32>,
    },
    /// Dedicated AVX-VNNI (`vpdpbusd`) 7-tap Conv1d weights `[c_out, 7 * c_in]` with per-tap,
    /// block-FWHT (`rot_len` in `{64, 32, 16}`) + per-group (`g_len` multiple of `rot_len`) asymmetric `u8`!
    VnniConv7 {
        n: usize,
        c_in: usize,
        rot_len: usize,
        g_len: usize,
        n_groups: usize,
        /// `[n_blocks][7][c_in / 4][2_halves][8_lanes][4_k]` (100% L1d resident per block!)
        qdata: Vec<i8>,
        /// `[n_blocks * 7 * n_groups * 16]`
        w_scale: Vec<f32>,
        /// `[n_blocks * 7 * n_groups * 16]`
        w_scaled_sum: Vec<f32>,
    },
}

impl PackedMatrix {
    pub fn n(&self) -> usize {
        match self {
            #[cfg(haidass_mlx)]
            Self::Mlx { n, .. } => *n,
            Self::F32 { n, .. }
            | Self::Bf16 { n, .. }
            | Self::F16 { n, .. }
            | Self::I8Wo { n, .. }
            | Self::VnniG64 { n, .. }
            | Self::VnniConv7 { n, .. } => *n,
        }
    }

    pub fn k(&self) -> usize {
        match self {
            #[cfg(haidass_mlx)]
            Self::Mlx { k, .. } => *k,
            Self::F32 { k, .. }
            | Self::Bf16 { k, .. }
            | Self::F16 { k, .. }
            | Self::I8Wo { k, .. }
            | Self::VnniG64 { k, .. } => *k,
            Self::VnniConv7 { c_in, .. } => 7 * *c_in,
        }
    }

    pub fn n_blocks(&self) -> usize {
        self.n().div_ceil(NR)
    }

    pub fn byte_size(&self) -> usize {
        match self {
            #[cfg(haidass_mlx)]
            Self::Mlx { n, k, .. } => 2 * n * k,
            Self::F32 { data, .. } => data.len() * 4,
            Self::Bf16 { data, .. } | Self::F16 { data, .. } => data.len() * 2,
            Self::I8Wo { qdata, scale, .. } => qdata.len() + scale.len() * 4,
            Self::VnniG64 {
                qdata,
                w_scale,
                w_scaled_sum,
                ..
            }
            | Self::VnniConv7 {
                qdata,
                w_scale,
                w_scaled_sum,
                ..
            } => qdata.len() + w_scale.len() * 4 + w_scaled_sum.len() * 4,
        }
    }

    /// Pack row-major `src[N, K]` f32 into `[n_blocks][K][16]` f32.
    pub fn pack_f32(src: &[f32], n: usize, k: usize) -> Self {
        debug_assert_eq!(src.len(), n * k);
        let nb = n.div_ceil(NR);
        let mut data = vec![0.0f32; nb * k * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    data[dst_off + l] = src[(n0 + l) * k + kk];
                }
            }
        }
        Self::F32 { n, k, data }
    }

    /// Pack row-major `src[N, K]` f32 into `[n_blocks][K][16]` f16 (`u16` bits).
    pub fn pack_f16_from_f32(src: &[f32], n: usize, k: usize) -> Self {
        debug_assert_eq!(src.len(), n * k);
        let nb = n.div_ceil(NR);
        let mut data = vec![0u16; nb * k * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    data[dst_off + l] = f16::from_f32(src[(n0 + l) * k + kk]).to_bits();
                }
            }
        }
        Self::F16 { n, k, data }
    }

    /// Pack row-major `src[N, K]` f32 into `[n_blocks][K][16]` bf16 (`u16` bits, RNE).
    pub fn pack_bf16_from_f32(src: &[f32], n: usize, k: usize) -> Self {
        #[cfg(haidass_mlx)]
        if crate::mlx::offload(n, k) {
            let bits: Vec<_> = src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            return Self::pack_bf16_bits(&bits, n, k);
        }
        debug_assert_eq!(src.len(), n * k);
        let nb = n.div_ceil(NR);
        let mut data = vec![0u16; nb * k * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    data[dst_off + l] = bf16::from_f32(src[(n0 + l) * k + kk]).to_bits();
                }
            }
        }
        Self::Bf16 { n, k, data }
    }

    /// Pack row-major `src[N, K]` bf16 bits into `[n_blocks][K][16]` bf16 (`u16` bits).
    pub fn pack_bf16_bits(src: &[u16], n: usize, k: usize) -> Self {
        #[cfg(haidass_mlx)]
        if crate::mlx::offload(n, k) {
            if let Some(weight) = crate::mlx::Weight::new(src, n, k) {
                return Self::Mlx { n, k, weight };
            }
        }
        debug_assert_eq!(src.len(), n * k);
        let nb = n.div_ceil(NR);
        let mut data = vec![0u16; nb * k * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    data[dst_off + l] = src[(n0 + l) * k + kk];
                }
            }
        }
        Self::Bf16 { n, k, data }
    }

    /// Pack torchao per-output-channel symmetric INT8 weight-only `[N, K]`.
    pub fn pack_i8wo(qdata_rm: &[i8], scale_bf16: &[bf16], n: usize, k: usize) -> Self {
        debug_assert_eq!(qdata_rm.len(), n * k);
        debug_assert_eq!(scale_bf16.len(), n);
        let nb = n.div_ceil(NR);
        let mut qdata = vec![0i8; nb * k * NR];
        let mut scale = vec![0.0f32; nb * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            for l in 0..lanes {
                scale[n0 + l] = scale_bf16[n0 + l].to_f32();
            }
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    qdata[dst_off + l] = qdata_rm[(n0 + l) * k + kk];
                }
            }
        }
        Self::I8Wo {
            n,
            k,
            qdata,
            scale,
        }
    }

    /// Online per-output-channel symmetric INT8 quantization from BF16 bits `[N, K]` (parallelized).
    /// Halves weight RAM (e.g. ModernBERT 450 MiB -> 225 MiB) with >0.9999 cosine accuracy.
    pub fn pack_i8wo_from_bf16(pool: &CpuPool, src_bf16: &[u16], n: usize, k: usize) -> Self {
        debug_assert_eq!(src_bf16.len(), n * k);
        let nb = n.div_ceil(NR);
        let mut qdata = vec![0i8; nb * k * NR];
        let mut scale = vec![0.0f32; nb * NR];
        let q_ptr = qdata.as_mut_ptr() as usize;
        let s_ptr = scale.as_mut_ptr() as usize;
        pool.parallel_tasks(nb, |_wid, b| {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let q_base = (q_ptr as *mut i8).wrapping_add(b * k * NR);
            let s_base = (s_ptr as *mut f32).wrapping_add(n0);
            for l in 0..lanes {
                let row = &src_bf16[(n0 + l) * k..(n0 + l + 1) * k];
                let mut max_abs = 0.0f32;
                for &bits in row {
                    let av = bf16::from_bits(bits).to_f32().abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let (sw, inv_sw) = if max_abs > 0.0 {
                    (max_abs / 127.0, 127.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                unsafe {
                    *s_base.add(l) = sw;
                    for kk in 0..k {
                        let v = bf16::from_bits(row[kk]).to_f32();
                        *q_base.add(kk * NR + l) = (v * inv_sw).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        });
        Self::I8Wo {
            n,
            k,
            qdata,
            scale,
        }
    }

    /// Online per-output-channel symmetric INT8 quantization from FP32 `[N, K]` (parallelized).
    pub fn pack_i8wo_from_f32(pool: &CpuPool, src_f32: &[f32], n: usize, k: usize) -> Self {
        debug_assert_eq!(src_f32.len(), n * k);
        let nb = n.div_ceil(NR);
        let mut qdata = vec![0i8; nb * k * NR];
        let mut scale = vec![0.0f32; nb * NR];
        let q_ptr = qdata.as_mut_ptr() as usize;
        let s_ptr = scale.as_mut_ptr() as usize;
        pool.parallel_tasks(nb, |_wid, b| {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let q_base = (q_ptr as *mut i8).wrapping_add(b * k * NR);
            let s_base = (s_ptr as *mut f32).wrapping_add(n0);
            for l in 0..lanes {
                let row = &src_f32[(n0 + l) * k..(n0 + l + 1) * k];
                let mut max_abs = 0.0f32;
                for &v in row {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let (sw, inv_sw) = if max_abs > 0.0 {
                    (max_abs / 127.0, 127.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                unsafe {
                    *s_base.add(l) = sw;
                    for kk in 0..k {
                        *q_base.add(kk * NR + l) =
                            (row[kk] * inv_sw).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        });
        Self::I8Wo {
            n,
            k,
            qdata,
            scale,
        }
    }

    /// Extract a contiguous row-range `[r0..r1)` in strict FP32 (used for high-precision `out_proj` heads).
    pub fn pack_slice_f32(src: &[f32], row_start: usize, n: usize, k: usize) -> Self {
        let nb = n.div_ceil(NR);
        let mut data = vec![0.0f32; nb * k * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    data[dst_off + l] = src[(row_start + n0 + l) * k + kk];
                }
            }
        }
        Self::F32 { n, k, data }
    }

    /// Extract a contiguous row-range `[r0..r1)` (used for PDD 4-step single-head slice 32 out of 128).
    pub fn pack_slice_bf16_from_f32(src: &[f32], row_start: usize, n: usize, k: usize) -> Self {
        let nb = n.div_ceil(NR);
        let mut data = vec![0u16; nb * k * NR];
        for b in 0..nb {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let block_base = b * k * NR;
            for kk in 0..k {
                let dst_off = block_base + kk * NR;
                for l in 0..lanes {
                    data[dst_off + l] = bf16::from_f32(src[(row_start + n0 + l) * k + kk]).to_bits();
                }
            }
        }
        Self::Bf16 { n, k, data }
    }

    /// Internal helper: rotate `buf[..g_len]` with unnormalized block FWHT (`H_64` or `H_32`),
    /// quantize symmetrically to `i8`, pack into `q_base`, and return `(w_scale, w_scaled_sum)`.
    #[inline]
    unsafe fn pack_vnni_rotated_group(
        buf: &mut [f32; VNNI_G],
        g_len: usize,
        k0: usize,
        half: usize,
        l_in_h: usize,
        q_base: *mut i8,
    ) -> (f32, f32) {
        let norm_div = if g_len == 128 || g_len == 64 || g_len == 32 {
            fwht_inplace_unnorm(&mut buf[..g_len]);
            g_len as f32
        } else {
            1.0f32
        };
        let mut max_abs = 0.0f32;
        for &v in &buf[..g_len] {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let (sw, inv_sw) = if max_abs > 0.0 {
            ((max_abs / 127.0) / norm_div, 127.0 / max_abs)
        } else {
            (0.0, 0.0)
        };
        let mut sum_q = 0i32;
        for (idx, &v) in buf[..g_len].iter().enumerate() {
            let kk = k0 + idx;
            let q = (v * inv_sw).round().clamp(-127.0, 127.0) as i8;
            sum_q += q as i32;
            let k4 = kk / 4;
            let krem = kk % 4;
            *q_base.add((k4 * 2 + half) * 32 + l_in_h * 4 + krem) = q;
        }
        (sw, sw * (sum_q as f32))
    }

    /// Pack row-major BF16 bits `[N, K]` into `VnniG64` (`G = 64` block-FWHT + INT8, parallelized across blocks).
    pub fn pack_vnni_g64_from_bf16(pool: &CpuPool, src_bf16: &[u16], n: usize, k: usize) -> Self {
        assert_eq!(src_bf16.len(), n * k);
        assert_eq!(k % 4, 0, "VnniG64 requires K divisible by 4, got {k}");
        let nb = n.div_ceil(NR);
        let k4_total = k / 4;
        let n_groups = vnni_num_groups(k);
        let mut qdata = vec![0i8; nb * k4_total * 64];
        let mut w_scale = vec![0.0f32; nb * n_groups * NR];
        let mut w_scaled_sum = vec![0.0f32; nb * n_groups * NR];

        let q_ptr = qdata.as_mut_ptr() as usize;
        let s_ptr = w_scale.as_mut_ptr() as usize;
        let cs_ptr = w_scaled_sum.as_mut_ptr() as usize;

        pool.parallel_tasks(nb, |_wid, b| {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let q_base = (q_ptr as *mut i8).wrapping_add(b * k4_total * 64);
            let s_base = (s_ptr as *mut f32).wrapping_add(b * n_groups * NR);
            let cs_base = (cs_ptr as *mut f32).wrapping_add(b * n_groups * NR);
            let mut buf = [0.0f32; VNNI_G];

            for g in 0..n_groups {
                let (k0, g_len) = vnni_group_span(k, g);
                for l in 0..lanes {
                    let row = &src_bf16[(n0 + l) * k + k0..(n0 + l) * k + k0 + g_len];
                    for (idx, &bits) in row.iter().enumerate() {
                        buf[idx] = bf16::from_bits(bits).to_f32();
                    }
                    let half = l / 8;
                    let l_in_h = l % 8;
                    unsafe {
                        let (sw, wss) = Self::pack_vnni_rotated_group(
                            &mut buf, g_len, k0, half, l_in_h, q_base,
                        );
                        *s_base.add(g * NR + l) = sw;
                        *cs_base.add(g * NR + l) = wss;
                    }
                }
            }
        });

        Self::VnniG64 {
            n,
            k,
            n_groups,
            qdata,
            w_scale,
            w_scaled_sum,
        }
    }

    /// Pack row-major F32 `[N, K]` directly into `VnniG64` (`G = 64` block-FWHT + INT8, zero intermediate BF16 truncation).
    pub fn pack_vnni_g64_from_f32(pool: &CpuPool, src_f32: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(src_f32.len(), n * k);
        assert_eq!(k % 4, 0, "VnniG64 requires K divisible by 4, got {k}");
        let nb = n.div_ceil(NR);
        let k4_total = k / 4;
        let n_groups = vnni_num_groups(k);
        let mut qdata = vec![0i8; nb * k4_total * 64];
        let mut w_scale = vec![0.0f32; nb * n_groups * NR];
        let mut w_scaled_sum = vec![0.0f32; nb * n_groups * NR];

        let q_ptr = qdata.as_mut_ptr() as usize;
        let s_ptr = w_scale.as_mut_ptr() as usize;
        let cs_ptr = w_scaled_sum.as_mut_ptr() as usize;

        pool.parallel_tasks(nb, |_wid, b| {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let q_base = (q_ptr as *mut i8).wrapping_add(b * k4_total * 64);
            let s_base = (s_ptr as *mut f32).wrapping_add(b * n_groups * NR);
            let cs_base = (cs_ptr as *mut f32).wrapping_add(b * n_groups * NR);
            let mut buf = [0.0f32; VNNI_G];

            for g in 0..n_groups {
                let (k0, g_len) = vnni_group_span(k, g);
                for l in 0..lanes {
                    buf[..g_len]
                        .copy_from_slice(&src_f32[(n0 + l) * k + k0..(n0 + l) * k + k0 + g_len]);
                    let half = l / 8;
                    let l_in_h = l % 8;
                    unsafe {
                        let (sw, wss) = Self::pack_vnni_rotated_group(
                            &mut buf, g_len, k0, half, l_in_h, q_base,
                        );
                        *s_base.add(g * NR + l) = sw;
                        *cs_base.add(g * NR + l) = wss;
                    }
                }
            }
        });

        Self::VnniG64 {
            n,
            k,
            n_groups,
            qdata,
            w_scale,
            w_scaled_sum,
        }
    }

    /// Pack native `torchao` per-channel INT8 weight-only `[N, K]` into `VnniG64` with block-FWHT rotation
    /// and per-group `G = 64` re-quantization (smooths channel outliers while preserving zero extra RAM!).
    pub fn pack_vnni_g64_from_i8wo(
        pool: &CpuPool,
        qdata_rm: &[i8],
        scale_bf16: &[bf16],
        n: usize,
        k: usize,
    ) -> Self {
        assert_eq!(qdata_rm.len(), n * k);
        assert_eq!(scale_bf16.len(), n);
        assert_eq!(k % 4, 0, "VnniG64 requires K divisible by 4, got {k}");
        let nb = n.div_ceil(NR);
        let k4_total = k / 4;
        let n_groups = vnni_num_groups(k);
        let mut qdata = vec![0i8; nb * k4_total * 64];
        let mut w_scale = vec![0.0f32; nb * n_groups * NR];
        let mut w_scaled_sum = vec![0.0f32; nb * n_groups * NR];

        let q_ptr = qdata.as_mut_ptr() as usize;
        let s_ptr = w_scale.as_mut_ptr() as usize;
        let cs_ptr = w_scaled_sum.as_mut_ptr() as usize;

        pool.parallel_tasks(nb, |_wid, b| {
            let n0 = b * NR;
            let lanes = (n - n0).min(NR);
            let q_base = (q_ptr as *mut i8).wrapping_add(b * k4_total * 64);
            let s_base = (s_ptr as *mut f32).wrapping_add(b * n_groups * NR);
            let cs_base = (cs_ptr as *mut f32).wrapping_add(b * n_groups * NR);
            let mut buf = [0.0f32; VNNI_G];

            for g in 0..n_groups {
                let (k0, g_len) = vnni_group_span(k, g);
                for l in 0..lanes {
                    let row = &qdata_rm[(n0 + l) * k + k0..(n0 + l) * k + k0 + g_len];
                    let sw_chan = scale_bf16[n0 + l].to_f32();
                    for (idx, &q) in row.iter().enumerate() {
                        buf[idx] = (q as f32) * sw_chan;
                    }
                    let half = l / 8;
                    let l_in_h = l % 8;
                    unsafe {
                        let (sw, wss) = Self::pack_vnni_rotated_group(
                            &mut buf, g_len, k0, half, l_in_h, q_base,
                        );
                        *s_base.add(g * NR + l) = sw;
                        *cs_base.add(g * NR + l) = wss;
                    }
                }
            }
        });

        Self::VnniG64 {
            n,
            k,
            n_groups,
            qdata,
            w_scale,
            w_scaled_sum,
        }
    }

    /// Pack tap-major FP32 7-tap Conv1d weights `[c_out, 7 * c_in]` into `VnniConv7` with per-tap
    /// block-FWHT (`rot_len` in `{64, 32, 16}`) and quantization group `g_len` (multiple of `rot_len`, dividing `c_in`).
    pub fn pack_conv7_vnni_from_f32(
        pool: &CpuPool,
        src_tap_major: &[f32],
        c_out: usize,
        c_in: usize,
        rot_len: usize,
        g_len: usize,
    ) -> Self {
        assert_eq!(src_tap_major.len(), c_out * 7 * c_in);
        assert!(
            matches!(rot_len, 16 | 32 | 64)
                && g_len >= rot_len
                && g_len % rot_len == 0
                && c_in % g_len == 0
                && g_len <= 192,
            "VnniConv7 invalid rot_len={rot_len}, g_len={g_len}, c_in={c_in}"
        );
        let nb = c_out.div_ceil(NR);
        let n_groups = c_in / g_len;
        let tap_k4 = c_in / 4;
        let mut qdata = vec![0i8; nb * 7 * tap_k4 * 64];
        let mut w_scale = vec![0.0f32; nb * 7 * n_groups * NR];
        let mut w_scaled_sum = vec![0.0f32; nb * 7 * n_groups * NR];

        let q_ptr = qdata.as_mut_ptr() as usize;
        let s_ptr = w_scale.as_mut_ptr() as usize;
        let cs_ptr = w_scaled_sum.as_mut_ptr() as usize;

        pool.parallel_tasks(nb, |_wid, b| {
            let n0 = b * NR;
            let lanes = (c_out - n0).min(NR);
            let mut buf = [0.0f32; 192];
            for tap in 0..7usize {
                let q_base = (q_ptr as *mut i8).wrapping_add((b * 7 + tap) * tap_k4 * 64);
                let s_base = (s_ptr as *mut f32).wrapping_add((b * 7 + tap) * n_groups * NR);
                let cs_base = (cs_ptr as *mut f32).wrapping_add((b * 7 + tap) * n_groups * NR);
                for g in 0..n_groups {
                    let k0 = g * g_len;
                    for l in 0..lanes {
                        let row_off = (n0 + l) * (7 * c_in) + tap * c_in + k0;
                        buf[..g_len].copy_from_slice(&src_tap_major[row_off..row_off + g_len]);
                        for r0 in (0..g_len).step_by(rot_len) {
                            fwht_inplace_unnorm(&mut buf[r0..r0 + rot_len]);
                        }
                        let mut max_abs = 0.0f32;
                        for &v in &buf[..g_len] {
                            let av = v.abs();
                            if av > max_abs {
                                max_abs = av;
                            }
                        }
                        let (sw, inv_sw) = if max_abs > 0.0 {
                            ((max_abs / 127.0) / (rot_len as f32), 127.0 / max_abs)
                        } else {
                            (0.0, 0.0)
                        };
                        let half = l / 8;
                        let l_in_h = l % 8;
                        let mut sum_q = 0i32;
                        unsafe {
                            for (idx, &v) in buf[..g_len].iter().enumerate() {
                                let kk = k0 + idx;
                                let q = (v * inv_sw).round().clamp(-127.0, 127.0) as i8;
                                sum_q += q as i32;
                                let k4 = kk / 4;
                                let krem = kk % 4;
                                *q_base.add((k4 * 2 + half) * 32 + l_in_h * 4 + krem) = q;
                            }
                            *s_base.add(g * NR + l) = sw;
                            *cs_base.add(g * NR + l) = sw * (sum_q as f32);
                        }
                    }
                }
            }
        });

        Self::VnniConv7 {
            n: c_out,
            c_in,
            rot_len,
            g_len,
            n_groups,
            qdata,
            w_scale,
            w_scaled_sum,
        }
    }
}

/// Route B reference GEMM (`gemm 0.19.0`, single-threaded):
/// `Y[M, N] = (if accumulate { Y } else { 0 }) + X[M, K] @ W_rm[N, K]^T`
/// where `X` is row-major `[M, K]` (`rs=K, cs=1`), `W_rm` is row-major `[N, K]` transposed (`rs=1, cs=K`).
pub fn gemm_ref_b_f32(
    x: &[f32],
    w_rm: &[f32],
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    accumulate: bool,
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w_rm.len(), n * k);
    debug_assert_eq!(y.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    unsafe {
        gemm::gemm::<f32>(
            m,
            n,
            k,
            y.as_mut_ptr(),
            1,          // dst_cs
            n as isize, // dst_rs
            accumulate, // read_dst
            x.as_ptr(),
            1,          // lhs_cs
            k as isize, // lhs_rs
            w_rm.as_ptr(),
            k as isize, // rhs_cs (W^T col stride = K)
            1,          // rhs_rs (W^T row stride = 1)
            if accumulate { 1.0f32 } else { 0.0f32 }, // alpha * dst
            1.0f32,     // beta * lhs * rhs
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

// ============================================================================
// Hand-tuned AVX2 + FMA3 1..6 x 16 Microkernels (Zero Spills, Zero C-Copy)
// ============================================================================

#[cfg(target_arch = "x86_64")]
macro_rules! define_microkernel_rx16 {
    ($fn_name:ident, 1) => {
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        unsafe fn $fn_name(
            a_ptrs: &[*const f32],
            b_ptr: *const f32,
            k_len: usize,
            c: &mut [[f32; NR]],
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let (mut c00, mut c01) = if accumulate {
                (_mm256_loadu_ps(c[0].as_ptr()), _mm256_loadu_ps(c[0].as_ptr().add(8)))
            } else {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            };
            let a0 = a_ptrs[0];
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = b_ptr.add($kk * 16);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, b0, c00);
                    c01 = _mm256_fmadd_ps(x0, b1, c01);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                step!(kk); step!(kk + 1); step!(kk + 2); step!(kk + 3);
                kk += 4;
            }
            while kk < k_len { step!(kk); kk += 1; }
            _mm256_storeu_ps(c[0].as_mut_ptr(), c00);
            _mm256_storeu_ps(c[0].as_mut_ptr().add(8), c01);
        }
    };
    ($fn_name:ident, 2) => {
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        unsafe fn $fn_name(
            a_ptrs: &[*const f32],
            b_ptr: *const f32,
            k_len: usize,
            c: &mut [[f32; NR]],
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let (mut c00, mut c01, mut c10, mut c11) = if accumulate {
                (
                    _mm256_loadu_ps(c[0].as_ptr()), _mm256_loadu_ps(c[0].as_ptr().add(8)),
                    _mm256_loadu_ps(c[1].as_ptr()), _mm256_loadu_ps(c[1].as_ptr().add(8)),
                )
            } else {
                (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps())
            };
            let (a0, a1) = (a_ptrs[0], a_ptrs[1]);
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = b_ptr.add($kk * 16);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, b0, c00); c01 = _mm256_fmadd_ps(x0, b1, c01);
                    let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                    c10 = _mm256_fmadd_ps(x1, b0, c10); c11 = _mm256_fmadd_ps(x1, b1, c11);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                step!(kk); step!(kk + 1); step!(kk + 2); step!(kk + 3);
                kk += 4;
            }
            while kk < k_len { step!(kk); kk += 1; }
            _mm256_storeu_ps(c[0].as_mut_ptr(), c00); _mm256_storeu_ps(c[0].as_mut_ptr().add(8), c01);
            _mm256_storeu_ps(c[1].as_mut_ptr(), c10); _mm256_storeu_ps(c[1].as_mut_ptr().add(8), c11);
        }
    };
    ($fn_name:ident, 3) => {
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        unsafe fn $fn_name(
            a_ptrs: &[*const f32],
            b_ptr: *const f32,
            k_len: usize,
            c: &mut [[f32; NR]],
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = if accumulate {
                (
                    _mm256_loadu_ps(c[0].as_ptr()), _mm256_loadu_ps(c[0].as_ptr().add(8)),
                    _mm256_loadu_ps(c[1].as_ptr()), _mm256_loadu_ps(c[1].as_ptr().add(8)),
                    _mm256_loadu_ps(c[2].as_ptr()), _mm256_loadu_ps(c[2].as_ptr().add(8)),
                )
            } else {
                (
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                )
            };
            let (a0, a1, a2) = (a_ptrs[0], a_ptrs[1], a_ptrs[2]);
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = b_ptr.add($kk * 16);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, b0, c00); c01 = _mm256_fmadd_ps(x0, b1, c01);
                    let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                    c10 = _mm256_fmadd_ps(x1, b0, c10); c11 = _mm256_fmadd_ps(x1, b1, c11);
                    let x2 = _mm256_broadcast_ss(&*a2.add($kk));
                    c20 = _mm256_fmadd_ps(x2, b0, c20); c21 = _mm256_fmadd_ps(x2, b1, c21);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                step!(kk); step!(kk + 1); step!(kk + 2); step!(kk + 3);
                kk += 4;
            }
            while kk < k_len { step!(kk); kk += 1; }
            _mm256_storeu_ps(c[0].as_mut_ptr(), c00); _mm256_storeu_ps(c[0].as_mut_ptr().add(8), c01);
            _mm256_storeu_ps(c[1].as_mut_ptr(), c10); _mm256_storeu_ps(c[1].as_mut_ptr().add(8), c11);
            _mm256_storeu_ps(c[2].as_mut_ptr(), c20); _mm256_storeu_ps(c[2].as_mut_ptr().add(8), c21);
        }
    };
    ($fn_name:ident, 4) => {
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        unsafe fn $fn_name(
            a_ptrs: &[*const f32],
            b_ptr: *const f32,
            k_len: usize,
            c: &mut [[f32; NR]],
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) = if accumulate {
                (
                    _mm256_loadu_ps(c[0].as_ptr()), _mm256_loadu_ps(c[0].as_ptr().add(8)),
                    _mm256_loadu_ps(c[1].as_ptr()), _mm256_loadu_ps(c[1].as_ptr().add(8)),
                    _mm256_loadu_ps(c[2].as_ptr()), _mm256_loadu_ps(c[2].as_ptr().add(8)),
                    _mm256_loadu_ps(c[3].as_ptr()), _mm256_loadu_ps(c[3].as_ptr().add(8)),
                )
            } else {
                (
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                )
            };
            let (a0, a1, a2, a3) = (a_ptrs[0], a_ptrs[1], a_ptrs[2], a_ptrs[3]);
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = b_ptr.add($kk * 16);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, b0, c00); c01 = _mm256_fmadd_ps(x0, b1, c01);
                    let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                    c10 = _mm256_fmadd_ps(x1, b0, c10); c11 = _mm256_fmadd_ps(x1, b1, c11);
                    let x2 = _mm256_broadcast_ss(&*a2.add($kk));
                    c20 = _mm256_fmadd_ps(x2, b0, c20); c21 = _mm256_fmadd_ps(x2, b1, c21);
                    let x3 = _mm256_broadcast_ss(&*a3.add($kk));
                    c30 = _mm256_fmadd_ps(x3, b0, c30); c31 = _mm256_fmadd_ps(x3, b1, c31);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                step!(kk); step!(kk + 1); step!(kk + 2); step!(kk + 3);
                kk += 4;
            }
            while kk < k_len { step!(kk); kk += 1; }
            _mm256_storeu_ps(c[0].as_mut_ptr(), c00); _mm256_storeu_ps(c[0].as_mut_ptr().add(8), c01);
            _mm256_storeu_ps(c[1].as_mut_ptr(), c10); _mm256_storeu_ps(c[1].as_mut_ptr().add(8), c11);
            _mm256_storeu_ps(c[2].as_mut_ptr(), c20); _mm256_storeu_ps(c[2].as_mut_ptr().add(8), c21);
            _mm256_storeu_ps(c[3].as_mut_ptr(), c30); _mm256_storeu_ps(c[3].as_mut_ptr().add(8), c31);
        }
    };
    ($fn_name:ident, 5) => {
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        unsafe fn $fn_name(
            a_ptrs: &[*const f32],
            b_ptr: *const f32,
            k_len: usize,
            c: &mut [[f32; NR]],
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31, mut c40, mut c41) = if accumulate {
                (
                    _mm256_loadu_ps(c[0].as_ptr()), _mm256_loadu_ps(c[0].as_ptr().add(8)),
                    _mm256_loadu_ps(c[1].as_ptr()), _mm256_loadu_ps(c[1].as_ptr().add(8)),
                    _mm256_loadu_ps(c[2].as_ptr()), _mm256_loadu_ps(c[2].as_ptr().add(8)),
                    _mm256_loadu_ps(c[3].as_ptr()), _mm256_loadu_ps(c[3].as_ptr().add(8)),
                    _mm256_loadu_ps(c[4].as_ptr()), _mm256_loadu_ps(c[4].as_ptr().add(8)),
                )
            } else {
                (
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps(), _mm256_setzero_ps(),
                )
            };
            let (a0, a1, a2, a3, a4) = (a_ptrs[0], a_ptrs[1], a_ptrs[2], a_ptrs[3], a_ptrs[4]);
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = b_ptr.add($kk * 16);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, b0, c00); c01 = _mm256_fmadd_ps(x0, b1, c01);
                    let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                    c10 = _mm256_fmadd_ps(x1, b0, c10); c11 = _mm256_fmadd_ps(x1, b1, c11);
                    let x2 = _mm256_broadcast_ss(&*a2.add($kk));
                    c20 = _mm256_fmadd_ps(x2, b0, c20); c21 = _mm256_fmadd_ps(x2, b1, c21);
                    let x3 = _mm256_broadcast_ss(&*a3.add($kk));
                    c30 = _mm256_fmadd_ps(x3, b0, c30); c31 = _mm256_fmadd_ps(x3, b1, c31);
                    let x4 = _mm256_broadcast_ss(&*a4.add($kk));
                    c40 = _mm256_fmadd_ps(x4, b0, c40); c41 = _mm256_fmadd_ps(x4, b1, c41);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                step!(kk); step!(kk + 1); step!(kk + 2); step!(kk + 3);
                kk += 4;
            }
            while kk < k_len { step!(kk); kk += 1; }
            _mm256_storeu_ps(c[0].as_mut_ptr(), c00); _mm256_storeu_ps(c[0].as_mut_ptr().add(8), c01);
            _mm256_storeu_ps(c[1].as_mut_ptr(), c10); _mm256_storeu_ps(c[1].as_mut_ptr().add(8), c11);
            _mm256_storeu_ps(c[2].as_mut_ptr(), c20); _mm256_storeu_ps(c[2].as_mut_ptr().add(8), c21);
            _mm256_storeu_ps(c[3].as_mut_ptr(), c30); _mm256_storeu_ps(c[3].as_mut_ptr().add(8), c31);
            _mm256_storeu_ps(c[4].as_mut_ptr(), c40); _mm256_storeu_ps(c[4].as_mut_ptr().add(8), c41);
        }
    };
    ($fn_name:ident, 6) => {
        #[target_feature(enable = "avx2", enable = "fma")]
        #[inline]
        unsafe fn $fn_name(
            a_ptrs: &[*const f32],
            b_ptr: *const f32,
            k_len: usize,
            c: &mut [[f32; NR]],
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21);
            let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51);
            if accumulate {
                c00 = _mm256_loadu_ps(c[0].as_ptr()); c01 = _mm256_loadu_ps(c[0].as_ptr().add(8));
                c10 = _mm256_loadu_ps(c[1].as_ptr()); c11 = _mm256_loadu_ps(c[1].as_ptr().add(8));
                c20 = _mm256_loadu_ps(c[2].as_ptr()); c21 = _mm256_loadu_ps(c[2].as_ptr().add(8));
                c30 = _mm256_loadu_ps(c[3].as_ptr()); c31 = _mm256_loadu_ps(c[3].as_ptr().add(8));
                c40 = _mm256_loadu_ps(c[4].as_ptr()); c41 = _mm256_loadu_ps(c[4].as_ptr().add(8));
                c50 = _mm256_loadu_ps(c[5].as_ptr()); c51 = _mm256_loadu_ps(c[5].as_ptr().add(8));
            } else {
                c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
                c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
                c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
                c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
                c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
                c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
            }
            let (a0, a1, a2, a3, a4, a5) = (a_ptrs[0], a_ptrs[1], a_ptrs[2], a_ptrs[3], a_ptrs[4], a_ptrs[5]);
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = b_ptr.add($kk * 16);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, b0, c00); c01 = _mm256_fmadd_ps(x0, b1, c01);
                    let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                    c10 = _mm256_fmadd_ps(x1, b0, c10); c11 = _mm256_fmadd_ps(x1, b1, c11);
                    let x2 = _mm256_broadcast_ss(&*a2.add($kk));
                    c20 = _mm256_fmadd_ps(x2, b0, c20); c21 = _mm256_fmadd_ps(x2, b1, c21);
                    let x3 = _mm256_broadcast_ss(&*a3.add($kk));
                    c30 = _mm256_fmadd_ps(x3, b0, c30); c31 = _mm256_fmadd_ps(x3, b1, c31);
                    let x4 = _mm256_broadcast_ss(&*a4.add($kk));
                    c40 = _mm256_fmadd_ps(x4, b0, c40); c41 = _mm256_fmadd_ps(x4, b1, c41);
                    let x5 = _mm256_broadcast_ss(&*a5.add($kk));
                    c50 = _mm256_fmadd_ps(x5, b0, c50); c51 = _mm256_fmadd_ps(x5, b1, c51);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= k_len {
                step!(kk); step!(kk + 1); step!(kk + 2); step!(kk + 3);
                kk += 4;
            }
            while kk < k_len { step!(kk); kk += 1; }
            _mm256_storeu_ps(c[0].as_mut_ptr(), c00); _mm256_storeu_ps(c[0].as_mut_ptr().add(8), c01);
            _mm256_storeu_ps(c[1].as_mut_ptr(), c10); _mm256_storeu_ps(c[1].as_mut_ptr().add(8), c11);
            _mm256_storeu_ps(c[2].as_mut_ptr(), c20); _mm256_storeu_ps(c[2].as_mut_ptr().add(8), c21);
            _mm256_storeu_ps(c[3].as_mut_ptr(), c30); _mm256_storeu_ps(c[3].as_mut_ptr().add(8), c31);
            _mm256_storeu_ps(c[4].as_mut_ptr(), c40); _mm256_storeu_ps(c[4].as_mut_ptr().add(8), c41);
            _mm256_storeu_ps(c[5].as_mut_ptr(), c50); _mm256_storeu_ps(c[5].as_mut_ptr().add(8), c51);
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_microkernel_rx16!(microkernel_1x16_f32_avx2, 1);
#[cfg(target_arch = "x86_64")]
define_microkernel_rx16!(microkernel_2x16_f32_avx2, 2);
#[cfg(target_arch = "x86_64")]
define_microkernel_rx16!(microkernel_3x16_f32_avx2, 3);
#[cfg(target_arch = "x86_64")]
define_microkernel_rx16!(microkernel_4x16_f32_avx2, 4);
#[cfg(target_arch = "x86_64")]
define_microkernel_rx16!(microkernel_5x16_f32_avx2, 5);
#[cfg(target_arch = "x86_64")]
define_microkernel_rx16!(microkernel_6x16_f32_avx2, 6);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_rows_16_f32_avx2(
    a_ptrs: &[*const f32],
    b_ptr: *const f32,
    k_len: usize,
    c: &mut [[f32; NR]],
    accumulate: bool,
) {
    match a_ptrs.len() {
        6 => microkernel_6x16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate),
        5 => microkernel_5x16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate),
        4 => microkernel_4x16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate),
        3 => microkernel_3x16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate),
        2 => microkernel_2x16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate),
        1 => microkernel_1x16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate),
        _ => {}
    }
}

/// Unpack a `[k_len, 16]` sub-panel of BF16/F16/I8 into an L1-resident `[k_len, 16]` f32 panel
/// so `M` rows in a macro-tile reuse the unpacked `f32` panel without repeating conversion!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_bf16_panel_avx2(src: *const u16, dst: *mut f32, k_len: usize) {
    use std::arch::x86_64::*;
    let total = k_len * 16;
    let mut i = 0usize;
    while i + 16 <= total {
        let v0 = _mm_loadu_si128(src.add(i) as *const __m128i);
        let v1 = _mm_loadu_si128(src.add(i + 8) as *const __m128i);
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v0)));
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v1)));
        _mm256_storeu_ps(dst.add(i), f0);
        _mm256_storeu_ps(dst.add(i + 8), f1);
        i += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn unpack_f16_panel_f16c(src: *const u16, dst: *mut f32, k_len: usize) {
    use std::arch::x86_64::*;
    let total = k_len * 16;
    let mut i = 0usize;
    while i + 16 <= total {
        let v0 = _mm_loadu_si128(src.add(i) as *const __m128i);
        let v1 = _mm_loadu_si128(src.add(i + 8) as *const __m128i);
        let f0 = _mm256_cvtph_ps(v0);
        let f1 = _mm256_cvtph_ps(v1);
        _mm256_storeu_ps(dst.add(i), f0);
        _mm256_storeu_ps(dst.add(i + 8), f1);
        i += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_i8_panel_avx2(src: *const i8, dst: *mut f32, k_len: usize) {
    use std::arch::x86_64::*;
    let total = k_len * 16;
    let mut i = 0usize;
    while i + 16 <= total {
        let raw = _mm_loadu_si128(src.add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
        let hi = _mm_srli_si128::<8>(raw);
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        _mm256_storeu_ps(dst.add(i), f0);
        _mm256_storeu_ps(dst.add(i + 8), f1);
        i += 16;
    }
}

fn unpack_panel_f32(w: &PackedMatrix, nb: usize, k0: usize, k_len: usize, buf: &mut Vec<f32>) {
    let need = k_len * NR;
    if buf.len() < need {
        buf.resize(need, 0.0);
    }
    let k_total = w.k();
    let off = (nb * k_total + k0) * NR;
    match w {
        #[cfg(haidass_mlx)]
        PackedMatrix::Mlx { .. } => unreachable!("resident projection"),
        PackedMatrix::F32 { data, .. } => {
            buf[..need].copy_from_slice(&data[off..off + need]);
        }
        PackedMatrix::Bf16 { data, .. } => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    unpack_bf16_panel_avx2(data.as_ptr().add(off), buf.as_mut_ptr(), k_len);
                }
                return;
            }
            for i in 0..need {
                buf[i] = bf16::from_bits(data[off + i]).to_f32();
            }
        }
        PackedMatrix::F16 { data, .. } => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                unsafe {
                    unpack_f16_panel_f16c(data.as_ptr().add(off), buf.as_mut_ptr(), k_len);
                }
                return;
            }
            for i in 0..need {
                buf[i] = f16::from_bits(data[off + i]).to_f32();
            }
        }
        PackedMatrix::I8Wo { qdata, .. } => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    unpack_i8_panel_avx2(qdata.as_ptr().add(off), buf.as_mut_ptr(), k_len);
                }
                return;
            }
            for i in 0..need {
                buf[i] = qdata[off + i] as f32;
            }
        }
        PackedMatrix::VnniG64 { .. } | PackedMatrix::VnniConv7 { .. } => {
            unreachable!("VNNI weights use direct vpdpbusd microkernel without f32 panel unpacking")
        }
    }
}

// ============================================================================
// AVX-VNNI (`vpdpbusd`) Per-Group G=64 Block-FWHT + Asymmetric-u8 W8A8 Engine
// ============================================================================

/// Exact in-place unnormalized Fast Walsh-Hadamard Transform (`H_N^T H_N = N * I`).
#[inline]
fn fwht_inplace_unnorm(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let a = buf[j];
                let b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht_8_in_reg_avx2(mut r: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Stage 1: stride 1
    let s1 = _mm256_permute_ps::<0xB1>(r);
    r = _mm256_blend_ps::<0xAA>(_mm256_add_ps(r, s1), _mm256_sub_ps(s1, r));
    // Stage 2: stride 2
    let s2 = _mm256_permute_ps::<0x4E>(r);
    r = _mm256_blend_ps::<0xCC>(_mm256_add_ps(r, s2), _mm256_sub_ps(s2, r));
    // Stage 3: stride 4
    let s4 = _mm256_permute2f128_ps::<0x01>(r, r);
    _mm256_blend_ps::<0xF0>(_mm256_add_ps(r, s4), _mm256_sub_ps(s4, r))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_min_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
    _mm_cvtss_f32(m1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
    _mm_cvtss_f32(m1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_quant32_u8_avx2(
    r0: std::arch::x86_64::__m256,
    r1: std::arch::x86_64::__m256,
    r2: std::arch::x86_64::__m256,
    r3: std::arch::x86_64::__m256,
    v_xmin: std::arch::x86_64::__m256,
    v_inv: std::arch::x86_64::__m256,
    v_zero: std::arch::x86_64::__m256,
    v_255: std::arch::x86_64::__m256,
    perm_idx: std::arch::x86_64::__m256i,
    dst: *mut u8,
) {
    use std::arch::x86_64::*;
    let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(r0, v_xmin), v_inv), v_zero),
        v_255,
    ));
    let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(r1, v_xmin), v_inv), v_zero),
        v_255,
    ));
    let q2 = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(r2, v_xmin), v_inv), v_zero),
        v_255,
    ));
    let q3 = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(r3, v_xmin), v_inv), v_zero),
        v_255,
    ));
    let p01 = _mm256_packs_epi32(q0, q1);
    let p23 = _mm256_packs_epi32(q2, q3);
    let u_perm = _mm256_packus_epi16(p01, p23);
    let ordered = _mm256_permutevar8x32_epi32(u_perm, perm_idx);
    _mm256_storeu_si256(dst as *mut __m256i, ordered);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "avxvnni")]
#[inline]
unsafe fn dpbusd_avxvnni(
    acc: std::arch::x86_64::__m256i,
    a_u8: std::arch::x86_64::__m256i,
    b_i8: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    let mut out = acc;
    core::arch::asm!(
        "{{vex}} vpdpbusd {dst}, {src1}, {src2}",
        dst = inout(ymm_reg) out,
        src1 = in(ymm_reg) a_u8,
        src2 = in(ymm_reg) b_i8,
        options(pure, nomem, nostack),
    );
    out
}

/// Rotate (`H_128` / `H_64` / `H_32` in-register FWHT) and asymmetrically quantize one activation row `x_row[k]`
/// into per-group full-range `u8` (`[0..255]`) + `[scale, xmin]` pairs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_g64_avx2(
    x_row: *const f32,
    k: usize,
    qa_out: *mut u8,
    sa_xmin_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let v_zero = _mm256_setzero_ps();
    let v_255 = _mm256_set1_ps(255.0);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let n_groups = vnni_num_groups(k);

    for g in 0..n_groups {
        let (k0, g_len) = vnni_group_span(k, g);
        let xp = x_row.add(k0);
        let qp = qa_out.add(k0);

        if g_len == 128 {
            let lo = [
                _mm256_loadu_ps(xp),
                _mm256_loadu_ps(xp.add(8)),
                _mm256_loadu_ps(xp.add(16)),
                _mm256_loadu_ps(xp.add(24)),
                _mm256_loadu_ps(xp.add(32)),
                _mm256_loadu_ps(xp.add(40)),
                _mm256_loadu_ps(xp.add(48)),
                _mm256_loadu_ps(xp.add(56)),
            ];
            let hi = [
                _mm256_loadu_ps(xp.add(64)),
                _mm256_loadu_ps(xp.add(72)),
                _mm256_loadu_ps(xp.add(80)),
                _mm256_loadu_ps(xp.add(88)),
                _mm256_loadu_ps(xp.add(96)),
                _mm256_loadu_ps(xp.add(104)),
                _mm256_loadu_ps(xp.add(112)),
                _mm256_loadu_ps(xp.add(120)),
            ];
            fwht128_quant_store_avx2(lo, hi, v_zero, v_255, perm_idx, qp, sa_xmin_out.add(g));
        } else if g_len == 64 {
            fwht64_quant_store_avx2(
                _mm256_loadu_ps(xp),
                _mm256_loadu_ps(xp.add(8)),
                _mm256_loadu_ps(xp.add(16)),
                _mm256_loadu_ps(xp.add(24)),
                _mm256_loadu_ps(xp.add(32)),
                _mm256_loadu_ps(xp.add(40)),
                _mm256_loadu_ps(xp.add(48)),
                _mm256_loadu_ps(xp.add(56)),
                v_zero,
                v_255,
                perm_idx,
                qp,
                sa_xmin_out.add(g),
            );
        } else if g_len == 32 {
            fwht32_quant_store_avx2(
                _mm256_loadu_ps(xp),
                _mm256_loadu_ps(xp.add(8)),
                _mm256_loadu_ps(xp.add(16)),
                _mm256_loadu_ps(xp.add(24)),
                v_zero,
                v_255,
                perm_idx,
                qp,
                sa_xmin_out.add(g),
            );
        } else {
            let mut xmin = f32::INFINITY;
            let mut xmax = f32::NEG_INFINITY;
            for i in 0..g_len {
                let v = *xp.add(i);
                if v < xmin {
                    xmin = v;
                }
                if v > xmax {
                    xmax = v;
                }
            }
            let span = xmax - xmin;
            let (scale, inv_s) = if span > 0.0 {
                (span / 255.0, 255.0 / span)
            } else {
                (0.0, 0.0)
            };
            *sa_xmin_out.add(g) = [scale, xmin];
            for i in 0..g_len {
                let q = ((*xp.add(i) - xmin) * inv_s).round().clamp(0.0, 255.0) as u8;
                *qp.add(i) = q;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht64_in_reg_avx2(
    r: [std::arch::x86_64::__m256; 8],
) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let r0 = fwht_8_in_reg_avx2(r[0]);
    let r1 = fwht_8_in_reg_avx2(r[1]);
    let r2 = fwht_8_in_reg_avx2(r[2]);
    let r3 = fwht_8_in_reg_avx2(r[3]);
    let r4 = fwht_8_in_reg_avx2(r[4]);
    let r5 = fwht_8_in_reg_avx2(r[5]);
    let r6 = fwht_8_in_reg_avx2(r[6]);
    let r7 = fwht_8_in_reg_avx2(r[7]);

    let (a0, a1) = (_mm256_add_ps(r0, r1), _mm256_sub_ps(r0, r1));
    let (a2, a3) = (_mm256_add_ps(r2, r3), _mm256_sub_ps(r2, r3));
    let (a4, a5) = (_mm256_add_ps(r4, r5), _mm256_sub_ps(r4, r5));
    let (a6, a7) = (_mm256_add_ps(r6, r7), _mm256_sub_ps(r6, r7));

    let (b0, b2) = (_mm256_add_ps(a0, a2), _mm256_sub_ps(a0, a2));
    let (b1, b3) = (_mm256_add_ps(a1, a3), _mm256_sub_ps(a1, a3));
    let (b4, b6) = (_mm256_add_ps(a4, a6), _mm256_sub_ps(a4, a6));
    let (b5, b7) = (_mm256_add_ps(a5, a7), _mm256_sub_ps(a5, a7));

    [
        _mm256_add_ps(b0, b4),
        _mm256_add_ps(b1, b5),
        _mm256_add_ps(b2, b6),
        _mm256_add_ps(b3, b7),
        _mm256_sub_ps(b0, b4),
        _mm256_sub_ps(b1, b5),
        _mm256_sub_ps(b2, b6),
        _mm256_sub_ps(b3, b7),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht128_quant_store_avx2(
    lo_in: [std::arch::x86_64::__m256; 8],
    hi_in: [std::arch::x86_64::__m256; 8],
    v_zero: std::arch::x86_64::__m256,
    v_255: std::arch::x86_64::__m256,
    perm_idx: std::arch::x86_64::__m256i,
    qp: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let lo_h = fwht64_in_reg_avx2(lo_in);
    let mut lo_buf = [0.0f32; 64];
    for i in 0..8 {
        _mm256_storeu_ps(lo_buf.as_mut_ptr().add(i * 8), lo_h[i]);
    }
    let hi_h = fwht64_in_reg_avx2(hi_in);

    let mut vmin = _mm256_set1_ps(f32::INFINITY);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut hi_out = [_mm256_setzero_ps(); 8];
    for i in 0..8 {
        let l = _mm256_loadu_ps(lo_buf.as_ptr().add(i * 8));
        let h = hi_h[i];
        let u = _mm256_add_ps(l, h);
        let v = _mm256_sub_ps(l, h);
        _mm256_storeu_ps(lo_buf.as_mut_ptr().add(i * 8), u);
        hi_out[i] = v;
        vmin = _mm256_min_ps(vmin, _mm256_min_ps(u, v));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(u, v));
    }

    let xmin = hmin_avx2(vmin);
    let xmax = hmax_avx2(vmax);
    let span = xmax - xmin;
    let (scale, inv_s) = if span > 0.0 {
        (span / 255.0, 255.0 / span)
    } else {
        (0.0, 0.0)
    };
    *sa_out = [scale, xmin];
    let v_xmin = _mm256_set1_ps(xmin);
    let v_inv = _mm256_set1_ps(inv_s);
    store_quant32_u8_avx2(
        _mm256_loadu_ps(lo_buf.as_ptr()),
        _mm256_loadu_ps(lo_buf.as_ptr().add(8)),
        _mm256_loadu_ps(lo_buf.as_ptr().add(16)),
        _mm256_loadu_ps(lo_buf.as_ptr().add(24)),
        v_xmin,
        v_inv,
        v_zero,
        v_255,
        perm_idx,
        qp,
    );
    store_quant32_u8_avx2(
        _mm256_loadu_ps(lo_buf.as_ptr().add(32)),
        _mm256_loadu_ps(lo_buf.as_ptr().add(40)),
        _mm256_loadu_ps(lo_buf.as_ptr().add(48)),
        _mm256_loadu_ps(lo_buf.as_ptr().add(56)),
        v_xmin,
        v_inv,
        v_zero,
        v_255,
        perm_idx,
        qp.add(32),
    );
    store_quant32_u8_avx2(
        hi_out[0], hi_out[1], hi_out[2], hi_out[3], v_xmin, v_inv, v_zero, v_255, perm_idx, qp.add(64),
    );
    store_quant32_u8_avx2(
        hi_out[4], hi_out[5], hi_out[6], hi_out[7], v_xmin, v_inv, v_zero, v_255, perm_idx, qp.add(96),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht64_quant_store_avx2(
    mut r0: std::arch::x86_64::__m256,
    mut r1: std::arch::x86_64::__m256,
    mut r2: std::arch::x86_64::__m256,
    mut r3: std::arch::x86_64::__m256,
    mut r4: std::arch::x86_64::__m256,
    mut r5: std::arch::x86_64::__m256,
    mut r6: std::arch::x86_64::__m256,
    mut r7: std::arch::x86_64::__m256,
    v_zero: std::arch::x86_64::__m256,
    v_255: std::arch::x86_64::__m256,
    perm_idx: std::arch::x86_64::__m256i,
    qp: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    r0 = fwht_8_in_reg_avx2(r0);
    r1 = fwht_8_in_reg_avx2(r1);
    r2 = fwht_8_in_reg_avx2(r2);
    r3 = fwht_8_in_reg_avx2(r3);
    r4 = fwht_8_in_reg_avx2(r4);
    r5 = fwht_8_in_reg_avx2(r5);
    r6 = fwht_8_in_reg_avx2(r6);
    r7 = fwht_8_in_reg_avx2(r7);

    let (a0, a1) = (_mm256_add_ps(r0, r1), _mm256_sub_ps(r0, r1));
    let (a2, a3) = (_mm256_add_ps(r2, r3), _mm256_sub_ps(r2, r3));
    let (a4, a5) = (_mm256_add_ps(r4, r5), _mm256_sub_ps(r4, r5));
    let (a6, a7) = (_mm256_add_ps(r6, r7), _mm256_sub_ps(r6, r7));

    let (b0, b2) = (_mm256_add_ps(a0, a2), _mm256_sub_ps(a0, a2));
    let (b1, b3) = (_mm256_add_ps(a1, a3), _mm256_sub_ps(a1, a3));
    let (b4, b6) = (_mm256_add_ps(a4, a6), _mm256_sub_ps(a4, a6));
    let (b5, b7) = (_mm256_add_ps(a5, a7), _mm256_sub_ps(a5, a7));

    r0 = _mm256_add_ps(b0, b4);
    r4 = _mm256_sub_ps(b0, b4);
    r1 = _mm256_add_ps(b1, b5);
    r5 = _mm256_sub_ps(b1, b5);
    r2 = _mm256_add_ps(b2, b6);
    r6 = _mm256_sub_ps(b2, b6);
    r3 = _mm256_add_ps(b3, b7);
    r7 = _mm256_sub_ps(b3, b7);

    let vmin = _mm256_min_ps(
        _mm256_min_ps(_mm256_min_ps(r0, r1), _mm256_min_ps(r2, r3)),
        _mm256_min_ps(_mm256_min_ps(r4, r5), _mm256_min_ps(r6, r7)),
    );
    let vmax = _mm256_max_ps(
        _mm256_max_ps(_mm256_max_ps(r0, r1), _mm256_max_ps(r2, r3)),
        _mm256_max_ps(_mm256_max_ps(r4, r5), _mm256_max_ps(r6, r7)),
    );
    let xmin = hmin_avx2(vmin);
    let xmax = hmax_avx2(vmax);
    let span = xmax - xmin;
    let (scale, inv_s) = if span > 0.0 {
        (span / 255.0, 255.0 / span)
    } else {
        (0.0, 0.0)
    };
    *sa_out = [scale, xmin];
    let v_xmin = _mm256_set1_ps(xmin);
    let v_inv = _mm256_set1_ps(inv_s);
    store_quant32_u8_avx2(r0, r1, r2, r3, v_xmin, v_inv, v_zero, v_255, perm_idx, qp);
    store_quant32_u8_avx2(r4, r5, r6, r7, v_xmin, v_inv, v_zero, v_255, perm_idx, qp.add(32));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht32_quant_store_avx2(
    x0: std::arch::x86_64::__m256,
    x1: std::arch::x86_64::__m256,
    x2: std::arch::x86_64::__m256,
    x3: std::arch::x86_64::__m256,
    v_zero: std::arch::x86_64::__m256,
    v_255: std::arch::x86_64::__m256,
    perm_idx: std::arch::x86_64::__m256i,
    qp: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let a0 = fwht_8_in_reg_avx2(x0);
    let a1 = fwht_8_in_reg_avx2(x1);
    let a2 = fwht_8_in_reg_avx2(x2);
    let a3 = fwht_8_in_reg_avx2(x3);
    let (b0, b1) = (_mm256_add_ps(a0, a1), _mm256_sub_ps(a0, a1));
    let (b2, b3) = (_mm256_add_ps(a2, a3), _mm256_sub_ps(a2, a3));
    let r0 = _mm256_add_ps(b0, b2);
    let r2 = _mm256_sub_ps(b0, b2);
    let r1 = _mm256_add_ps(b1, b3);
    let r3 = _mm256_sub_ps(b1, b3);
    let vmin = _mm256_min_ps(_mm256_min_ps(r0, r1), _mm256_min_ps(r2, r3));
    let vmax = _mm256_max_ps(_mm256_max_ps(r0, r1), _mm256_max_ps(r2, r3));
    let xmin = hmin_avx2(vmin);
    let xmax = hmax_avx2(vmax);
    let span = xmax - xmin;
    let (scale, inv_s) = if span > 0.0 {
        (span / 255.0, 255.0 / span)
    } else {
        (0.0, 0.0)
    };
    *sa_out = [scale, xmin];
    let v_xmin = _mm256_set1_ps(xmin);
    let v_inv = _mm256_set1_ps(inv_s);
    store_quant32_u8_avx2(r0, r1, r2, r3, v_xmin, v_inv, v_zero, v_255, perm_idx, qp);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht16_quant_store_avx2(
    x0: std::arch::x86_64::__m256,
    x1: std::arch::x86_64::__m256,
    v_zero: std::arch::x86_64::__m256,
    v_255: std::arch::x86_64::__m256,
    qp: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let a0 = fwht_8_in_reg_avx2(x0);
    let a1 = fwht_8_in_reg_avx2(x1);
    let r0 = _mm256_add_ps(a0, a1);
    let r1 = _mm256_sub_ps(a0, a1);
    let xmin = hmin_avx2(_mm256_min_ps(r0, r1));
    let xmax = hmax_avx2(_mm256_max_ps(r0, r1));
    let span = xmax - xmin;
    let (scale, inv_s) = if span > 0.0 {
        (span / 255.0, 255.0 / span)
    } else {
        (0.0, 0.0)
    };
    *sa_out = [scale, xmin];
    let v_xmin = _mm256_set1_ps(xmin);
    let v_inv = _mm256_set1_ps(inv_s);
    let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(r0, v_xmin), v_inv), v_zero),
        v_255,
    ));
    let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(r1, v_xmin), v_inv), v_zero),
        v_255,
    ));
    let p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256::<1>(q0));
    let p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256::<1>(q1));
    _mm_storeu_si128(qp as *mut __m128i, _mm_packus_epi16(p0, p1));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht32_in_reg_avx2(
    x0: std::arch::x86_64::__m256,
    x1: std::arch::x86_64::__m256,
    x2: std::arch::x86_64::__m256,
    x3: std::arch::x86_64::__m256,
) -> [std::arch::x86_64::__m256; 4] {
    use std::arch::x86_64::*;
    let a0 = fwht_8_in_reg_avx2(x0);
    let a1 = fwht_8_in_reg_avx2(x1);
    let a2 = fwht_8_in_reg_avx2(x2);
    let a3 = fwht_8_in_reg_avx2(x3);
    let (b0, b1) = (_mm256_add_ps(a0, a1), _mm256_sub_ps(a0, a1));
    let (b2, b3) = (_mm256_add_ps(a2, a3), _mm256_sub_ps(a2, a3));
    [
        _mm256_add_ps(b0, b2),
        _mm256_add_ps(b1, b3),
        _mm256_sub_ps(b0, b2),
        _mm256_sub_ps(b1, b3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn snake1d_row_to_vnni_avx2(
    src: *const f32,
    alpha: *const f32,
    inv_alpha: *const f32,
    c: usize,
    rot_len: usize,
    g_len: usize,
    qa_out: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let v_zero = _mm256_setzero_ps();
    let v_255 = _mm256_set1_ps(255.0_f32);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let n_groups = c / g_len;
    macro_rules! sn8 {
        ($off:expr) => {
            snake_vec8_inv_avx2(
                _mm256_loadu_ps(src.add($off)),
                _mm256_loadu_ps(alpha.add($off)),
                _mm256_loadu_ps(inv_alpha.add($off)),
            )
        };
    }
    if g_len == 96 && rot_len == 32 {
        // Single-group C=96 with 3x H_32 rotation: 3x fewer dequants in VnniConv7!
        let r0 = fwht32_in_reg_avx2(sn8!(0), sn8!(8), sn8!(16), sn8!(24));
        let r1 = fwht32_in_reg_avx2(sn8!(32), sn8!(40), sn8!(48), sn8!(56));
        let r2 = fwht32_in_reg_avx2(sn8!(64), sn8!(72), sn8!(80), sn8!(88));
        let min0 = _mm256_min_ps(_mm256_min_ps(r0[0], r0[1]), _mm256_min_ps(r0[2], r0[3]));
        let min1 = _mm256_min_ps(_mm256_min_ps(r1[0], r1[1]), _mm256_min_ps(r1[2], r1[3]));
        let min2 = _mm256_min_ps(_mm256_min_ps(r2[0], r2[1]), _mm256_min_ps(r2[2], r2[3]));
        let max0 = _mm256_max_ps(_mm256_max_ps(r0[0], r0[1]), _mm256_max_ps(r0[2], r0[3]));
        let max1 = _mm256_max_ps(_mm256_max_ps(r1[0], r1[1]), _mm256_max_ps(r1[2], r1[3]));
        let max2 = _mm256_max_ps(_mm256_max_ps(r2[0], r2[1]), _mm256_max_ps(r2[2], r2[3]));
        let xmin = hmin_avx2(_mm256_min_ps(_mm256_min_ps(min0, min1), min2));
        let xmax = hmax_avx2(_mm256_max_ps(_mm256_max_ps(max0, max1), max2));
        let span = xmax - xmin;
        let (scale, inv_s) = if span > 0.0 { (span / 255.0, 255.0 / span) } else { (0.0, 0.0) };
        *sa_out = [scale, xmin];
        let v_xmin = _mm256_set1_ps(xmin);
        let v_inv = _mm256_set1_ps(inv_s);
        store_quant32_u8_avx2(r0[0], r0[1], r0[2], r0[3], v_xmin, v_inv, v_zero, v_255, perm_idx, qa_out);
        store_quant32_u8_avx2(r1[0], r1[1], r1[2], r1[3], v_xmin, v_inv, v_zero, v_255, perm_idx, qa_out.add(32));
        store_quant32_u8_avx2(r2[0], r2[1], r2[2], r2[3], v_xmin, v_inv, v_zero, v_255, perm_idx, qa_out.add(64));
        return;
    }
    if g_len == 192 && rot_len == 64 {
        // Single-group C=192 with 3x H_64 rotation
        let mut tmp = [0.0f32; 192];
        let mut vmin = _mm256_set1_ps(f32::INFINITY);
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        for blk in 0..3usize {
            let k0 = blk * 64;
            let rh = fwht64_in_reg_avx2([
                sn8!(k0), sn8!(k0 + 8), sn8!(k0 + 16), sn8!(k0 + 24),
                sn8!(k0 + 32), sn8!(k0 + 40), sn8!(k0 + 48), sn8!(k0 + 56),
            ]);
            for i in 0..8 {
                _mm256_storeu_ps(tmp.as_mut_ptr().add(k0 + i * 8), rh[i]);
                vmin = _mm256_min_ps(vmin, rh[i]);
                vmax = _mm256_max_ps(vmax, rh[i]);
            }
        }
        let xmin = hmin_avx2(vmin);
        let xmax = hmax_avx2(vmax);
        let span = xmax - xmin;
        let (scale, inv_s) = if span > 0.0 { (span / 255.0, 255.0 / span) } else { (0.0, 0.0) };
        *sa_out = [scale, xmin];
        let v_xmin = _mm256_set1_ps(xmin);
        let v_inv = _mm256_set1_ps(inv_s);
        for off in (0..192usize).step_by(32) {
            store_quant32_u8_avx2(
                _mm256_loadu_ps(tmp.as_ptr().add(off)),
                _mm256_loadu_ps(tmp.as_ptr().add(off + 8)),
                _mm256_loadu_ps(tmp.as_ptr().add(off + 16)),
                _mm256_loadu_ps(tmp.as_ptr().add(off + 24)),
                v_xmin, v_inv, v_zero, v_255, perm_idx, qa_out.add(off),
            );
        }
        return;
    }
    if g_len == 64 {
        for g in 0..n_groups {
            let k0 = g * 64;
            fwht64_quant_store_avx2(
                sn8!(k0),
                sn8!(k0 + 8),
                sn8!(k0 + 16),
                sn8!(k0 + 24),
                sn8!(k0 + 32),
                sn8!(k0 + 40),
                sn8!(k0 + 48),
                sn8!(k0 + 56),
                v_zero,
                v_255,
                perm_idx,
                qa_out.add(k0),
                sa_out.add(g),
            );
        }
    } else if g_len == 32 {
        for g in 0..n_groups {
            let k0 = g * 32;
            fwht32_quant_store_avx2(
                sn8!(k0),
                sn8!(k0 + 8),
                sn8!(k0 + 16),
                sn8!(k0 + 24),
                v_zero,
                v_255,
                perm_idx,
                qa_out.add(k0),
                sa_out.add(g),
            );
        }
    } else {
        for g in 0..n_groups {
            let k0 = g * 16;
            fwht16_quant_store_avx2(
                sn8!(k0),
                sn8!(k0 + 8),
                v_zero,
                v_255,
                qa_out.add(k0),
                sa_out.add(g),
            );
        }
    }
}

/// Fused `Snake1d(x, alpha)` -> Block-FWHT (`rot_len`) -> Asymmetric `u8` (`g_len`) directly into `scratch`!
/// Quantizes each time row ONCE and reuses it across all 7 taps of `conv1d_k7_vnni_prequant_parallel`.
#[allow(clippy::too_many_arguments)]
pub fn snake1d_to_vnni_parallel(
    pool: &CpuPool,
    src: &[f32],
    alpha: &[f32],
    len: usize,
    rot_len: usize,
    g_len: usize,
    fast_snake: bool,
    scratch: &mut VnniActScratch,
) {
    let c = alpha.len();
    debug_assert_eq!(src.len(), len * c);
    debug_assert!(matches!(rot_len, 16 | 32 | 64) && g_len % rot_len == 0 && c % g_len == 0);
    let n_groups = c / g_len;
    let need_q = len * c;
    let need_s = len * n_groups;
    if scratch.qa.len() < need_q {
        scratch.qa.resize(need_q, 0);
    }
    if scratch.sa_xmin.len() < need_s {
        scratch.sa_xmin.resize(need_s, [0.0; 2]);
    }
    let src_ptr = src.as_ptr() as usize;
    let qa_ptr = scratch.qa.as_mut_ptr() as usize;
    let sa_ptr = scratch.sa_xmin.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma && fast_snake;
    let inv_alpha: Vec<f32> = alpha.iter().map(|&a| 1.0 / (a + 1e-9_f32)).collect();

    let run_range = |r0: usize, r1: usize| {
        let mut buf = [0.0f32; 192];
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    snake1d_row_to_vnni_avx2(
                        (src_ptr as *const f32).add(r * c),
                        alpha.as_ptr(),
                        inv_alpha.as_ptr(),
                        c,
                        rot_len,
                        g_len,
                        (qa_ptr as *mut u8).add(r * c),
                        (sa_ptr as *mut [f32; 2]).add(r * n_groups),
                    );
                }
                continue;
            }
            let _ = has_avx2_fma;
            let srow = unsafe { std::slice::from_raw_parts((src_ptr as *const f32).add(r * c), c) };
            let qrow = unsafe { std::slice::from_raw_parts_mut((qa_ptr as *mut u8).add(r * c), c) };
            let sdst = unsafe {
                std::slice::from_raw_parts_mut((sa_ptr as *mut [f32; 2]).add(r * n_groups), n_groups)
            };
            for g in 0..n_groups {
                let k0 = g * g_len;
                for i in 0..g_len {
                    buf[i] = snake_scalar(srow[k0 + i], alpha[k0 + i]);
                }
                for b0 in (0..g_len).step_by(rot_len) {
                    fwht_inplace_unnorm(&mut buf[b0..b0 + rot_len]);
                }
                let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in &buf[..g_len] {
                    xmin = xmin.min(v);
                    xmax = xmax.max(v);
                }
                let span = xmax - xmin;
                let (sc, inv_s) = if span > 0.0 { (span / 255.0, 255.0 / span) } else { (0.0, 0.0) };
                sdst[g] = [sc, xmin];
                for i in 0..g_len {
                    qrow[k0 + i] = ((buf[i] - xmin) * inv_s).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    };

    let chunk_rows = (8192 / c).max(16);
    let tasks = len.div_ceil(chunk_rows);
    if tasks == 1 || len * c < 32_768 {
        run_range(0, len);
    } else {
        pool.parallel_tasks(tasks, |_wid, t| {
            let r0 = t * chunk_rows;
            let r1 = (r0 + chunk_rows).min(len);
            run_range(r0, r1);
        });
    }
}

/// Register-blocked AVX-VNNI (`vpdpbusd`) 6x16 interior 7-tap Conv1d microkernel!
/// Runs all 7 taps × `n_groups` (`3`) from an L1d-resident weight block (`5.25..21 KB`) straight into `c_out6`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
#[inline]
unsafe fn microkernel_6x16_conv7_vnni_interior_avx2(
    qa_ptr: *const u8,
    sa_ptr: *const [f32; 2],
    t_base: usize,
    c_in: usize,
    g_len: usize,
    n_groups: usize,
    dilation: usize,
    b_qdata_nb: *const i8,
    b_scale_nb: *const f32,
    b_csum_nb: *const f32,
    c_out6: &mut [[f32; NR]; 6],
) {
    use std::arch::x86_64::*;
    let tap_q_stride = (c_in / 4) * 64;
    let tap_s_stride = n_groups * NR;
    let g_k4 = g_len / 4;
    let d_isize = dilation as isize;
    let mut first_write = true;

    for tap in 0..7usize {
        let src_t = (t_base as isize + (tap as isize - 3) * d_isize) as usize;
        let qa0 = qa_ptr.add(src_t * c_in);
        let qa1 = qa0.add(c_in);
        let qa2 = qa1.add(c_in);
        let qa3 = qa2.add(c_in);
        let qa4 = qa3.add(c_in);
        let qa5 = qa4.add(c_in);
        let sa0 = sa_ptr.add(src_t * n_groups);
        let sa1 = sa0.add(n_groups);
        let sa2 = sa1.add(n_groups);
        let sa3 = sa2.add(n_groups);
        let sa4 = sa3.add(n_groups);
        let sa5 = sa4.add(n_groups);

        let bq_tap = b_qdata_nb.add(tap * tap_q_stride);
        let bs_tap = b_scale_nb.add(tap * tap_s_stride);
        let bc_tap = b_csum_nb.add(tap * tap_s_stride);

        for g in 0..n_groups {
            let k0 = g * g_len;
            let bp_g = bq_tap.add((k0 / 4) * 64);

            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a10 = _mm256_setzero_si256();
            let mut a11 = _mm256_setzero_si256();
            let mut a20 = _mm256_setzero_si256();
            let mut a21 = _mm256_setzero_si256();
            let mut a30 = _mm256_setzero_si256();
            let mut a31 = _mm256_setzero_si256();
            let mut a40 = _mm256_setzero_si256();
            let mut a41 = _mm256_setzero_si256();
            let mut a50 = _mm256_setzero_si256();
            let mut a51 = _mm256_setzero_si256();

            macro_rules! vstep {
                ($s:expr) => {{
                    let bp = bp_g.add($s * 64);
                    let b0 = _mm256_loadu_si256(bp as *const __m256i);
                    let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
                    let off = k0 + $s * 4;
                    let v0 = _mm256_set1_epi32(*(qa0.add(off) as *const i32));
                    a00 = dpbusd_avxvnni(a00, v0, b0);
                    a01 = dpbusd_avxvnni(a01, v0, b1);
                    let v1 = _mm256_set1_epi32(*(qa1.add(off) as *const i32));
                    a10 = dpbusd_avxvnni(a10, v1, b0);
                    a11 = dpbusd_avxvnni(a11, v1, b1);
                    let v2 = _mm256_set1_epi32(*(qa2.add(off) as *const i32));
                    a20 = dpbusd_avxvnni(a20, v2, b0);
                    a21 = dpbusd_avxvnni(a21, v2, b1);
                    let v3 = _mm256_set1_epi32(*(qa3.add(off) as *const i32));
                    a30 = dpbusd_avxvnni(a30, v3, b0);
                    a31 = dpbusd_avxvnni(a31, v3, b1);
                    let v4 = _mm256_set1_epi32(*(qa4.add(off) as *const i32));
                    a40 = dpbusd_avxvnni(a40, v4, b0);
                    a41 = dpbusd_avxvnni(a41, v4, b1);
                    let v5 = _mm256_set1_epi32(*(qa5.add(off) as *const i32));
                    a50 = dpbusd_avxvnni(a50, v5, b0);
                    a51 = dpbusd_avxvnni(a51, v5, b1);
                }};
            }

            let mut s = 0usize;
            while s + 4 <= g_k4 {
                vstep!(s);
                vstep!(s + 1);
                vstep!(s + 2);
                vstep!(s + 3);
                s += 4;
            }
            while s < g_k4 {
                vstep!(s);
                s += 1;
            }

            let sw0 = _mm256_loadu_ps(bs_tap.add(g * NR));
            let sw1 = _mm256_loadu_ps(bs_tap.add(g * NR + 8));
            let wss0 = _mm256_loadu_ps(bc_tap.add(g * NR));
            let wss1 = _mm256_loadu_ps(bc_tap.add(g * NR + 8));

            macro_rules! deq_row {
                ($idx:expr, $sap:expr, $acc0:expr, $acc1:expr) => {{
                    let pair = *$sap.add(g);
                    let sa_v = _mm256_set1_ps(pair[0]);
                    let xm_v = _mm256_set1_ps(pair[1]);
                    let d0 = _mm256_cvtepi32_ps($acc0);
                    let d1 = _mm256_cvtepi32_ps($acc1);
                    if first_write {
                        let o0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(sa_v, sw0), _mm256_mul_ps(xm_v, wss0));
                        let o1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(sa_v, sw1), _mm256_mul_ps(xm_v, wss1));
                        _mm256_storeu_ps(c_out6[$idx].as_mut_ptr(), o0);
                        _mm256_storeu_ps(c_out6[$idx].as_mut_ptr().add(8), o1);
                    } else {
                        let p0 = _mm256_fmadd_ps(xm_v, wss0, _mm256_loadu_ps(c_out6[$idx].as_ptr()));
                        let p1 = _mm256_fmadd_ps(xm_v, wss1, _mm256_loadu_ps(c_out6[$idx].as_ptr().add(8)));
                        _mm256_storeu_ps(c_out6[$idx].as_mut_ptr(), _mm256_fmadd_ps(d0, _mm256_mul_ps(sa_v, sw0), p0));
                        _mm256_storeu_ps(c_out6[$idx].as_mut_ptr().add(8), _mm256_fmadd_ps(d1, _mm256_mul_ps(sa_v, sw1), p1));
                    }
                }};
            }

            deq_row!(0, sa0, a00, a01);
            deq_row!(1, sa1, a10, a11);
            deq_row!(2, sa2, a20, a21);
            deq_row!(3, sa3, a30, a31);
            deq_row!(4, sa4, a40, a41);
            deq_row!(5, sa5, a50, a51);
            first_write = false;
        }
    }
}

/// Parallel 7-tap dilated Conv1d using pre-quantized `VnniActScratch` (from `snake1d_to_vnni_parallel`)
/// and `PackedMatrix::VnniConv7` weights!
#[allow(clippy::too_many_arguments)]
pub fn conv1d_k7_vnni_prequant_parallel(
    pool: &CpuPool,
    scratch: &VnniActScratch,
    len: usize,
    c_in: usize,
    dilation: usize,
    w: &PackedMatrix,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
) {
    let PackedMatrix::VnniConv7 {
        n: c_out,
        c_in: w_cin,
        rot_len: _,
        g_len,
        n_groups,
        qdata,
        w_scale,
        w_scaled_sum,
    } = w
    else {
        panic!("conv1d_k7_vnni_prequant_parallel requires PackedMatrix::VnniConv7");
    };
    let (c_out, g_len, n_groups) = (*c_out, *g_len, *n_groups);
    debug_assert_eq!(c_in, *w_cin);
    if len == 0 || c_out == 0 {
        return;
    }

    let n_blocks = c_out.div_ceil(NR);
    let mc: usize = if len <= 192 { len.min(96) } else { 192 };
    let t_tiles = len.div_ceil(mc);
    let nb_per_task: usize = if c_out >= 192 && t_tiles >= 32 {
        3
    } else if t_tiles >= 64 {
        2
    } else {
        1
    };
    let n_nb_groups = n_blocks.div_ceil(nb_per_task);
    let total_tasks = t_tiles * n_nb_groups;

    let qa_ptr = scratch.qa.as_ptr() as usize;
    let sa_ptr = scratch.sa_xmin.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let has_vnni = pool.topology.has_avx2 && pool.topology.has_fma && pool.topology.has_avxvnni;
    let has_avx2 = pool.topology.has_avx2;
    let d_isize = dilation as isize;
    let len_isize = len as isize;
    let pad3 = 3 * dilation;
    let tap_q_stride = (c_in / 4) * 64;
    let tap_s_stride = n_groups * NR;

    let run_task = |task_idx: usize| {
        let tt = task_idx / n_nb_groups;
        let ng = task_idx % n_nb_groups;
        let t0 = tt * mc;
        let t1 = (t0 + mc).min(len);
        let t_len = t1 - t0;
        let nb_start = ng * nb_per_task;
        let nb_end = (nb_start + nb_per_task).min(n_blocks);
        let y_base = y_ptr as *mut f32;
        let zero_q = [0u8; 384];
        let zero_s = [[0.0f32; 2]; 24];

        let mut c6 = [[0.0f32; NR]; 6];
        for nb in nb_start..nb_end {
            let n0 = nb * NR;
            let lanes = (c_out - n0).min(NR);
            let bq_nb = unsafe { qdata.as_ptr().add(nb * 7 * tap_q_stride) };
            let bs_nb = unsafe { w_scale.as_ptr().add(nb * 7 * tap_s_stride) };
            let bc_nb = unsafe { w_scaled_sum.as_ptr().add(nb * 7 * tap_s_stride) };

            let mut rt = 0usize;
            while rt < t_len {
                let r_cnt = (t_len - rt).min(MR);
                let t_base = t0 + rt;
                #[cfg(target_arch = "x86_64")]
                if has_vnni && r_cnt == 6 && t_base >= pad3 && t_base + 5 + pad3 < len {
                    unsafe {
                        microkernel_6x16_conv7_vnni_interior_avx2(
                            qa_ptr as *const u8,
                            sa_ptr as *const [f32; 2],
                            t_base,
                            c_in,
                            g_len,
                            n_groups,
                            dilation,
                            bq_nb,
                            bs_nb,
                            bc_nb,
                            &mut c6,
                        );
                        store_conv_epilogue_rows(
                            &c6[..6],
                            y_base,
                            t_base,
                            c_out,
                            n0,
                            lanes,
                            epilogue,
                            has_avx2,
                        );
                    }
                    rt += 6;
                    continue;
                }
                let _ = has_vnni;
                // Boundary or remainder microtile (general scalar/fallback)
                for r in 0..r_cnt {
                    c6[r] = [0.0f32; NR];
                }
                unsafe {
                    for tap in 0..7usize {
                        let shift = (tap as isize - 3) * d_isize;
                        let bq_tap = bq_nb.add(tap * tap_q_stride);
                        let bs_tap = bs_nb.add(tap * tap_s_stride);
                        let bc_tap = bc_nb.add(tap * tap_s_stride);
                        for r in 0..r_cnt {
                            let src_t = (t_base + r) as isize + shift;
                            let (qp, sp) = if src_t >= 0 && src_t < len_isize {
                                (
                                    (qa_ptr as *const u8).add((src_t as usize) * c_in),
                                    (sa_ptr as *const [f32; 2]).add((src_t as usize) * n_groups),
                                )
                            } else {
                                (zero_q.as_ptr(), zero_s.as_ptr())
                            };
                            for g in 0..n_groups {
                                let k0 = g * g_len;
                                let g_k4 = g_len / 4;
                                let bp_g = bq_tap.add((k0 / 4) * 64);
                                let mut acc = [0i32; NR];
                                for s in 0..g_k4 {
                                    let bp = bp_g.add(s * 64);
                                    let a0 = *qp.add(k0 + s * 4) as i32;
                                    let a1 = *qp.add(k0 + s * 4 + 1) as i32;
                                    let a2 = *qp.add(k0 + s * 4 + 2) as i32;
                                    let a3 = *qp.add(k0 + s * 4 + 3) as i32;
                                    for half in 0..2 {
                                        for l in 0..8 {
                                            let off = half * 32 + l * 4;
                                            acc[half * 8 + l] += a0 * (*bp.add(off) as i32)
                                                + a1 * (*bp.add(off + 1) as i32)
                                                + a2 * (*bp.add(off + 2) as i32)
                                                + a3 * (*bp.add(off + 3) as i32);
                                        }
                                    }
                                }
                                let [sa_v, xm_v] = *sp.add(g);
                                for l in 0..NR {
                                    let sw = *bs_tap.add(g * NR + l);
                                    let wss = *bc_tap.add(g * NR + l);
                                    c6[r][l] += (acc[l] as f32) * sa_v * sw + xm_v * wss;
                                }
                            }
                        }
                    }
                    store_conv_epilogue_rows(
                        &c6[..r_cnt],
                        y_base,
                        t_base,
                        c_out,
                        n0,
                        lanes,
                        epilogue,
                        has_avx2,
                    );
                }
                rt += r_cnt;
            }
        }
    };

    if total_tasks == 1 || len * c_in * c_out < 100_000 {
        for t in 0..total_tasks {
            run_task(t);
        }
    } else {
        let batch = if total_tasks >= pool.num_threads * 16 { 2 } else { 1 };
        pool.parallel_tasks_adaptive(total_tasks, batch, |_wid, t| run_task(t));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn adaln_row_to_vnni_g64_avx2(
    xr: *const f32,
    shift: *const f32,
    scale: *const f32,
    d: usize,
    inv_d: f32,
    eps: f32,
    qa_out: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let ss = sum_sq_row_avx2(xr, d);
    let v_inv = _mm256_set1_ps((ss * inv_d + eps).sqrt().recip());
    let v_one = _mm256_set1_ps(1.0_f32);
    let v_zero = _mm256_setzero_ps();
    let v_255 = _mm256_set1_ps(255.0_f32);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let n_groups = vnni_num_groups(d);
    macro_rules! ad8 {
        ($off:expr) => {{
            let x = _mm256_mul_ps(_mm256_loadu_ps(xr.add($off)), v_inv);
            let s = _mm256_add_ps(v_one, _mm256_loadu_ps(scale.add($off)));
            round_bf16_vec8_avx2(_mm256_fmadd_ps(x, s, _mm256_loadu_ps(shift.add($off))))
        }};
    }
    for g in 0..n_groups {
        let (k0, g_len) = vnni_group_span(d, g);
        if g_len == 128 {
            let lo = [
                ad8!(k0), ad8!(k0 + 8), ad8!(k0 + 16), ad8!(k0 + 24),
                ad8!(k0 + 32), ad8!(k0 + 40), ad8!(k0 + 48), ad8!(k0 + 56),
            ];
            let hi = [
                ad8!(k0 + 64), ad8!(k0 + 72), ad8!(k0 + 80), ad8!(k0 + 88),
                ad8!(k0 + 96), ad8!(k0 + 104), ad8!(k0 + 112), ad8!(k0 + 120),
            ];
            fwht128_quant_store_avx2(lo, hi, v_zero, v_255, perm_idx, qa_out.add(k0), sa_out.add(g));
        } else {
            fwht64_quant_store_avx2(
                ad8!(k0), ad8!(k0 + 8), ad8!(k0 + 16), ad8!(k0 + 24),
                ad8!(k0 + 32), ad8!(k0 + 40), ad8!(k0 + 48), ad8!(k0 + 56),
                v_zero, v_255, perm_idx, qa_out.add(k0), sa_out.add(g),
            );
        }
    }
}

/// Fused LowRankAdaLN -> RNE BF16 -> Block-FWHT (`H_128`/`H_64`) -> Asymmetric `u8` directly into `scratch`!
/// Eliminates intermediate `[rows, 1280]` f32 memory round-trip and saves 1 thread barrier per sublayer.
#[allow(clippy::too_many_arguments)]
pub fn lowrank_adaln_to_vnni_g64_parallel(
    pool: &CpuPool,
    x: &[f32],
    shift: &[f32],
    scale: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
    scratch: &mut VnniActScratch,
) {
    debug_assert_eq!(d % 64, 0);
    let n_groups = scratch.ensure(rows, d);
    let qa_ptr = scratch.qa.as_mut_ptr() as usize;
    let sa_ptr = scratch.sa_xmin.as_mut_ptr() as usize;
    let inv_d = 1.0 / d as f32;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_range = |r0: usize, r1: usize| {
        let mut buf = [0.0f32; VNNI_G];
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    adaln_row_to_vnni_g64_avx2(
                        x.as_ptr().add(r * d),
                        shift.as_ptr(),
                        scale.as_ptr(),
                        d,
                        inv_d,
                        eps,
                        (qa_ptr as *mut u8).add(r * d),
                        (sa_ptr as *mut [f32; 2]).add(r * n_groups),
                    );
                }
                continue;
            }
            let _ = has_avx2_fma;
            let xr = &x[r * d..(r + 1) * d];
            let mut ss = 0.0f32;
            for &v in xr {
                ss = v.mul_add(v, ss);
            }
            let inv = (ss * inv_d + eps).sqrt().recip();
            let q_dst = unsafe { std::slice::from_raw_parts_mut((qa_ptr as *mut u8).add(r * d), d) };
            let s_dst = unsafe {
                std::slice::from_raw_parts_mut((sa_ptr as *mut [f32; 2]).add(r * n_groups), n_groups)
            };
            for g in 0..n_groups {
                let (k0, g_len) = vnni_group_span(d, g);
                for i in 0..g_len {
                    buf[i] = round_bf16((xr[k0 + i] * inv) * (1.0 + scale[k0 + i]) + shift[k0 + i]);
                }
                fwht_inplace_unnorm(&mut buf[..g_len]);
                let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in &buf[..g_len] {
                    xmin = xmin.min(v);
                    xmax = xmax.max(v);
                }
                let span = xmax - xmin;
                let (sc, inv_s) = if span > 0.0 { (span / 255.0, 255.0 / span) } else { (0.0, 0.0) };
                s_dst[g] = [sc, xmin];
                for i in 0..g_len {
                    q_dst[k0 + i] = ((buf[i] - xmin) * inv_s).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    };

    if rows < 16 || pool.num_threads <= 1 {
        run_range(0, rows);
    } else {
        let chunk = (rows / (pool.num_threads * 2)).clamp(4, 16);
        let tasks = rows.div_ceil(chunk);
        pool.parallel_tasks(tasks, |_wid, t| {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(rows);
            run_range(r0, r1);
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn swiglu_row_to_vnni_g64_avx2(
    a: *const f32,
    b: *const f32,
    h: usize,
    qa_out: *mut u8,
    sa_out: *mut [f32; 2],
) {
    use std::arch::x86_64::*;
    let v_zero = _mm256_setzero_ps();
    let v_255 = _mm256_set1_ps(255.0_f32);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let n_groups = vnni_num_groups(h);
    macro_rules! sw8 {
        ($off:expr) => {{
            round_bf16_vec8_avx2(_mm256_mul_ps(
                silu_vec8_avx2(_mm256_loadu_ps(a.add($off))),
                _mm256_loadu_ps(b.add($off)),
            ))
        }};
    }
    for g in 0..n_groups {
        let (k0, g_len) = vnni_group_span(h, g);
        if g_len == 128 {
            let lo = [
                sw8!(k0), sw8!(k0 + 8), sw8!(k0 + 16), sw8!(k0 + 24),
                sw8!(k0 + 32), sw8!(k0 + 40), sw8!(k0 + 48), sw8!(k0 + 56),
            ];
            let hi = [
                sw8!(k0 + 64), sw8!(k0 + 72), sw8!(k0 + 80), sw8!(k0 + 88),
                sw8!(k0 + 96), sw8!(k0 + 104), sw8!(k0 + 112), sw8!(k0 + 120),
            ];
            fwht128_quant_store_avx2(lo, hi, v_zero, v_255, perm_idx, qa_out.add(k0), sa_out.add(g));
        } else if g_len == 64 {
            fwht64_quant_store_avx2(
                sw8!(k0),
                sw8!(k0 + 8),
                sw8!(k0 + 16),
                sw8!(k0 + 24),
                sw8!(k0 + 32),
                sw8!(k0 + 40),
                sw8!(k0 + 48),
                sw8!(k0 + 56),
                v_zero,
                v_255,
                perm_idx,
                qa_out.add(k0),
                sa_out.add(g),
            );
        } else if g_len == 32 {
            fwht32_quant_store_avx2(
                sw8!(k0),
                sw8!(k0 + 8),
                sw8!(k0 + 16),
                sw8!(k0 + 24),
                v_zero,
                v_255,
                perm_idx,
                qa_out.add(k0),
                sa_out.add(g),
            );
        } else {
            let mut tmp = [0.0f32; VNNI_G];
            let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
            for i in 0..g_len {
                let v = round_bf16(silu_f32(*a.add(k0 + i)) * *b.add(k0 + i));
                tmp[i] = v;
                xmin = xmin.min(v);
                xmax = xmax.max(v);
            }
            let span = xmax - xmin;
            let (sc, inv_s) = if span > 0.0 { (span / 255.0, 255.0 / span) } else { (0.0, 0.0) };
            *sa_out.add(g) = [sc, xmin];
            for i in 0..g_len {
                *qa_out.add(k0 + i) = ((tmp[i] - xmin) * inv_s).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Fused SwiGLU (`R(silu(a) * b)`) -> Block-FWHT (`H_64`/`H_32`) -> Asymmetric `u8` directly into `scratch`!
/// Eliminates the entire `[rows, 3680]` f32 `swiglu_out` write + re-read (~1.58 GiB RAM traffic saved per 5s RF24!).
pub fn swiglu_to_vnni_g64_parallel(
    pool: &CpuPool,
    x: &[f32],
    rows: usize,
    h: usize,
    scratch: &mut VnniActScratch,
) {
    let n_groups = scratch.ensure(rows, h);
    let qa_ptr = scratch.qa.as_mut_ptr() as usize;
    let sa_ptr = scratch.sa_xmin.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_range = |r0: usize, r1: usize| {
        let mut buf = [0.0f32; VNNI_G];
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    swiglu_row_to_vnni_g64_avx2(
                        x.as_ptr().add(r * 2 * h),
                        x.as_ptr().add(r * 2 * h + h),
                        h,
                        (qa_ptr as *mut u8).add(r * h),
                        (sa_ptr as *mut [f32; 2]).add(r * n_groups),
                    );
                }
                continue;
            }
            let _ = has_avx2_fma;
            let a = &x[r * 2 * h..r * 2 * h + h];
            let b = &x[r * 2 * h + h..(r + 1) * 2 * h];
            let q_dst = unsafe { std::slice::from_raw_parts_mut((qa_ptr as *mut u8).add(r * h), h) };
            let s_dst = unsafe {
                std::slice::from_raw_parts_mut((sa_ptr as *mut [f32; 2]).add(r * n_groups), n_groups)
            };
            for g in 0..n_groups {
                let (k0, g_len) = vnni_group_span(h, g);
                for i in 0..g_len {
                    buf[i] = round_bf16(silu_f32(a[k0 + i]) * b[k0 + i]);
                }
                if g_len == 128 || g_len == 64 || g_len == 32 {
                    fwht_inplace_unnorm(&mut buf[..g_len]);
                }
                let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in &buf[..g_len] {
                    xmin = xmin.min(v);
                    xmax = xmax.max(v);
                }
                let span = xmax - xmin;
                let (sc, inv_s) = if span > 0.0 { (span / 255.0, 255.0 / span) } else { (0.0, 0.0) };
                s_dst[g] = [sc, xmin];
                for i in 0..g_len {
                    q_dst[k0 + i] = ((buf[i] - xmin) * inv_s).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    };

    if rows < 12 || pool.num_threads <= 1 {
        run_range(0, rows);
    } else {
        let chunk = (rows / (pool.num_threads * 2)).clamp(2, 12);
        let tasks = rows.div_ceil(chunk);
        pool.parallel_tasks(tasks, |_wid, t| {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(rows);
            run_range(r0, r1);
        });
    }
}

fn quantize_activations_g64_into(
    pool: &CpuPool,
    x: &[f32],
    m: usize,
    k: usize,
    scratch: &mut VnniActScratch,
) {
    let n_groups = scratch.ensure(m, k);
    let qa_ptr = scratch.qa.as_mut_ptr() as usize;
    let sa_ptr = scratch.sa_xmin.as_mut_ptr() as usize;
    let has_avx2 = pool.topology.has_avx2;

    let run_range = |r0: usize, r1: usize| {
        let mut buf = [0.0f32; VNNI_G];
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                unsafe {
                    quantize_row_g64_avx2(
                        x.as_ptr().add(r * k),
                        k,
                        (qa_ptr as *mut u8).add(r * k),
                        (sa_ptr as *mut [f32; 2]).add(r * n_groups),
                    );
                }
                continue;
            }
            let _ = has_avx2;
            let row = &x[r * k..(r + 1) * k];
            let q_dst = unsafe { std::slice::from_raw_parts_mut((qa_ptr as *mut u8).add(r * k), k) };
            let s_dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (sa_ptr as *mut [f32; 2]).add(r * n_groups),
                    n_groups,
                )
            };
            for g in 0..n_groups {
                let (k0, g_len) = vnni_group_span(k, g);
                buf[..g_len].copy_from_slice(&row[k0..k0 + g_len]);
                if g_len == 128 || g_len == 64 || g_len == 32 {
                    fwht_inplace_unnorm(&mut buf[..g_len]);
                }
                let mut xmin = f32::INFINITY;
                let mut xmax = f32::NEG_INFINITY;
                for &v in &buf[..g_len] {
                    if v < xmin {
                        xmin = v;
                    }
                    if v > xmax {
                        xmax = v;
                    }
                }
                let span = xmax - xmin;
                let (scale, inv_s) = if span > 0.0 {
                    (span / 255.0, 255.0 / span)
                } else {
                    (0.0, 0.0)
                };
                s_dst[g] = [scale, xmin];
                for i in 0..g_len {
                    q_dst[k0 + i] = ((buf[i] - xmin) * inv_s).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    };

    if m < 16 || pool.num_threads <= 1 {
        run_range(0, m);
    } else {
        let chunk = (m / (pool.num_threads * 2)).clamp(4, 16);
        let tasks = m.div_ceil(chunk);
        pool.parallel_tasks(tasks, |_wid, t| {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(m);
            run_range(r0, r1);
        });
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_vnni_microkernel_rx16 {
    ($fn_name:ident, $($idx:tt),+) => {
        #[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
        #[inline]
        unsafe fn $fn_name(
            qa_ptrs: &[*const u8],
            sa_xmin_ptrs: &[*const [f32; 2]],
            b_qdata: *const i8,
            w_scale: *const f32,
            w_scaled_sum: *const f32,
            k: usize,
            g_start: usize,
            g_end: usize,
            c: &mut [[f32; NR]],
        ) {
            use std::arch::x86_64::*;
            for g in g_start..g_end {
                let (k0, g_len) = vnni_group_span(k, g);
                let g_k4 = g_len / 4;
                let bp_g = b_qdata.add((k0 / 4) * 64);

                let mut acc0 = [_mm256_setzero_si256(); MR];
                let mut acc1 = [_mm256_setzero_si256(); MR];

                macro_rules! vnni_step {
                    ($s:expr) => {{
                        let bp = bp_g.add($s * 64);
                        let b0 = _mm256_loadu_si256(bp as *const __m256i);
                        let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
                        $(
                            let a_val = *(qa_ptrs[$idx].add(k0 + $s * 4) as *const i32);
                            let av = _mm256_set1_epi32(a_val);
                            acc0[$idx] = dpbusd_avxvnni(acc0[$idx], av, b0);
                            acc1[$idx] = dpbusd_avxvnni(acc1[$idx], av, b1);
                        )+
                    }};
                }

                let mut s = 0usize;
                while s + 4 <= g_k4 {
                    vnni_step!(s);
                    vnni_step!(s + 1);
                    vnni_step!(s + 2);
                    vnni_step!(s + 3);
                    s += 4;
                }
                while s < g_k4 {
                    vnni_step!(s);
                    s += 1;
                }

                let sw0 = _mm256_loadu_ps(w_scale.add(g * 16));
                let sw1 = _mm256_loadu_ps(w_scale.add(g * 16 + 8));
                let wss0 = _mm256_loadu_ps(w_scaled_sum.add(g * 16));
                let wss1 = _mm256_loadu_ps(w_scaled_sum.add(g * 16 + 8));

                if g == 0 {
                    $(
                        let pair = *sa_xmin_ptrs[$idx].add(g);
                        let sa_v = _mm256_set1_ps(pair[0]);
                        let xm_v = _mm256_set1_ps(pair[1]);
                        let d0 = _mm256_cvtepi32_ps(acc0[$idx]);
                        let d1 = _mm256_cvtepi32_ps(acc1[$idx]);
                        let out0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(sa_v, sw0), _mm256_mul_ps(xm_v, wss0));
                        let out1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(sa_v, sw1), _mm256_mul_ps(xm_v, wss1));
                        _mm256_storeu_ps(c[$idx].as_mut_ptr(), out0);
                        _mm256_storeu_ps(c[$idx].as_mut_ptr().add(8), out1);
                    )+
                } else {
                    $(
                        let pair = *sa_xmin_ptrs[$idx].add(g);
                        let sa_v = _mm256_set1_ps(pair[0]);
                        let xm_v = _mm256_set1_ps(pair[1]);
                        let d0 = _mm256_cvtepi32_ps(acc0[$idx]);
                        let d1 = _mm256_cvtepi32_ps(acc1[$idx]);
                        let prev0 = _mm256_fmadd_ps(xm_v, wss0, _mm256_loadu_ps(c[$idx].as_ptr()));
                        let prev1 = _mm256_fmadd_ps(xm_v, wss1, _mm256_loadu_ps(c[$idx].as_ptr().add(8)));
                        _mm256_storeu_ps(c[$idx].as_mut_ptr(), _mm256_fmadd_ps(d0, _mm256_mul_ps(sa_v, sw0), prev0));
                        _mm256_storeu_ps(c[$idx].as_mut_ptr().add(8), _mm256_fmadd_ps(d1, _mm256_mul_ps(sa_v, sw1), prev1));
                    )+
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_vnni_microkernel_rx16!(microkernel_1x16_vnni_avx2, 0);
#[cfg(target_arch = "x86_64")]
define_vnni_microkernel_rx16!(microkernel_2x16_vnni_avx2, 0, 1);
#[cfg(target_arch = "x86_64")]
define_vnni_microkernel_rx16!(microkernel_3x16_vnni_avx2, 0, 1, 2);
#[cfg(target_arch = "x86_64")]
define_vnni_microkernel_rx16!(microkernel_4x16_vnni_avx2, 0, 1, 2, 3);
#[cfg(target_arch = "x86_64")]
define_vnni_microkernel_rx16!(microkernel_5x16_vnni_avx2, 0, 1, 2, 3, 4);
#[cfg(target_arch = "x86_64")]
define_vnni_microkernel_rx16!(microkernel_6x16_vnni_avx2, 0, 1, 2, 3, 4, 5);

#[allow(clippy::too_many_arguments)]
fn microkernel_rows_16_vnni_dispatch(
    qa_ptrs: &[*const u8],
    sa_xmin_ptrs: &[*const [f32; 2]],
    b_qdata: *const i8,
    w_scale: *const f32,
    w_scaled_sum: *const f32,
    k: usize,
    g_start: usize,
    g_end: usize,
    c: &mut [[f32; NR]],
    has_vnni: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_vnni {
        unsafe {
            match qa_ptrs.len() {
                6 => microkernel_6x16_vnni_avx2(qa_ptrs, sa_xmin_ptrs, b_qdata, w_scale, w_scaled_sum, k, g_start, g_end, c),
                5 => microkernel_5x16_vnni_avx2(qa_ptrs, sa_xmin_ptrs, b_qdata, w_scale, w_scaled_sum, k, g_start, g_end, c),
                4 => microkernel_4x16_vnni_avx2(qa_ptrs, sa_xmin_ptrs, b_qdata, w_scale, w_scaled_sum, k, g_start, g_end, c),
                3 => microkernel_3x16_vnni_avx2(qa_ptrs, sa_xmin_ptrs, b_qdata, w_scale, w_scaled_sum, k, g_start, g_end, c),
                2 => microkernel_2x16_vnni_avx2(qa_ptrs, sa_xmin_ptrs, b_qdata, w_scale, w_scaled_sum, k, g_start, g_end, c),
                1 => microkernel_1x16_vnni_avx2(qa_ptrs, sa_xmin_ptrs, b_qdata, w_scale, w_scaled_sum, k, g_start, g_end, c),
                _ => {}
            }
        }
        return;
    }
    let _ = has_vnni;
    let rows = qa_ptrs.len();
    if g_start == 0 {
        for r in 0..rows {
            c[r] = [0.0f32; NR];
        }
    }
    unsafe {
        for g in g_start..g_end {
            let (k0, g_len) = vnni_group_span(k, g);
            let g_k4 = g_len / 4;
            let bp_g = b_qdata.add((k0 / 4) * 64);
            for r in 0..rows {
                let mut acc = [0i32; NR];
                for s in 0..g_k4 {
                    let bp = bp_g.add(s * 64);
                    let a0 = *qa_ptrs[r].add(k0 + s * 4) as i32;
                    let a1 = *qa_ptrs[r].add(k0 + s * 4 + 1) as i32;
                    let a2 = *qa_ptrs[r].add(k0 + s * 4 + 2) as i32;
                    let a3 = *qa_ptrs[r].add(k0 + s * 4 + 3) as i32;
                    for half in 0..2 {
                        for l in 0..8 {
                            let off = half * 32 + l * 4;
                            acc[half * 8 + l] += a0 * (*bp.add(off) as i32)
                                + a1 * (*bp.add(off + 1) as i32)
                                + a2 * (*bp.add(off + 2) as i32)
                                + a3 * (*bp.add(off + 3) as i32);
                        }
                    }
                }
                let [sa_v, xm_v] = *sa_xmin_ptrs[r].add(g);
                for l in 0..NR {
                    let sw = *w_scale.add(g * NR + l);
                    let wss = *w_scaled_sum.add(g * NR + l);
                    c[r][l] += (acc[l] as f32) * sa_v * sw + xm_v * wss;
                }
            }
        }
    }
}

/// Execute a `VnniG64` GEMM using already-rotated/quantized activations in `scratch` (ZERO alloc, ZERO re-quant!).
pub fn gemm_vnni_g64_prequant_parallel(
    pool: &CpuPool,
    scratch: &VnniActScratch,
    w: &PackedMatrix,
    y: &mut [f32],
    m: usize,
    epilogue: Epilogue<'_>,
) {
    let PackedMatrix::VnniG64 {
        n,
        k,
        n_groups,
        qdata,
        w_scale,
        w_scaled_sum,
    } = w
    else {
        panic!("gemm_vnni_g64_prequant_parallel called on non-VnniG64 matrix");
    };
    gemm_vnni_g64_core_parallel(
        pool,
        &scratch.qa[..m * *k],
        &scratch.sa_xmin[..m * *n_groups],
        *n,
        *k,
        *n_groups,
        qdata,
        w_scale,
        w_scaled_sum,
        y,
        m,
        epilogue,
    );
}

/// Same as `gemm_packed_parallel`, but reuses `scratch` for `VnniG64` activation quantization (zero heap alloc!).
pub fn gemm_packed_with_scratch_parallel(
    pool: &CpuPool,
    x: &[f32],
    w: &PackedMatrix,
    y: &mut [f32],
    m: usize,
    epilogue: Epilogue<'_>,
    scratch: &mut VnniActScratch,
) {
    if let PackedMatrix::VnniG64 {
        n,
        k,
        n_groups,
        qdata,
        w_scale,
        w_scaled_sum,
    } = w
    {
        if m == 0 || *n == 0 || *k == 0 {
            return;
        }
        quantize_activations_g64_into(pool, x, m, *k, scratch);
        gemm_vnni_g64_core_parallel(
            pool,
            &scratch.qa[..m * *k],
            &scratch.sa_xmin[..m * *n_groups],
            *n,
            *k,
            *n_groups,
            qdata,
            w_scale,
            w_scaled_sum,
            y,
            m,
            epilogue,
        );
        return;
    }
    gemm_packed_parallel(pool, x, w, y, m, epilogue);
}

#[allow(clippy::too_many_arguments)]
fn gemm_vnni_g64_parallel(
    pool: &CpuPool,
    x: &[f32],
    n: usize,
    k: usize,
    n_groups: usize,
    qdata: &[i8],
    w_scale: &[f32],
    w_scaled_sum: &[f32],
    y: &mut [f32],
    m: usize,
    epilogue: Epilogue<'_>,
) {
    let mut tmp = VnniActScratch::default();
    quantize_activations_g64_into(pool, x, m, k, &mut tmp);
    gemm_vnni_g64_core_parallel(
        pool,
        &tmp.qa[..m * k],
        &tmp.sa_xmin[..m * n_groups],
        n,
        k,
        n_groups,
        qdata,
        w_scale,
        w_scaled_sum,
        y,
        m,
        epilogue,
    );
}

#[allow(clippy::too_many_arguments)]
fn gemm_vnni_g64_core_parallel(
    pool: &CpuPool,
    qa: &[u8],
    sa_xmin: &[[f32; 2]],
    n: usize,
    k: usize,
    n_groups: usize,
    qdata: &[i8],
    w_scale: &[f32],
    w_scaled_sum: &[f32],
    y: &mut [f32],
    m: usize,
    epilogue: Epilogue<'_>,
) {
    let n_blocks = n.div_ceil(NR);
    let k4_total = k / 4;
    let mc: usize = m.min(126);
    let m_tiles = m.div_ceil(mc);
    let total_tasks = m_tiles * n_blocks;

    let qa_ptr = qa.as_ptr() as usize;
    let sa_ptr = sa_xmin.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let has_vnni = pool.topology.has_avx2 && pool.topology.has_fma && pool.topology.has_avxvnni;
    let has_avx2 = pool.topology.has_avx2;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_task = |task_idx: usize| {
        // Weight-stationary nb-outer schedule: consecutive tasks share the same weight block in L2/L3.
        let nb = task_idx / m_tiles;
        let mt = task_idx % m_tiles;
        let m0 = mt * mc;
        let m1 = (m0 + mc).min(m);
        let m_len = m1 - m0;
        let n0 = nb * NR;
        let lanes = (n - n0).min(NR);

        let b_q = unsafe { qdata.as_ptr().add(nb * k4_total * 64) };
        let b_s = unsafe { w_scale.as_ptr().add(nb * n_groups * NR) };
        let b_cs = unsafe { w_scaled_sum.as_ptr().add(nb * n_groups * NR) };

        WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_c_tile(m_len);
            let c_tile = &mut sc.c_tile;

            // KC L1d/L2 blocking: 10 groups of G=128 = 21.8 KiB (1 pass for K=1280; 3 L1d-hot passes for w2 K=3680).
            const KG_TILE: usize = 10;
            let mut g0 = 0usize;
            while g0 < n_groups {
                let g1 = (g0 + KG_TILE).min(n_groups);
                let mut rm = 0usize;
                while rm < m_len {
                    let r_cnt = (m_len - rm).min(MR);
                    let mut qa_ptrs = [std::ptr::null::<u8>(); MR];
                    let mut sa_ptrs = [std::ptr::null::<[f32; 2]>(); MR];
                    for r in 0..r_cnt {
                        qa_ptrs[r] = unsafe { (qa_ptr as *const u8).add((m0 + rm + r) * k) };
                        sa_ptrs[r] =
                            unsafe { (sa_ptr as *const [f32; 2]).add((m0 + rm + r) * n_groups) };
                    }
                    microkernel_rows_16_vnni_dispatch(
                        &qa_ptrs[..r_cnt],
                        &sa_ptrs[..r_cnt],
                        b_q,
                        b_s,
                        b_cs,
                        k,
                        g0,
                        g1,
                        &mut c_tile[rm..rm + r_cnt],
                        has_vnni,
                    );
                    rm += r_cnt;
                }
                g0 = g1;
            }

            let y_base = y_ptr as *mut f32;
            match epilogue {
                Epilogue::None => {
                    for r in 0..m_len {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                c_tile[r].as_ptr(),
                                y_base.add((m0 + r) * n + n0),
                                lanes,
                            );
                        }
                    }
                }
                Epilogue::RoundBf16 => {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 && lanes == NR {
                        for r in 0..m_len {
                            unsafe {
                                store_round_bf16_16_avx2(
                                    c_tile[r].as_ptr(),
                                    y_base.add((m0 + r) * n + n0),
                                );
                            }
                        }
                        return;
                    }
                    let _ = has_avx2;
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = bf16::from_f32(c_tile[r][l]).to_f32();
                        }
                    }
                }
                Epilogue::Bias(bias) => {
                    let b_blk = &bias[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = c_tile[r][l] + b_blk[l];
                        }
                    }
                }
                Epilogue::BiasRoundBf16(bias) => {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 && lanes == NR {
                        let bp = unsafe { bias.as_ptr().add(n0) };
                        for r in 0..m_len {
                            unsafe {
                                store_bias_round_bf16_16_avx2(
                                    c_tile[r].as_ptr(),
                                    bp,
                                    y_base.add((m0 + r) * n + n0),
                                );
                            }
                        }
                        return;
                    }
                    let b_blk = &bias[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = bf16::from_f32(c_tile[r][l] + b_blk[l]).to_f32();
                        }
                    }
                }
                Epilogue::BiasResidual {
                    bias,
                    residual,
                    res_stride,
                } => {
                    let b_blk = &bias[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        let res = &residual
                            [(m0 + r) * res_stride + n0..(m0 + r) * res_stride + n0 + lanes];
                        for l in 0..lanes {
                            dst[l] = c_tile[r][l] + b_blk[l] + res[l];
                        }
                    }
                }
                Epilogue::BiasSnake {
                    bias,
                    alpha,
                    fast_avx2,
                } => {
                    let b_blk = &bias[n0..n0 + lanes];
                    let a_blk = &alpha[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        snake1d_bias_row(&c_tile[r][..lanes], b_blk, a_blk, dst, fast_avx2);
                    }
                }
                Epilogue::GatedResidualBf16 { gate_tanh } => {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma && lanes == NR {
                        let gp = unsafe { gate_tanh.as_ptr().add(n0) };
                        for r in 0..m_len {
                            unsafe {
                                store_gated_residual_bf16_16_avx2(
                                    c_tile[r].as_ptr(),
                                    gp,
                                    y_base.add((m0 + r) * n + n0),
                                );
                            }
                        }
                        return;
                    }
                    let _ = has_avx2_fma;
                    let g_blk = &gate_tanh[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = round_bf16(dst[l] + g_blk[l] * round_bf16(c_tile[r][l]));
                        }
                    }
                }
            }
        });
    };

    if m * n * k < 256_000 || total_tasks == 1 {
        for t in 0..total_tasks {
            run_task(t);
        }
    } else {
        let batch = if total_tasks >= pool.num_threads * 16 { 2 } else { 1 };
        pool.parallel_tasks_adaptive(total_tasks, batch, |_wid, t| run_task(t));
    }
}

#[inline]
fn microkernel_rows_16_f32_dispatch(
    a_ptrs: &[*const f32],
    b_ptr: *const f32,
    k_len: usize,
    c: &mut [[f32; NR]],
    accumulate: bool,
    has_avx2_fma: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma {
        unsafe {
            microkernel_rows_16_f32_avx2(a_ptrs, b_ptr, k_len, c, accumulate);
        }
        return;
    }
    let _ = has_avx2_fma;
    let rows = a_ptrs.len();
    if !accumulate {
        for r in 0..rows {
            c[r] = [0.0f32; NR];
        }
    }
    unsafe {
        for kk in 0..k_len {
            let bp = b_ptr.add(kk * NR);
            for r in 0..rows {
                let xv = *a_ptrs[r].add(kk);
                for l in 0..NR {
                    c[r][l] += xv * *bp.add(l);
                }
            }
        }
    }
}

/// Optional fused epilogue after GEMM accumulation (before writing `Y[r, col]`).
#[derive(Clone, Copy)]
pub enum Epilogue<'a> {
    None,
    RoundBf16,
    Bias(&'a [f32]),
    BiasRoundBf16(&'a [f32]),
    BiasResidual {
        bias: &'a [f32],
        residual: &'a [f32],
        /// Stride between rows in `residual` (usually `N`).
        res_stride: usize,
    },
    BiasSnake {
        bias: &'a [f32],
        alpha: &'a [f32],
        fast_avx2: bool,
    },
    /// In-place fused gated residual update: `y[r, j] = R(y[r, j] + gate_tanh[j] * R(c[r, j]))`.
    GatedResidualBf16 {
        gate_tanh: &'a [f32],
    },
}

/// Fused in-place `dst[0..16] = R(dst + gate_tanh * R(src))` (bit-exact with unfused RoundBf16 + gated_residual!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn store_gated_residual_bf16_16_avx2(src: *const f32, gate_p: *const f32, dst: *mut f32) {
    use std::arch::x86_64::*;
    let c0 = round_bf16_vec8_avx2(_mm256_loadu_ps(src));
    let c1 = round_bf16_vec8_avx2(_mm256_loadu_ps(src.add(8)));
    let a0 = _mm256_fmadd_ps(_mm256_loadu_ps(gate_p), c0, _mm256_loadu_ps(dst));
    let a1 = _mm256_fmadd_ps(_mm256_loadu_ps(gate_p.add(8)), c1, _mm256_loadu_ps(dst.add(8)));
    _mm256_storeu_ps(dst, round_bf16_vec8_avx2(a0));
    _mm256_storeu_ps(dst.add(8), round_bf16_vec8_avx2(a1));
}

/// Exact IEEE round-to-nearest-even f32 -> bf16 -> f32 (matches `half::bf16::from_f32` bit-for-bit on finite values).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_round_bf16_16_avx2(src: *const f32, dst: *mut f32) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_epi32(1);
    let bias = _mm256_set1_epi32(0x7FFF);
    let mask = _mm256_set1_epi32(0xFFFF_0000u32 as i32);
    for off in [0usize, 8usize] {
        let bits = _mm256_loadu_si256(src.add(off) as *const __m256i);
        let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), one);
        let rounded = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(bits, bias), lsb), mask);
        _mm256_storeu_si256(dst.add(off) as *mut __m256i, rounded);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_bias_round_bf16_16_avx2(src: *const f32, bias_p: *const f32, dst: *mut f32) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_epi32(1);
    let rbias = _mm256_set1_epi32(0x7FFF);
    let mask = _mm256_set1_epi32(0xFFFF_0000u32 as i32);
    for off in [0usize, 8usize] {
        let sum = _mm256_add_ps(_mm256_loadu_ps(src.add(off)), _mm256_loadu_ps(bias_p.add(off)));
        let bits = _mm256_castps_si256(sum);
        let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), one);
        let rounded = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(bits, rbias), lsb), mask);
        _mm256_storeu_si256(dst.add(off) as *mut __m256i, rounded);
    }
}

/// Parallel GEMM using packed weights `W[N, K]` (F32 / BF16 / F16 / I8Wo):
/// `Y[M, N] = epilogue(X[M, K] @ W^T)`.
///
/// Uses dynamic tile claiming over `(m_tile, n_block)` on `pool` so hybrid P+E CPUs
/// achieve near-zero straggler tail while keeping L1/L2 panels hot across all rows in `m_tile`.
pub fn gemm_packed_parallel(
    pool: &CpuPool,
    x: &[f32],
    w: &PackedMatrix,
    y: &mut [f32],
    m: usize,
    epilogue: Epilogue<'_>,
) {
    let n = w.n();
    let k = w.k();
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(y.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    #[cfg(haidass_mlx)]
    if let PackedMatrix::Mlx { weight, .. } = w {
        return weight.apply(x, y, m, epilogue);
    }

    if let PackedMatrix::VnniG64 {
        n_groups,
        qdata,
        w_scale,
        w_scaled_sum,
        ..
    } = w
    {
        gemm_vnni_g64_parallel(
            pool,
            x,
            n,
            k,
            *n_groups,
            qdata,
            w_scale,
            w_scaled_sum,
            y,
            m,
            epilogue,
        );
        return;
    }

    let n_blocks = w.n_blocks();
    // MC=126 (= 21 * MR) fits M=125 (5s PDD4) in 1 tile -> unpacks B ONCE instead of twice,
    // and splits M=375 (5s RF 3-branch) into 3 clean tiles (126 + 126 + 123) instead of 4.
    let mc: usize = if m <= 126 {
        m
    } else if n_blocks >= 48 {
        126
    } else {
        60
    };
    let kc: usize = 256;
    let m_tiles = m.div_ceil(mc);
    let total_tasks = m_tiles * n_blocks;

    // Shared immutable refs + Send wrapper for disjoint tile writes into `y`
    let y_ptr = y.as_mut_ptr() as usize;
    let x_ptr = x.as_ptr() as usize;
    let is_f32 = matches!(w, PackedMatrix::F32 { .. });
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    let has_avx2 = pool.topology.has_avx2;
    let i8_scales: Option<&[f32]> = match w {
        PackedMatrix::I8Wo { scale, .. } => Some(scale.as_slice()),
        _ => None,
    };

    let run_task = |task_idx: usize| {
        let mt = task_idx / n_blocks;
        let nb = task_idx % n_blocks;
        let m0 = mt * mc;
        let m1 = (m0 + mc).min(m);
        let m_len = m1 - m0;
        let n0 = nb * NR;
        let lanes = (n - n0).min(NR);

        WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_c_tile(m_len);
            let WorkerScratch {
                b_scratch, c_tile, ..
            } = &mut *sc;

            let mut k0 = 0usize;
            let mut first_k = true;
            while k0 < k {
                let k_len = (k - k0).min(kc);
                let b_ptr: *const f32 = if is_f32 {
                    match w {
                        PackedMatrix::F32 { data, .. } => unsafe {
                            data.as_ptr().add((nb * k + k0) * NR)
                        },
                        _ => unreachable!(),
                    }
                } else {
                    unpack_panel_f32(w, nb, k0, k_len, b_scratch);
                    b_scratch.as_ptr()
                };

                let mut rm = 0usize;
                while rm < m_len {
                    let r_cnt = (m_len - rm).min(MR);
                    let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                    for r in 0..r_cnt {
                        a_ptrs[r] = unsafe { (x_ptr as *const f32).add((m0 + rm + r) * k + k0) };
                    }
                    microkernel_rows_16_f32_dispatch(
                        &a_ptrs[..r_cnt],
                        b_ptr,
                        k_len,
                        &mut c_tile[rm..rm + r_cnt],
                        !first_k,
                        has_avx2_fma,
                    );
                    rm += r_cnt;
                }
                k0 += k_len;
                first_k = false;
            }

            // Apply per-channel scale (for native INT8-WO: dot first, multiply scale after K!)
            if let Some(sc_arr) = i8_scales {
                let s_blk = &sc_arr[n0..n0 + NR];
                for row in &mut c_tile[..m_len] {
                    for l in 0..lanes {
                        row[l] *= s_blk[l];
                    }
                }
            }

            // Apply epilogue and write disjoint `[m0..m1, n0..n0+lanes]` slice into `y`
            let y_base = y_ptr as *mut f32;
            match epilogue {
                Epilogue::None => {
                    for r in 0..m_len {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                c_tile[r].as_ptr(),
                                y_base.add((m0 + r) * n + n0),
                                lanes,
                            );
                        }
                    }
                }
                Epilogue::RoundBf16 => {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 && lanes == NR {
                        for r in 0..m_len {
                            unsafe {
                                store_round_bf16_16_avx2(
                                    c_tile[r].as_ptr(),
                                    y_base.add((m0 + r) * n + n0),
                                );
                            }
                        }
                        return;
                    }
                    let _ = has_avx2;
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = bf16::from_f32(c_tile[r][l]).to_f32();
                        }
                    }
                }
                Epilogue::Bias(bias) => {
                    let b_blk = &bias[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = c_tile[r][l] + b_blk[l];
                        }
                    }
                }
                Epilogue::BiasRoundBf16(bias) => {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 && lanes == NR {
                        let bp = unsafe { bias.as_ptr().add(n0) };
                        for r in 0..m_len {
                            unsafe {
                                store_bias_round_bf16_16_avx2(
                                    c_tile[r].as_ptr(),
                                    bp,
                                    y_base.add((m0 + r) * n + n0),
                                );
                            }
                        }
                        return;
                    }
                    let b_blk = &bias[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = bf16::from_f32(c_tile[r][l] + b_blk[l]).to_f32();
                        }
                    }
                }
                Epilogue::BiasResidual {
                    bias,
                    residual,
                    res_stride,
                } => {
                    let b_blk = &bias[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        let res = &residual
                            [(m0 + r) * res_stride + n0..(m0 + r) * res_stride + n0 + lanes];
                        for l in 0..lanes {
                            dst[l] = c_tile[r][l] + b_blk[l] + res[l];
                        }
                    }
                }
                Epilogue::BiasSnake {
                    bias,
                    alpha,
                    fast_avx2,
                } => {
                    let b_blk = &bias[n0..n0 + lanes];
                    let a_blk = &alpha[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        snake1d_bias_row(&c_tile[r][..lanes], b_blk, a_blk, dst, fast_avx2);
                    }
                }
                Epilogue::GatedResidualBf16 { gate_tanh } => {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma && lanes == NR {
                        let gp = unsafe { gate_tanh.as_ptr().add(n0) };
                        for r in 0..m_len {
                            unsafe {
                                store_gated_residual_bf16_16_avx2(
                                    c_tile[r].as_ptr(),
                                    gp,
                                    y_base.add((m0 + r) * n + n0),
                                );
                            }
                        }
                        return;
                    }
                    let g_blk = &gate_tanh[n0..n0 + lanes];
                    for r in 0..m_len {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(y_base.add((m0 + r) * n + n0), lanes)
                        };
                        for l in 0..lanes {
                            dst[l] = round_bf16(dst[l] + g_blk[l] * round_bf16(c_tile[r][l]));
                        }
                    }
                }
            }
        });
    };

    // Tiny workload stays single-threaded to avoid barrier overhead
    if m * n * k < 256_000 || total_tasks == 1 {
        for t in 0..total_tasks {
            run_task(t);
        }
    } else {
        let batch = if total_tasks >= pool.num_threads * 16 { 2 } else { 1 };
        pool.parallel_tasks_adaptive(total_tasks, batch, |_wid, t| run_task(t));
    }
}

/// Register-resident interior 7-tap Conv1d 6x16 FP32 AVX2+FMA3 microkernel:
/// keeps all 12 YMM accumulators (`c00..c51`) LIVE in registers across ALL 7 taps with ZERO
/// intermediate `c_tile` loads/stores, ZERO `a_ptrs` setup, and ZERO bounds checks!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_6x16_conv7_interior_f32_avx2(
    x_ptr: *const f32,
    t_base: usize,
    c_in: usize,
    dilation: usize,
    w_nb: *const f32, // [7 * c_in * 16]
    c_out6: &mut [[f32; NR]; 6],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c40 = _mm256_setzero_ps();
    let mut c41 = _mm256_setzero_ps();
    let mut c50 = _mm256_setzero_ps();
    let mut c51 = _mm256_setzero_ps();

    let d_isize = dilation as isize;
    for tap in 0..7usize {
        let src_t = (t_base as isize + (tap as isize - 3) * d_isize) as usize;
        let a0 = x_ptr.add(src_t * c_in);
        let a1 = a0.add(c_in);
        let a2 = a1.add(c_in);
        let a3 = a2.add(c_in);
        let a4 = a3.add(c_in);
        let a5 = a4.add(c_in);
        let b_tap = w_nb.add(tap * c_in * 16);

        macro_rules! step {
            ($kk:expr) => {{
                let bp = b_tap.add($kk * 16);
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                c00 = _mm256_fmadd_ps(x0, b0, c00);
                c01 = _mm256_fmadd_ps(x0, b1, c01);
                let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                c10 = _mm256_fmadd_ps(x1, b0, c10);
                c11 = _mm256_fmadd_ps(x1, b1, c11);
                let x2 = _mm256_broadcast_ss(&*a2.add($kk));
                c20 = _mm256_fmadd_ps(x2, b0, c20);
                c21 = _mm256_fmadd_ps(x2, b1, c21);
                let x3 = _mm256_broadcast_ss(&*a3.add($kk));
                c30 = _mm256_fmadd_ps(x3, b0, c30);
                c31 = _mm256_fmadd_ps(x3, b1, c31);
                let x4 = _mm256_broadcast_ss(&*a4.add($kk));
                c40 = _mm256_fmadd_ps(x4, b0, c40);
                c41 = _mm256_fmadd_ps(x4, b1, c41);
                let x5 = _mm256_broadcast_ss(&*a5.add($kk));
                c50 = _mm256_fmadd_ps(x5, b0, c50);
                c51 = _mm256_fmadd_ps(x5, b1, c51);
            }};
        }

        let mut kk = 0usize;
        while kk + 4 <= c_in {
            step!(kk);
            step!(kk + 1);
            step!(kk + 2);
            step!(kk + 3);
            kk += 4;
        }
        while kk < c_in {
            step!(kk);
            kk += 1;
        }
    }

    _mm256_storeu_ps(c_out6[0].as_mut_ptr(), c00);
    _mm256_storeu_ps(c_out6[0].as_mut_ptr().add(8), c01);
    _mm256_storeu_ps(c_out6[1].as_mut_ptr(), c10);
    _mm256_storeu_ps(c_out6[1].as_mut_ptr().add(8), c11);
    _mm256_storeu_ps(c_out6[2].as_mut_ptr(), c20);
    _mm256_storeu_ps(c_out6[2].as_mut_ptr().add(8), c21);
    _mm256_storeu_ps(c_out6[3].as_mut_ptr(), c30);
    _mm256_storeu_ps(c_out6[3].as_mut_ptr().add(8), c31);
    _mm256_storeu_ps(c_out6[4].as_mut_ptr(), c40);
    _mm256_storeu_ps(c_out6[4].as_mut_ptr().add(8), c41);
    _mm256_storeu_ps(c_out6[5].as_mut_ptr(), c50);
    _mm256_storeu_ps(c_out6[5].as_mut_ptr().add(8), c51);
}

#[inline]
unsafe fn store_conv_epilogue_rows(
    c_rows: &[[f32; NR]],
    y_base: *mut f32,
    row_start: usize,
    c_out: usize,
    n0: usize,
    lanes: usize,
    epilogue: Epilogue<'_>,
    has_avx2: bool,
) {
    let m_len = c_rows.len();
    match epilogue {
        Epilogue::None => {
            for r in 0..m_len {
                std::ptr::copy_nonoverlapping(
                    c_rows[r].as_ptr(),
                    y_base.add((row_start + r) * c_out + n0),
                    lanes,
                );
            }
        }
        Epilogue::RoundBf16 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 && lanes == NR {
                for r in 0..m_len {
                    store_round_bf16_16_avx2(
                        c_rows[r].as_ptr(),
                        y_base.add((row_start + r) * c_out + n0),
                    );
                }
                return;
            }
            let _ = has_avx2;
            for r in 0..m_len {
                let dst = std::slice::from_raw_parts_mut(y_base.add((row_start + r) * c_out + n0), lanes);
                for l in 0..lanes {
                    dst[l] = bf16::from_f32(c_rows[r][l]).to_f32();
                }
            }
        }
        Epilogue::Bias(bias) => {
            let b_blk = &bias[n0..n0 + lanes];
            for r in 0..m_len {
                let dst = std::slice::from_raw_parts_mut(y_base.add((row_start + r) * c_out + n0), lanes);
                for l in 0..lanes {
                    dst[l] = c_rows[r][l] + b_blk[l];
                }
            }
        }
        Epilogue::BiasRoundBf16(bias) => {
            let b_blk = &bias[n0..n0 + lanes];
            for r in 0..m_len {
                let dst = std::slice::from_raw_parts_mut(y_base.add((row_start + r) * c_out + n0), lanes);
                for l in 0..lanes {
                    dst[l] = bf16::from_f32(c_rows[r][l] + b_blk[l]).to_f32();
                }
            }
        }
        Epilogue::BiasResidual {
            bias,
            residual,
            res_stride,
        } => {
            let b_blk = &bias[n0..n0 + lanes];
            for r in 0..m_len {
                let dst = std::slice::from_raw_parts_mut(y_base.add((row_start + r) * c_out + n0), lanes);
                let res = &residual[(row_start + r) * res_stride + n0..(row_start + r) * res_stride + n0 + lanes];
                for l in 0..lanes {
                    dst[l] = c_rows[r][l] + b_blk[l] + res[l];
                }
            }
        }
        Epilogue::BiasSnake {
            bias,
            alpha,
            fast_avx2,
        } => {
            let b_blk = &bias[n0..n0 + lanes];
            let a_blk = &alpha[n0..n0 + lanes];
            let mut inv_blk = [0.0f32; NR];
            for l in 0..lanes {
                inv_blk[l] = 1.0 / (a_blk[l] + 1e-9_f32);
            }
            for r in 0..m_len {
                let dst = std::slice::from_raw_parts_mut(y_base.add((row_start + r) * c_out + n0), lanes);
                snake1d_bias_inv_row(&c_rows[r][..lanes], b_blk, a_blk, &inv_blk[..lanes], dst, fast_avx2);
            }
        }
        Epilogue::GatedResidualBf16 { gate_tanh } => {
            let g_blk = &gate_tanh[n0..n0 + lanes];
            for r in 0..m_len {
                let dst = std::slice::from_raw_parts_mut(y_base.add((row_start + r) * c_out + n0), lanes);
                for l in 0..lanes {
                    dst[l] = round_bf16(dst[l] + g_blk[l] * round_bf16(c_rows[r][l]));
                }
            }
        }
    }
}

/// Zero-im2col implicit 7-tap dilated Conv1d (`k=7, pad=3*dilation`, cross-correlation):
///   `Y[t, o] = epilogue(sum_{tap=0..7} sum_{c=0..C_in} X[t + (tap-3)*d, c] * W[o, tap, c])`
///
/// Weight layout in `w`: `K = 7 * C_in` (tap-major: tap `j` occupies `k = j*C_in .. (j+1)*C_in`),
/// packed into `[n_blocks][7 * C_in][16]`.
///
/// Notice the massive win: for FP32 `c_in <= 192` (`s1/s2/s3` in `w768-48k`), all 7 taps stay
/// live inside the same 12 YMM registers per 6-row microtile and write directly through the
/// epilogue without ever bouncing `c_tile` through L1 between taps!
#[allow(clippy::too_many_arguments)]
pub fn conv1d_k7_implicit_parallel(
    pool: &CpuPool,
    x: &[f32],
    len: usize,
    c_in: usize,
    dilation: usize,
    w: &PackedMatrix,
    y: &mut [f32],
    epilogue: Epilogue<'_>,
) {
    let c_out = w.n();
    debug_assert_eq!(w.k(), 7 * c_in);
    debug_assert_eq!(x.len(), len * c_in);
    debug_assert_eq!(y.len(), len * c_out);
    if len == 0 || c_out == 0 {
        return;
    }

    let n_blocks = w.n_blocks();
    let mc: usize = if len <= 192 {
        len.min(96)
    } else if c_in <= 192 {
        192
    } else {
        96
    };
    let kc: usize = c_in.min(192);
    let t_tiles = len.div_ceil(mc);
    let nb_per_task: usize = if c_out >= 384 && t_tiles >= 16 {
        4
    } else if c_out >= 192 && t_tiles >= 32 {
        3
    } else if t_tiles >= 64 {
        2
    } else {
        1
    };
    let n_groups = n_blocks.div_ceil(nb_per_task);
    let total_tasks = t_tiles * n_groups;

    let x_ptr = x.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let is_f32 = matches!(w, PackedMatrix::F32 { .. });
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    let has_avx2 = pool.topology.has_avx2;
    let d_isize = dilation as isize;
    let len_isize = len as isize;
    let pad3 = 3 * dilation;

    let run_task = |task_idx: usize| {
        let tt = task_idx / n_groups;
        let ng = task_idx % n_groups;
        let t0 = tt * mc;
        let t1 = (t0 + mc).min(len);
        let t_len = t1 - t0;

        let nb_start = ng * nb_per_task;
        let nb_end = (nb_start + nb_per_task).min(n_blocks);

        // Register-resident 7-tap FP32 fast path only when all 7 taps fit E-core L1d (c_in <= 64 -> <=28 KB!)
        #[cfg(target_arch = "x86_64")]
        if is_f32 && has_avx2_fma && c_in <= 64 {
            let PackedMatrix::F32 { data: w_data, .. } = w else {
                unreachable!()
            };
            let y_base = y_ptr as *mut f32;
            WORKER_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let zero_ptr = sc.ensure_zero_row(c_in);
                let mut c6 = [[0.0f32; NR]; 6];
                for nb in nb_start..nb_end {
                    let n0 = nb * NR;
                    let lanes = (c_out - n0).min(NR);
                    let w_nb = unsafe { w_data.as_ptr().add(nb * (7 * c_in) * NR) };
                    let mut rt = 0usize;
                    while rt < t_len {
                        let r_cnt = (t_len - rt).min(MR);
                        let t_base = t0 + rt;
                        if r_cnt == 6 && t_base >= pad3 && t_base + 5 + pad3 < len {
                            unsafe {
                                microkernel_6x16_conv7_interior_f32_avx2(
                                    x_ptr as *const f32,
                                    t_base,
                                    c_in,
                                    dilation,
                                    w_nb,
                                    &mut c6,
                                );
                                store_conv_epilogue_rows(
                                    &c6[..6],
                                    y_base,
                                    t_base,
                                    c_out,
                                    n0,
                                    lanes,
                                    epilogue,
                                    has_avx2,
                                );
                            }
                        } else {
                            // Boundary or <6 tail microtile: accumulate all 7 taps directly into stack `c6[..r_cnt]`
                            for tap in 0..7usize {
                                let shift = (tap as isize - 3) * d_isize;
                                let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                                for r in 0..r_cnt {
                                    let src_t = (t_base + r) as isize + shift;
                                    a_ptrs[r] = if src_t >= 0 && src_t < len_isize {
                                        unsafe { (x_ptr as *const f32).add((src_t as usize) * c_in) }
                                    } else {
                                        zero_ptr
                                    };
                                }
                                unsafe {
                                    microkernel_rows_16_f32_avx2(
                                        &a_ptrs[..r_cnt],
                                        w_nb.add(tap * c_in * NR),
                                        c_in,
                                        &mut c6[..r_cnt],
                                        tap != 0,
                                    );
                                }
                            }
                            unsafe {
                                store_conv_epilogue_rows(
                                    &c6[..r_cnt],
                                    y_base,
                                    t_base,
                                    c_out,
                                    n0,
                                    lanes,
                                    epilogue,
                                    has_avx2,
                                );
                            }
                        }
                        rt += r_cnt;
                    }
                }
            });
            return;
        }

        WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_c_tile(t_len);
            let zero_ptr = sc.ensure_zero_row(c_in);
            let WorkerScratch {
                b_scratch, c_tile, ..
            } = &mut *sc;

            for nb in nb_start..nb_end {
                let n0 = nb * NR;
                let lanes = (c_out - n0).min(NR);
                let mut first_acc = true;

                for tap in 0..7usize {
                    let shift = (tap as isize - 3) * d_isize;
                    let mut ck = 0usize;
                    while ck < c_in {
                        let k_len = (c_in - ck).min(kc);
                        let k_off = tap * c_in + ck;
                        let b_ptr: *const f32 = if is_f32 {
                            match w {
                                PackedMatrix::F32 { data, .. } => unsafe {
                                    data.as_ptr().add((nb * (7 * c_in) + k_off) * NR)
                                },
                                _ => unreachable!(),
                            }
                        } else {
                            unpack_panel_f32(w, nb, k_off, k_len, b_scratch);
                            b_scratch.as_ptr()
                        };

                        let mut rt = 0usize;
                        while rt < t_len {
                            let r_cnt = (t_len - rt).min(MR);
                            let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                            for r in 0..r_cnt {
                                let src_t = (t0 + rt + r) as isize + shift;
                                a_ptrs[r] = if src_t >= 0 && src_t < len_isize {
                                    unsafe { (x_ptr as *const f32).add((src_t as usize) * c_in + ck) }
                                } else {
                                    unsafe { zero_ptr.add(ck) }
                                };
                            }
                            microkernel_rows_16_f32_dispatch(
                                &a_ptrs[..r_cnt],
                                b_ptr,
                                k_len,
                                &mut c_tile[rt..rt + r_cnt],
                                !first_acc,
                                has_avx2_fma,
                            );
                            rt += r_cnt;
                        }
                        first_acc = false;
                        ck += k_len;
                    }
                }

                unsafe {
                    store_conv_epilogue_rows(
                        &c_tile[..t_len],
                        y_ptr as *mut f32,
                        t0,
                        c_out,
                        n0,
                        lanes,
                        epilogue,
                        has_avx2,
                    );
                }
            }
        });
    };

    if total_tasks == 1 || len * c_in * c_out < 100_000 {
        for t in 0..total_tasks {
            run_task(t);
        }
    } else {
        let batch = if total_tasks >= pool.num_threads * 16 { 2 } else { 1 };
        pool.parallel_tasks_adaptive(total_tasks, batch, |_wid, t| run_task(t));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_bias_residual_16_avx2(
    src: *const f32,
    bias: *const f32,
    res: *const f32,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;
    let v0 = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(src), _mm256_loadu_ps(bias)), _mm256_loadu_ps(res));
    let v1 = _mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(src.add(8)), _mm256_loadu_ps(bias.add(8))),
        _mm256_loadu_ps(res.add(8)),
    );
    _mm256_storeu_ps(dst, v0);
    _mm256_storeu_ps(dst.add(8), v1);
}

/// 100% lossless strict FP32 L1d-fused ResidualUnit tail for `c <= 64`:
///   `out = x_res + conv1(Snake1d(conv7(x_sn) + b7, alpha1)) + b1`
///
/// Computes `conv7 -> BiasSnake` into a tiny L1d-resident tile `mid[t_tile, c]` (`<= 15 KiB`),
/// then immediately runs `conv1 -> BiasResidual` straight from L1d into `out`.
/// Eliminates the entire `scratch_b` global buffer (`~276 MB/5s` RAM write+read traffic in `w768-48k` s3!)
/// and removes 15 thread barriers per 5s utterance — accelerates `w768-48k` s3, `w384-48k` s2+s3,
/// AND DACVAE WAV encoder s0 (`C=64`) with bit-equivalent strict FP32 fidelity!
#[allow(clippy::too_many_arguments)]
pub fn conv7_snake_conv1_res_f32_parallel(
    pool: &CpuPool,
    x_sn: &[f32],
    x_res: &[f32],
    len: usize,
    c: usize,
    dilation: usize,
    w_conv7: &PackedMatrix,
    b_conv7: &[f32],
    alpha1: &[f32],
    w_conv1: &PackedMatrix,
    b_conv1: &[f32],
    out: &mut [f32],
    fast_snake: bool,
) {
    let (
        PackedMatrix::F32 { data: w7_data, .. },
        PackedMatrix::F32 { data: w1_data, .. },
    ) = (w_conv7, w_conv1)
    else {
        panic!("conv7_snake_conv1_res_f32_parallel requires PackedMatrix::F32 weights");
    };
    debug_assert!(c <= 64 && c > 0);
    debug_assert_eq!(x_sn.len(), len * c);
    debug_assert_eq!(x_res.len(), len * c);
    debug_assert_eq!(out.len(), len * c);
    if len == 0 {
        return;
    }

    let n_blocks = c.div_ceil(NR);
    let t_tile: usize = 60; // 10 * MR -> mid[60, 48] = 11.5 KiB (100% L1d hot even under SMT!)
    let total_tasks = len.div_ceil(t_tile);
    let inv_alpha1: Vec<f32> = alpha1.iter().map(|&a| 1.0 / (a + 1e-9_f32)).collect();

    let x_sn_ptr = x_sn.as_ptr() as usize;
    let x_res_ptr = x_res.as_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    let d_isize = dilation as isize;
    let len_isize = len as isize;
    let pad3 = 3 * dilation;

    let run_task = |tt: usize| {
        let t0 = tt * t_tile;
        let t1 = (t0 + t_tile).min(len);
        let t_len = t1 - t0;

        WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let zero_ptr = sc.ensure_zero_row(c);
            let need_mid = t_len * c;
            if sc.fused_mid.len() < need_mid {
                sc.fused_mid.resize(need_mid, 0.0);
            }
            let mid = &mut sc.fused_mid[..need_mid];
            let mut c6 = [[0.0f32; NR]; 6];

            // Phase 1: conv7(x_sn) + b7 -> Snake1d(alpha1) -> L1d `mid[0..t_len, 0..c]`
            for nb in 0..n_blocks {
                let n0 = nb * NR;
                let lanes = (c - n0).min(NR);
                let w7_nb = unsafe { w7_data.as_ptr().add(nb * (7 * c) * NR) };
                let b7_blk = &b_conv7[n0..n0 + lanes];
                let a1_blk = &alpha1[n0..n0 + lanes];
                let inv1_blk = &inv_alpha1[n0..n0 + lanes];

                let mut rt = 0usize;
                while rt < t_len {
                    let r_cnt = (t_len - rt).min(MR);
                    let t_base = t0 + rt;
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma && r_cnt == 6 && t_base >= pad3 && t_base + 5 + pad3 < len {
                        unsafe {
                            microkernel_6x16_conv7_interior_f32_avx2(
                                x_sn_ptr as *const f32,
                                t_base,
                                c,
                                dilation,
                                w7_nb,
                                &mut c6,
                            );
                        }
                    } else {
                        for tap in 0..7usize {
                            let shift = (tap as isize - 3) * d_isize;
                            let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                            for r in 0..r_cnt {
                                let src_t = (t_base + r) as isize + shift;
                                a_ptrs[r] = if src_t >= 0 && src_t < len_isize {
                                    unsafe { (x_sn_ptr as *const f32).add((src_t as usize) * c) }
                                } else {
                                    zero_ptr
                                };
                            }
                            microkernel_rows_16_f32_dispatch(
                                &a_ptrs[..r_cnt],
                                unsafe { w7_nb.add(tap * c * NR) },
                                c,
                                &mut c6[..r_cnt],
                                tap != 0,
                                has_avx2_fma,
                            );
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        for tap in 0..7usize {
                            let shift = (tap as isize - 3) * d_isize;
                            let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                            for r in 0..r_cnt {
                                let src_t = (t_base + r) as isize + shift;
                                a_ptrs[r] = if src_t >= 0 && src_t < len_isize {
                                    unsafe { (x_sn_ptr as *const f32).add((src_t as usize) * c) }
                                } else {
                                    zero_ptr
                                };
                            }
                            microkernel_rows_16_f32_dispatch(
                                &a_ptrs[..r_cnt],
                                unsafe { w7_nb.add(tap * c * NR) },
                                c,
                                &mut c6[..r_cnt],
                                tap != 0,
                                has_avx2_fma,
                            );
                        }
                    }
                    for r in 0..r_cnt {
                        let dst = &mut mid[(rt + r) * c + n0..(rt + r) * c + n0 + lanes];
                        snake1d_bias_inv_row(
                            &c6[r][..lanes],
                            b7_blk,
                            a1_blk,
                            inv1_blk,
                            dst,
                            fast_snake,
                        );
                    }
                    rt += r_cnt;
                }
            }

            // Phase 2: conv1(mid) + b1 + x_res -> out[t0..t1, 0..c] (all from L1d!)
            let mid_ptr = mid.as_ptr();
            let res_base = x_res_ptr as *const f32;
            let out_base = out_ptr as *mut f32;
            for nb in 0..n_blocks {
                let n0 = nb * NR;
                let lanes = (c - n0).min(NR);
                let w1_nb = unsafe { w1_data.as_ptr().add(nb * c * NR) };
                let b1_blk = &b_conv1[n0..n0 + lanes];

                let mut rt = 0usize;
                while rt < t_len {
                    let r_cnt = (t_len - rt).min(MR);
                    let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                    for r in 0..r_cnt {
                        a_ptrs[r] = unsafe { mid_ptr.add((rt + r) * c) };
                    }
                    microkernel_rows_16_f32_dispatch(
                        &a_ptrs[..r_cnt],
                        w1_nb,
                        c,
                        &mut c6[..r_cnt],
                        false,
                        has_avx2_fma,
                    );
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma && lanes == NR {
                        let bp = unsafe { b_conv1.as_ptr().add(n0) };
                        for r in 0..r_cnt {
                            let off = (t0 + rt + r) * c + n0;
                            unsafe {
                                store_bias_residual_16_avx2(
                                    c6[r].as_ptr(),
                                    bp,
                                    res_base.add(off),
                                    out_base.add(off),
                                );
                            }
                        }
                        rt += r_cnt;
                        continue;
                    }
                    for r in 0..r_cnt {
                        let off = (t0 + rt + r) * c + n0;
                        let dst = unsafe { std::slice::from_raw_parts_mut(out_base.add(off), lanes) };
                        let rv = unsafe { std::slice::from_raw_parts(res_base.add(off), lanes) };
                        for l in 0..lanes {
                            dst[l] = c6[r][l] + b1_blk[l] + rv[l];
                        }
                    }
                    rt += r_cnt;
                }
            }
        });
    };

    if total_tasks == 1 || len * c * c < 65_536 {
        for tt in 0..total_tasks {
            run_task(tt);
        }
    } else {
        let batch = if total_tasks >= pool.num_threads * 16 { 2 } else { 1 };
        pool.parallel_tasks_adaptive(total_tasks, batch, |_wid, tt| run_task(tt));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, sh);
    let s1 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_4x2_bf16_rm_avx2(
    x_ptrs: [*const f32; 4],
    r_cnt: usize,
    w0: *const u16,
    w1: *const u16,
    k: usize,
) -> [[f32; 2]; 4] {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut kk = 0usize;
    if r_cnt == 4 {
        let (x0p, x1p, x2p, x3p) = (x_ptrs[0], x_ptrs[1], x_ptrs[2], x_ptrs[3]);
        while kk + 8 <= k {
            let bw0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(w0.add(kk) as *const __m128i),
            )));
            let bw1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(w1.add(kk) as *const __m128i),
            )));
            let vx0 = _mm256_loadu_ps(x0p.add(kk));
            c00 = _mm256_fmadd_ps(vx0, bw0, c00);
            c01 = _mm256_fmadd_ps(vx0, bw1, c01);
            let vx1 = _mm256_loadu_ps(x1p.add(kk));
            c10 = _mm256_fmadd_ps(vx1, bw0, c10);
            c11 = _mm256_fmadd_ps(vx1, bw1, c11);
            let vx2 = _mm256_loadu_ps(x2p.add(kk));
            c20 = _mm256_fmadd_ps(vx2, bw0, c20);
            c21 = _mm256_fmadd_ps(vx2, bw1, c21);
            let vx3 = _mm256_loadu_ps(x3p.add(kk));
            c30 = _mm256_fmadd_ps(vx3, bw0, c30);
            c31 = _mm256_fmadd_ps(vx3, bw1, c31);
            kk += 8;
        }
    } else {
        while kk + 8 <= k {
            let bw0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(w0.add(kk) as *const __m128i),
            )));
            let bw1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(w1.add(kk) as *const __m128i),
            )));
            let vx0 = _mm256_loadu_ps(x_ptrs[0].add(kk));
            c00 = _mm256_fmadd_ps(vx0, bw0, c00);
            c01 = _mm256_fmadd_ps(vx0, bw1, c01);
            if r_cnt >= 2 {
                let vx1 = _mm256_loadu_ps(x_ptrs[1].add(kk));
                c10 = _mm256_fmadd_ps(vx1, bw0, c10);
                c11 = _mm256_fmadd_ps(vx1, bw1, c11);
            }
            if r_cnt >= 3 {
                let vx2 = _mm256_loadu_ps(x_ptrs[2].add(kk));
                c20 = _mm256_fmadd_ps(vx2, bw0, c20);
                c21 = _mm256_fmadd_ps(vx2, bw1, c21);
            }
            kk += 8;
        }
    }
    let mut out = [
        [hsum256_ps(c00), hsum256_ps(c01)],
        [hsum256_ps(c10), hsum256_ps(c11)],
        [hsum256_ps(c20), hsum256_ps(c21)],
        [hsum256_ps(c30), hsum256_ps(c31)],
    ];
    while kk < k {
        let fw0 = half::bf16::from_bits(*w0.add(kk)).to_f32();
        let fw1 = half::bf16::from_bits(*w1.add(kk)).to_f32();
        for r in 0..r_cnt {
            let xv = *x_ptrs[r].add(kk);
            out[r][0] += xv * fw0;
            out[r][1] += xv * fw1;
        }
        kk += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_4x2_i8_rm_avx2(
    x_ptrs: [*const f32; 4],
    r_cnt: usize,
    w0: *const i8,
    w1: *const i8,
    k: usize,
) -> [[f32; 2]; 4] {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut kk = 0usize;
    while kk + 8 <= k {
        let bw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(w0.add(kk) as *const __m128i)));
        let bw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(w1.add(kk) as *const __m128i)));
        let vx0 = _mm256_loadu_ps(x_ptrs[0].add(kk));
        c00 = _mm256_fmadd_ps(vx0, bw0, c00);
        c01 = _mm256_fmadd_ps(vx0, bw1, c01);
        if r_cnt >= 2 {
            let vx1 = _mm256_loadu_ps(x_ptrs[1].add(kk));
            c10 = _mm256_fmadd_ps(vx1, bw0, c10);
            c11 = _mm256_fmadd_ps(vx1, bw1, c11);
        }
        if r_cnt >= 3 {
            let vx2 = _mm256_loadu_ps(x_ptrs[2].add(kk));
            c20 = _mm256_fmadd_ps(vx2, bw0, c20);
            c21 = _mm256_fmadd_ps(vx2, bw1, c21);
        }
        if r_cnt == 4 {
            let vx3 = _mm256_loadu_ps(x_ptrs[3].add(kk));
            c30 = _mm256_fmadd_ps(vx3, bw0, c30);
            c31 = _mm256_fmadd_ps(vx3, bw1, c31);
        }
        kk += 8;
    }
    let mut out = [
        [hsum256_ps(c00), hsum256_ps(c01)],
        [hsum256_ps(c10), hsum256_ps(c11)],
        [hsum256_ps(c20), hsum256_ps(c21)],
        [hsum256_ps(c30), hsum256_ps(c31)],
    ];
    while kk < k {
        let fw0 = *w0.add(kk) as f32;
        let fw1 = *w1.add(kk) as f32;
        for r in 0..r_cnt {
            let xv = *x_ptrs[r].add(kk);
            out[r][0] += xv * fw0;
            out[r][1] += xv * fw1;
        }
        kk += 1;
    }
    out
}

/// Zero-pack direct row-major BF16 GEMM (`Y[M, N] = X[M, K] @ W_bf16[N, K]^T`, optional RNE BF16 rounding).
/// Avoids allocating & transposing weight buffers when streaming cold/low-RAM layers (ModernBERT, captions, speaker KV).
#[allow(clippy::too_many_arguments)]
pub fn gemm_rm_bf16_parallel(
    pool: &CpuPool,
    x: &[f32],
    w_bf16_rm: &[u16],
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    round_out_bf16: bool,
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w_bf16_rm.len(), n * k);
    debug_assert_eq!(y.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let n_chunk = 8usize;
    let tasks = n.div_ceil(n_chunk);
    let x_ptr = x.as_ptr() as usize;
    let w_ptr = w_bf16_rm.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_task = |t: usize| {
        let o0 = t * n_chunk;
        let o1 = (o0 + n_chunk).min(n);
        let xb = x_ptr as *const f32;
        let wb = w_ptr as *const u16;
        let yb = y_ptr as *mut f32;
        let mut o = o0;
        while o + 2 <= o1 {
            let w0 = unsafe { wb.add(o * k) };
            let w1 = unsafe { wb.add((o + 1) * k) };
            let mut r = 0usize;
            while r < m {
                let r_cnt = (m - r).min(4);
                let mut x_ptrs = [std::ptr::null::<f32>(); 4];
                for i in 0..r_cnt {
                    x_ptrs[i] = unsafe { xb.add((r + i) * k) };
                }
                #[cfg(target_arch = "x86_64")]
                let res = if has_avx2_fma {
                    unsafe { dot_4x2_bf16_rm_avx2(x_ptrs, r_cnt, w0, w1, k) }
                } else {
                    let mut tmp = [[0.0f32; 2]; 4];
                    for i in 0..r_cnt {
                        let (mut a0, mut a1) = (0.0f32, 0.0f32);
                        for kk in 0..k {
                            let xv = unsafe { *x_ptrs[i].add(kk) };
                            a0 += xv * bf16::from_bits(unsafe { *w0.add(kk) }).to_f32();
                            a1 += xv * bf16::from_bits(unsafe { *w1.add(kk) }).to_f32();
                        }
                        tmp[i] = [a0, a1];
                    }
                    tmp
                };
                #[cfg(not(target_arch = "x86_64"))]
                let res = {
                    let _ = has_avx2_fma;
                    let mut tmp = [[0.0f32; 2]; 4];
                    for i in 0..r_cnt {
                        let (mut a0, mut a1) = (0.0f32, 0.0f32);
                        for kk in 0..k {
                            let xv = unsafe { *x_ptrs[i].add(kk) };
                            a0 += xv * bf16::from_bits(unsafe { *w0.add(kk) }).to_f32();
                            a1 += xv * bf16::from_bits(unsafe { *w1.add(kk) }).to_f32();
                        }
                        tmp[i] = [a0, a1];
                    }
                    tmp
                };
                for i in 0..r_cnt {
                    let mut v0 = res[i][0];
                    let mut v1 = res[i][1];
                    if round_out_bf16 {
                        v0 = round_bf16(v0);
                        v1 = round_bf16(v1);
                    }
                    unsafe {
                        *yb.add((r + i) * n + o) = v0;
                        *yb.add((r + i) * n + o + 1) = v1;
                    }
                }
                r += r_cnt;
            }
            o += 2;
        }
        while o < o1 {
            let w0 = unsafe { wb.add(o * k) };
            for r in 0..m {
                let xp = unsafe { xb.add(r * k) };
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += unsafe { *xp.add(kk) } * bf16::from_bits(unsafe { *w0.add(kk) }).to_f32();
                }
                if round_out_bf16 {
                    acc = round_bf16(acc);
                }
                unsafe {
                    *yb.add(r * n + o) = acc;
                }
            }
            o += 1;
        }
    };

    if tasks == 1 || m * n * k < 131_072 {
        for t in 0..tasks {
            run_task(t);
        }
    } else {
        pool.parallel_tasks_adaptive(tasks, 2, |_wid, t| run_task(t));
    }
}

/// Zero-pack direct row-major native INT8-WO GEMM (`Y[M, N] = X[M, K] @ (qdata[N, K] * scale[N])^T`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_rm_i8wo_parallel(
    pool: &CpuPool,
    x: &[f32],
    qdata_rm: &[i8],
    scale_bf16: &[bf16],
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    round_out_bf16: bool,
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(qdata_rm.len(), n * k);
    debug_assert_eq!(scale_bf16.len(), n);
    debug_assert_eq!(y.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let n_chunk = 8usize;
    let tasks = n.div_ceil(n_chunk);
    let x_ptr = x.as_ptr() as usize;
    let q_ptr = qdata_rm.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_task = |t: usize| {
        let o0 = t * n_chunk;
        let o1 = (o0 + n_chunk).min(n);
        let xb = x_ptr as *const f32;
        let qb = q_ptr as *const i8;
        let yb = y_ptr as *mut f32;
        let mut o = o0;
        while o + 2 <= o1 {
            let w0 = unsafe { qb.add(o * k) };
            let w1 = unsafe { qb.add((o + 1) * k) };
            let s0 = scale_bf16[o].to_f32();
            let s1 = scale_bf16[o + 1].to_f32();
            let mut r = 0usize;
            while r < m {
                let r_cnt = (m - r).min(4);
                let mut x_ptrs = [std::ptr::null::<f32>(); 4];
                for i in 0..r_cnt {
                    x_ptrs[i] = unsafe { xb.add((r + i) * k) };
                }
                #[cfg(target_arch = "x86_64")]
                let res = if has_avx2_fma {
                    unsafe { dot_4x2_i8_rm_avx2(x_ptrs, r_cnt, w0, w1, k) }
                } else {
                    let mut tmp = [[0.0f32; 2]; 4];
                    for i in 0..r_cnt {
                        let (mut a0, mut a1) = (0.0f32, 0.0f32);
                        for kk in 0..k {
                            let xv = unsafe { *x_ptrs[i].add(kk) };
                            a0 += xv * (unsafe { *w0.add(kk) } as f32);
                            a1 += xv * (unsafe { *w1.add(kk) } as f32);
                        }
                        tmp[i] = [a0, a1];
                    }
                    tmp
                };
                #[cfg(not(target_arch = "x86_64"))]
                let res = {
                    let _ = has_avx2_fma;
                    let mut tmp = [[0.0f32; 2]; 4];
                    for i in 0..r_cnt {
                        let (mut a0, mut a1) = (0.0f32, 0.0f32);
                        for kk in 0..k {
                            let xv = unsafe { *x_ptrs[i].add(kk) };
                            a0 += xv * (unsafe { *w0.add(kk) } as f32);
                            a1 += xv * (unsafe { *w1.add(kk) } as f32);
                        }
                        tmp[i] = [a0, a1];
                    }
                    tmp
                };
                for i in 0..r_cnt {
                    let mut v0 = res[i][0] * s0;
                    let mut v1 = res[i][1] * s1;
                    if round_out_bf16 {
                        v0 = round_bf16(v0);
                        v1 = round_bf16(v1);
                    }
                    unsafe {
                        *yb.add((r + i) * n + o) = v0;
                        *yb.add((r + i) * n + o + 1) = v1;
                    }
                }
                r += r_cnt;
            }
            o += 2;
        }
        while o < o1 {
            let w0 = unsafe { qb.add(o * k) };
            let s0 = scale_bf16[o].to_f32();
            for r in 0..m {
                let xp = unsafe { xb.add(r * k) };
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += unsafe { *xp.add(kk) } * (unsafe { *w0.add(kk) } as f32);
                }
                acc *= s0;
                if round_out_bf16 {
                    acc = round_bf16(acc);
                }
                unsafe {
                    *yb.add(r * n + o) = acc;
                }
            }
            o += 1;
        }
    };

    if tasks == 1 || m * n * k < 131_072 {
        for t in 0..tasks {
            run_task(t);
        }
    } else {
        pool.parallel_tasks_adaptive(tasks, 2, |_wid, t| run_task(t));
    }
}

/// Register-resident dual-tap polyphase ConvTranspose1d 6x16 FP32 AVX2+FMA3 microkernel:
/// keeps all 12 YMM accumulators LIVE across BOTH `w_left` (`X[j-1]`) AND `w_right` (`X[j]`),
/// adds `bias` in registers, and stores directly to `y`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn microkernel_6x16_convt_interior_f32_avx2(
    x_ptr: *const f32,
    j_base: usize,
    c_in: usize,
    w_left_nb: *const f32,
    w_right_nb: *const f32,
    bias_nb: *const f32,
    y_base: *mut f32,
    u_base: usize,
    stride: usize,
    c_out: usize,
    n0: usize,
    lanes: usize,
) {
    use std::arch::x86_64::*;
    let b0_init = _mm256_loadu_ps(bias_nb);
    let b1_init = if lanes == NR {
        _mm256_loadu_ps(bias_nb.add(8))
    } else {
        _mm256_setzero_ps()
    };
    let mut c00 = b0_init;
    let mut c01 = b1_init;
    let mut c10 = b0_init;
    let mut c11 = b1_init;
    let mut c20 = b0_init;
    let mut c21 = b1_init;
    let mut c30 = b0_init;
    let mut c31 = b1_init;
    let mut c40 = b0_init;
    let mut c41 = b1_init;
    let mut c50 = b0_init;
    let mut c51 = b1_init;

    macro_rules! run_side {
        ($x_start:expr, $w_nb:expr) => {{
            let a0 = x_ptr.add($x_start * c_in);
            let a1 = a0.add(c_in);
            let a2 = a1.add(c_in);
            let a3 = a2.add(c_in);
            let a4 = a3.add(c_in);
            let a5 = a4.add(c_in);
            macro_rules! step {
                ($kk:expr) => {{
                    let bp = $w_nb.add($kk * 16);
                    let w0 = _mm256_loadu_ps(bp);
                    let w1 = _mm256_loadu_ps(bp.add(8));
                    let x0 = _mm256_broadcast_ss(&*a0.add($kk));
                    c00 = _mm256_fmadd_ps(x0, w0, c00);
                    c01 = _mm256_fmadd_ps(x0, w1, c01);
                    let x1 = _mm256_broadcast_ss(&*a1.add($kk));
                    c10 = _mm256_fmadd_ps(x1, w0, c10);
                    c11 = _mm256_fmadd_ps(x1, w1, c11);
                    let x2 = _mm256_broadcast_ss(&*a2.add($kk));
                    c20 = _mm256_fmadd_ps(x2, w0, c20);
                    c21 = _mm256_fmadd_ps(x2, w1, c21);
                    let x3 = _mm256_broadcast_ss(&*a3.add($kk));
                    c30 = _mm256_fmadd_ps(x3, w0, c30);
                    c31 = _mm256_fmadd_ps(x3, w1, c31);
                    let x4 = _mm256_broadcast_ss(&*a4.add($kk));
                    c40 = _mm256_fmadd_ps(x4, w0, c40);
                    c41 = _mm256_fmadd_ps(x4, w1, c41);
                    let x5 = _mm256_broadcast_ss(&*a5.add($kk));
                    c50 = _mm256_fmadd_ps(x5, w0, c50);
                    c51 = _mm256_fmadd_ps(x5, w1, c51);
                }};
            }
            let mut kk = 0usize;
            while kk + 4 <= c_in {
                step!(kk);
                step!(kk + 1);
                step!(kk + 2);
                step!(kk + 3);
                kk += 4;
            }
            while kk < c_in {
                step!(kk);
                kk += 1;
            }
        }};
    }

    run_side!(j_base - 1, w_left_nb);
    run_side!(j_base, w_right_nb);

    if lanes == NR {
        let mut u = u_base;
        _mm256_storeu_ps(y_base.add(u * c_out + n0), c00);
        _mm256_storeu_ps(y_base.add(u * c_out + n0 + 8), c01);
        u += stride;
        _mm256_storeu_ps(y_base.add(u * c_out + n0), c10);
        _mm256_storeu_ps(y_base.add(u * c_out + n0 + 8), c11);
        u += stride;
        _mm256_storeu_ps(y_base.add(u * c_out + n0), c20);
        _mm256_storeu_ps(y_base.add(u * c_out + n0 + 8), c21);
        u += stride;
        _mm256_storeu_ps(y_base.add(u * c_out + n0), c30);
        _mm256_storeu_ps(y_base.add(u * c_out + n0 + 8), c31);
        u += stride;
        _mm256_storeu_ps(y_base.add(u * c_out + n0), c40);
        _mm256_storeu_ps(y_base.add(u * c_out + n0 + 8), c41);
        u += stride;
        _mm256_storeu_ps(y_base.add(u * c_out + n0), c50);
        _mm256_storeu_ps(y_base.add(u * c_out + n0 + 8), c51);
    } else {
        let mut tmp = [[0.0f32; NR]; 6];
        _mm256_storeu_ps(tmp[0].as_mut_ptr(), c00);
        _mm256_storeu_ps(tmp[0].as_mut_ptr().add(8), c01);
        _mm256_storeu_ps(tmp[1].as_mut_ptr(), c10);
        _mm256_storeu_ps(tmp[1].as_mut_ptr().add(8), c11);
        _mm256_storeu_ps(tmp[2].as_mut_ptr(), c20);
        _mm256_storeu_ps(tmp[2].as_mut_ptr().add(8), c21);
        _mm256_storeu_ps(tmp[3].as_mut_ptr(), c30);
        _mm256_storeu_ps(tmp[3].as_mut_ptr().add(8), c31);
        _mm256_storeu_ps(tmp[4].as_mut_ptr(), c40);
        _mm256_storeu_ps(tmp[4].as_mut_ptr().add(8), c41);
        _mm256_storeu_ps(tmp[5].as_mut_ptr(), c50);
        _mm256_storeu_ps(tmp[5].as_mut_ptr().add(8), c51);
        let mut u = u_base;
        for rr in 0..6 {
            let dst = std::slice::from_raw_parts_mut(y_base.add(u * c_out + n0), lanes);
            for l in 0..lanes {
                dst[l] = if l >= 8 { tmp[rr][l] + *bias_nb.add(l) } else { tmp[rr][l] };
            }
            u += stride;
        }
    }
}

/// Direct polyphase `ConvTranspose1d` (`k = 2 * stride`, `pad = stride / 2`) — ZERO col2im buffer!
///
/// Matches `crates/iro-cuda/kernels/codec.cu:68-79` verbatim:
/// For output time `u in 0..(in_len * stride)`:
///   `t = u + stride / 2`, `j = t / stride`, `r = t % stride`:
///   `y[u] = bias + (if j > 0 { X[j-1] @ W_tap[r + stride]^T } else { 0 })
///                + (if j < in_len { X[j] @ W_tap[r]^T } else { 0 })`
///
/// Here `w_taps` has length `2 * stride`, where `w_taps[tap]` is a `PackedMatrix` of shape
/// `[c_out, c_in]` holding folded weights for `tap in 0..2*stride`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose_polyphase_parallel(
    pool: &CpuPool,
    x: &[f32],
    in_len: usize,
    c_in: usize,
    stride: usize,
    w_taps: &[PackedMatrix],
    bias: &[f32],
    y: &mut [f32],
) {
    let c_out = bias.len();
    let out_len = in_len * stride;
    debug_assert_eq!(w_taps.len(), 2 * stride);
    debug_assert_eq!(x.len(), in_len * c_in);
    debug_assert_eq!(y.len(), out_len * c_out);
    if in_len == 0 || c_out == 0 {
        return;
    }

    let n_blocks = c_out.div_ceil(NR);
    let half_s = stride / 2;
    // Output group index `j` runs over `0..=in_len` (since `u = 0..in_len*stride` -> `t = half_s .. in_len*stride + half_s`).
    // Actually each phase `r in 0..stride` has `j_count` valid output indices `u = j*stride + r - half_s in 0..out_len`.
    let mc_j: usize = if in_len <= 128 {
        in_len + 1
    } else if c_in >= 768 {
        48
    } else {
        96
    };
    let kc: usize = c_in.min(256);
    let j_total = in_len + 1;
    let j_tiles = j_total.div_ceil(mc_j);

    // Task unit: (j_tile, phase r, n_block_group)
    let nb_per_task: usize = if c_out >= 384 {
        4
    } else if c_out >= 192 {
        3
    } else {
        2
    };
    let n_groups = n_blocks.div_ceil(nb_per_task);
    let total_tasks = j_tiles * stride * n_groups;

    let x_ptr = x.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let is_f32 = matches!(w_taps[0], PackedMatrix::F32 { .. });
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_task = |task_idx: usize| {
        let ng = task_idx % n_groups;
        let rem = task_idx / n_groups;
        let r_phase = rem % stride;
        let jt = rem / stride;

        let j0 = jt * mc_j;
        let j1 = (j0 + mc_j).min(j_total);

        // O(1) exact valid j range for phase `r_phase` without allocating `valid_j`:
        // `t = j * stride + r_phase >= half_s` and `u = t - half_s < out_len`.
        let j_min_valid = if r_phase < half_s { 1usize } else { 0usize };
        let j_max_valid = (out_len + half_s).saturating_sub(r_phase).div_ceil(stride);
        let j_start = j0.max(j_min_valid);
        let j_end = j1.min(j_max_valid);
        if j_start >= j_end {
            return;
        }

        let m_len = j_end - j_start;
        let w_left = &w_taps[r_phase + stride];
        let w_right = &w_taps[r_phase];
        let nb_start = ng * nb_per_task;
        let nb_end = (nb_start + nb_per_task).min(n_blocks);

        // Register-resident dual-tap FP32 fast path for `c_in <= 384` (covers s1/s2/s3 in w768-48k!)
        #[cfg(target_arch = "x86_64")]
        if is_f32 && has_avx2_fma && c_in <= 384 {
            let (PackedMatrix::F32 { data: wl_data, .. }, PackedMatrix::F32 { data: wr_data, .. }) =
                (w_left, w_right)
            else {
                unreachable!()
            };
            let y_base = y_ptr as *mut f32;
            WORKER_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let zero_ptr = sc.ensure_zero_row(c_in);
                let mut c6 = [[0.0f32; NR]; 6];
                for nb in nb_start..nb_end {
                    let n0 = nb * NR;
                    let lanes = (c_out - n0).min(NR);
                    let wl_nb = unsafe { wl_data.as_ptr().add(nb * c_in * NR) };
                    let wr_nb = unsafe { wr_data.as_ptr().add(nb * c_in * NR) };
                    let b_blk = &bias[n0..n0 + lanes];
                    let mut rm = 0usize;
                    while rm < m_len {
                        let r_cnt = (m_len - rm).min(MR);
                        let j_base = j_start + rm;
                        let u_base = j_base * stride + r_phase - half_s;
                        if r_cnt == 6 && j_base > 0 && j_base + 5 < in_len && lanes == NR {
                            unsafe {
                                microkernel_6x16_convt_interior_f32_avx2(
                                    x_ptr as *const f32,
                                    j_base,
                                    c_in,
                                    wl_nb,
                                    wr_nb,
                                    bias.as_ptr().add(n0),
                                    y_base,
                                    u_base,
                                    stride,
                                    c_out,
                                    n0,
                                    lanes,
                                );
                            }
                        } else {
                            let mut a_left = [std::ptr::null::<f32>(); MR];
                            let mut a_right = [std::ptr::null::<f32>(); MR];
                            for rr in 0..r_cnt {
                                let j = j_base + rr;
                                a_left[rr] = if j > 0 {
                                    unsafe { (x_ptr as *const f32).add((j - 1) * c_in) }
                                } else {
                                    zero_ptr
                                };
                                a_right[rr] = if j < in_len {
                                    unsafe { (x_ptr as *const f32).add(j * c_in) }
                                } else {
                                    zero_ptr
                                };
                            }
                            unsafe {
                                microkernel_rows_16_f32_avx2(
                                    &a_left[..r_cnt],
                                    wl_nb,
                                    c_in,
                                    &mut c6[..r_cnt],
                                    false,
                                );
                                microkernel_rows_16_f32_avx2(
                                    &a_right[..r_cnt],
                                    wr_nb,
                                    c_in,
                                    &mut c6[..r_cnt],
                                    true,
                                );
                            }
                            let mut u = u_base;
                            for rr in 0..r_cnt {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(y_base.add(u * c_out + n0), lanes)
                                };
                                for l in 0..lanes {
                                    dst[l] = c6[rr][l] + b_blk[l];
                                }
                                u += stride;
                            }
                        }
                        rm += r_cnt;
                    }
                }
            });
            return;
        }

        WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_c_tile(m_len);
            let zero_ptr = sc.ensure_zero_row(c_in);
            let WorkerScratch {
                b_scratch, c_tile, ..
            } = &mut *sc;

            for nb in nb_start..nb_end {
                let n0 = nb * NR;
                let lanes = (c_out - n0).min(NR);

                // 1. Left contribution: j > 0 -> X[j - 1] @ W[r + stride]^T
                let mut first_acc = true;
                let mut ck = 0usize;
                while ck < c_in {
                    let k_len = (c_in - ck).min(kc);
                    let b_ptr: *const f32 = if is_f32 {
                        match w_left {
                            PackedMatrix::F32 { data, .. } => unsafe {
                                data.as_ptr().add((nb * c_in + ck) * NR)
                            },
                            _ => unreachable!(),
                        }
                    } else {
                        unpack_panel_f32(w_left, nb, ck, k_len, b_scratch);
                        b_scratch.as_ptr()
                    };

                    let mut rm = 0usize;
                    while rm < m_len {
                        let r_cnt = (m_len - rm).min(MR);
                        let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                        for rr in 0..r_cnt {
                            let j = j_start + rm + rr;
                            a_ptrs[rr] = if j > 0 {
                                unsafe { (x_ptr as *const f32).add((j - 1) * c_in + ck) }
                            } else {
                                unsafe { zero_ptr.add(ck) }
                            };
                        }
                        microkernel_rows_16_f32_dispatch(
                            &a_ptrs[..r_cnt],
                            b_ptr,
                            k_len,
                            &mut c_tile[rm..rm + r_cnt],
                            !first_acc,
                            has_avx2_fma,
                        );
                        rm += r_cnt;
                    }
                    first_acc = false;
                    ck += k_len;
                }

                // 2. Right contribution: j < in_len -> X[j] @ W[r]^T (accumulate into c_tile!)
                ck = 0;
                while ck < c_in {
                    let k_len = (c_in - ck).min(kc);
                    let b_ptr: *const f32 = if is_f32 {
                        match w_right {
                            PackedMatrix::F32 { data, .. } => unsafe {
                                data.as_ptr().add((nb * c_in + ck) * NR)
                            },
                            _ => unreachable!(),
                        }
                    } else {
                        unpack_panel_f32(w_right, nb, ck, k_len, b_scratch);
                        b_scratch.as_ptr()
                    };

                    let mut rm = 0usize;
                    while rm < m_len {
                        let r_cnt = (m_len - rm).min(MR);
                        let mut a_ptrs = [std::ptr::null::<f32>(); MR];
                        for rr in 0..r_cnt {
                            let j = j_start + rm + rr;
                            a_ptrs[rr] = if j < in_len {
                                unsafe { (x_ptr as *const f32).add(j * c_in + ck) }
                            } else {
                                unsafe { zero_ptr.add(ck) }
                            };
                        }
                        microkernel_rows_16_f32_dispatch(
                            &a_ptrs[..r_cnt],
                            b_ptr,
                            k_len,
                            &mut c_tile[rm..rm + r_cnt],
                            true,
                            has_avx2_fma,
                        );
                        rm += r_cnt;
                    }
                    ck += k_len;
                }

                // Add bias and write to output time positions `u = j * stride + r_phase - half_s`
                let b_blk = &bias[n0..n0 + lanes];
                let y_base = y_ptr as *mut f32;
                let mut u = j_start * stride + r_phase - half_s;
                for rr in 0..m_len {
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut(y_base.add(u * c_out + n0), lanes) };
                    for l in 0..lanes {
                        dst[l] = c_tile[rr][l] + b_blk[l];
                    }
                    u += stride;
                }
            }
        });
    };

    if total_tasks == 1 {
        run_task(0);
    } else {
        let batch = if total_tasks >= pool.num_threads * 16 { 2 } else { 1 };
        pool.parallel_tasks_adaptive(total_tasks, batch, |_wid, t| run_task(t));
    }
}

/// Fused final mono head: `Snake1d(h4, mono_alpha)` -> `Conv1d(k=7, pad=3, ch -> 1)` -> `tanh`.
/// Supports `ch = 96` (original DACVAE), `48` (DeNA w768-48k), and `24` (DeNA w384-48k).
/// Computes Snake1d strictly ONCE per input row inside a small L1 sliding window per strip.
#[allow(clippy::too_many_arguments)]
pub fn conv7_mono_tanh_parallel(
    pool: &CpuPool,
    h4: &[f32],
    len4: usize,
    mono_alpha: &[f32], // [ch]
    mono_w: &[f32],     // [7 * ch] tap-major
    mono_bias: f32,
    skip: usize,
    keep: usize,
    out_pcm: &mut [f32],
    fast_snake: bool,
) {
    let ch = mono_alpha.len();
    let kdim = 7 * ch;
    debug_assert!(ch > 0 && ch % 8 == 0);
    debug_assert_eq!(mono_w.len(), kdim);
    debug_assert_eq!(out_pcm.len(), keep);
    if keep == 0 {
        return;
    }

    let strip = 1024usize;
    let num_strips = keep.div_ceil(strip);
    let out_ptr = out_pcm.as_mut_ptr() as usize;

    let run_strip = |s_idx: usize| {
        let off = s_idx * strip;
        let cnt = (keep - off).min(strip);
        let row_start = (skip + off) as isize - 3;
        let win_rows = cnt + 6;
        let need = win_rows * ch;
        let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

        WORKER_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.mono_act.len() < need {
                sc.mono_act.resize(need, 0.0);
            }
            let act = &mut sc.mono_act[..need];

            // Compute Snake1d strictly once per needed row in `[row_start .. row_start + win_rows)`
            for r in 0..win_rows {
                let src_r = row_start + r as isize;
                if src_r >= 0 && (src_r as usize) < len4 {
                    let s = src_r as usize * ch;
                    snake1d_row(&h4[s..s + ch], mono_alpha, &mut act[r * ch..(r + 1) * ch], fast_snake);
                } else {
                    act[r * ch..(r + 1) * ch].fill(0.0);
                }
            }

            let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(off), cnt) };
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    conv7_mono_strip_avx2(act, mono_w, mono_bias, ch, dst);
                }
                return;
            }
            let _ = has_avx2_fma;
            for i in 0..cnt {
                let mut sum = 0.0f32;
                let base = i * ch;
                for j in 0..kdim {
                    sum += act[base + j] * mono_w[j];
                }
                dst[i] = (sum + mono_bias).tanh();
            }
        });
    };

    if num_strips == 1 {
        run_strip(0);
    } else {
        pool.parallel_tasks(num_strips, |_wid, s| run_strip(s));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn conv7_mono_strip_avx2(act: &[f32], mono_w: &[f32], mono_bias: f32, ch: usize, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let wp = mono_w.as_ptr();
    let ap = act.as_ptr();
    let kdim = 7 * ch;
    for (i, out_val) in dst.iter_mut().enumerate() {
        let base = ap.add(i * ch);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 32 <= kdim {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(base.add(j)), _mm256_loadu_ps(wp.add(j)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(base.add(j + 8)),
                _mm256_loadu_ps(wp.add(j + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(base.add(j + 16)),
                _mm256_loadu_ps(wp.add(j + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(base.add(j + 24)),
                _mm256_loadu_ps(wp.add(j + 24)),
                acc3,
            );
            j += 32;
        }
        while j + 8 <= kdim {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(base.add(j)), _mm256_loadu_ps(wp.add(j)), acc0);
            j += 8;
        }
        let s01 = _mm256_add_ps(acc0, acc1);
        let s23 = _mm256_add_ps(acc2, acc3);
        let sum8 = _mm256_add_ps(s01, s23);
        let hi128 = _mm256_extractf128_ps::<1>(sum8);
        let lo128 = _mm256_castps256_ps128(sum8);
        let sum4 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let sum1 = _mm_add_ss(sum2, _mm_movehl_ps(shuf, sum2));
        let dot = _mm_cvtss_f32(sum1);
        *out_val = (dot + mono_bias).tanh();
    }
}

/// Apply Snake1d across `[len, c]` in parallel on `pool`.
pub fn snake1d_parallel(
    pool: &CpuPool,
    src: &[f32],
    alpha: &[f32],
    dst: &mut [f32],
    len: usize,
    fast_avx2: bool,
) {
    let c = alpha.len();
    debug_assert_eq!(src.len(), len * c);
    debug_assert_eq!(dst.len(), len * c);
    if len == 0 {
        return;
    }
    let chunk_rows = (8192 / c).max(16);
    let tasks = len.div_ceil(chunk_rows);
    let src_ptr = src.as_ptr() as usize;
    let dst_ptr = dst.as_mut_ptr() as usize;
    let inv_alpha: Vec<f32> = alpha.iter().map(|&a| 1.0 / (a + 1e-9_f32)).collect();
    if tasks == 1 || len * c < 32_768 {
        for r in 0..len {
            let off = r * c;
            snake1d_inv_row(&src[off..off + c], alpha, &inv_alpha, &mut dst[off..off + c], fast_avx2);
        }
    } else {
        pool.parallel_tasks(tasks, |_wid, t| {
            let r0 = t * chunk_rows;
            let r1 = (r0 + chunk_rows).min(len);
            for r in r0..r1 {
                let off = r * c;
                unsafe {
                    let s = std::slice::from_raw_parts((src_ptr as *const f32).add(off), c);
                    let d = std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(off), c);
                    snake1d_inv_row(s, alpha, &inv_alpha, d, fast_avx2);
                }
            }
        });
    }
}

/// Utility used in unit tests and reference paths.
#[allow(dead_code)]
pub fn snake_ref_elem(x: f32, a: f32) -> f32 {
    snake_scalar(x, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                u * 0.5
            })
            .collect()
    }

    #[test]
    fn test_packed_gemm_matches_f64_across_shapes_and_dtypes() {
        let pool = CpuPool::new(Some(4)).unwrap();
        for &(m, n, k) in &[(1, 32, 128), (5, 96, 672), (7, 512, 768), (19, 1996, 260), (125, 128, 300)] {
            let x = lcg_vec(m * k, 12345 + (m * 7 + n) as u64);
            let w = lcg_vec(n * k, 98765 + (k * 3 + n) as u64);
            let bias = lcg_vec(n, 4242);

            // Reference in f64
            let mut ref_y = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += (x[r * k + kk] as f64) * (w[c * k + kk] as f64);
                    }
                    ref_y[r * n + c] = acc + bias[c] as f64;
                }
            }

            // Route A F32
            let pw = PackedMatrix::pack_f32(&w, n, k);
            let mut y = vec![0.0f32; m * n];
            gemm_packed_parallel(&pool, &x, &pw, &mut y, m, Epilogue::Bias(&bias));

            // Route B F32
            let mut yb = vec![0.0f32; m * n];
            gemm_ref_b_f32(&x, &w, &mut yb, m, n, k, false);
            for r in 0..m {
                for c in 0..n {
                    yb[r * n + c] += bias[c];
                }
            }

            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for i in 0..(m * n) {
                let d = y[i] as f64 - ref_y[i];
                num += d * d;
                den += ref_y[i] * ref_y[i];
                assert!((y[i] - yb[i]).abs() < 1e-4, "A vs B mismatch at {i}: {} vs {}", y[i], yb[i]);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            assert!(rel_l2 <= 2e-5, "F32 rel_l2={rel_l2} for ({m},{n},{k})");

            // Route A BF16 vs f64-of-BF16
            let w_bf16_ref: Vec<f32> = w.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
            let pw_bf16 = PackedMatrix::pack_bf16_from_f32(&w, n, k);
            let mut y_bf = vec![0.0f32; m * n];
            gemm_packed_parallel(&pool, &x, &pw_bf16, &mut y_bf, m, Epilogue::None);
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += (x[r * k + kk] as f64) * (w_bf16_ref[c * k + kk] as f64);
                    }
                    assert!(
                        (y_bf[r * n + c] as f64 - acc).abs() < 2e-4,
                        "BF16 mismatch at ({r},{c})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_implicit_conv1d_k7_matches_scalar_dilated() {
        let pool = CpuPool::new(Some(4)).unwrap();
        for &d in &[1usize, 3, 9] {
            let len = 37;
            let c_in = 24;
            let c_out = 40;
            let x = lcg_vec(len * c_in, 100 + d as u64);
            // W tap-major: [c_out, 7 * c_in]
            let w_rm = lcg_vec(c_out * 7 * c_in, 200 + d as u64);
            let bias = lcg_vec(c_out, 300 + d as u64);
            let pw = PackedMatrix::pack_f32(&w_rm, c_out, 7 * c_in);

            let mut y = vec![0.0f32; len * c_out];
            conv1d_k7_implicit_parallel(&pool, &x, len, c_in, d, &pw, &mut y, Epilogue::Bias(&bias));

            for t in 0..len {
                for o in 0..c_out {
                    let mut acc = bias[o] as f64;
                    for tap in 0..7usize {
                        let st = t as isize + (tap as isize - 3) * d as isize;
                        if st >= 0 && (st as usize) < len {
                            for ci in 0..c_in {
                                acc += (x[st as usize * c_in + ci] as f64)
                                    * (w_rm[o * (7 * c_in) + tap * c_in + ci] as f64);
                            }
                        }
                    }
                    let diff = (y[t * c_out + o] as f64 - acc).abs();
                    assert!(diff < 1e-4, "conv k7 d={d} mismatch at ({t},{o}): diff={diff}");
                }
            }
        }
    }

    #[test]
    fn test_polyphase_conv_transpose_matches_col2im() {
        let pool = CpuPool::new(Some(4)).unwrap();
        for &stride in &[2usize, 8, 10, 12] {
            let in_len = 13;
            let c_in = 20;
            let c_out = 24;
            let k = 2 * stride;
            let x = lcg_vec(in_len * c_in, 777 + stride as u64);
            let bias = lcg_vec(c_out, 888 + stride as u64);
            // Tap-major weights: w_tap[tap] has [c_out, c_in]
            let mut tap_rm = Vec::with_capacity(k);
            let mut tap_packed = Vec::with_capacity(k);
            for tap in 0..k {
                let w = lcg_vec(c_out * c_in, 1000 + (stride * 100 + tap) as u64);
                tap_packed.push(PackedMatrix::pack_f32(&w, c_out, c_in));
                tap_rm.push(w);
            }

            let out_len = in_len * stride;
            let mut y = vec![0.0f32; out_len * c_out];
            conv_transpose_polyphase_parallel(
                &pool,
                &x,
                in_len,
                c_in,
                stride,
                &tap_packed,
                &bias,
                &mut y,
            );

            // Reference formula from codec.cu:68-79
            let half_s = stride / 2;
            for u in 0..out_len {
                let t = u + half_s;
                let j = t / stride;
                let r = t % stride;
                for o in 0..c_out {
                    let mut acc = bias[o] as f64;
                    if j > 0 {
                        for ci in 0..c_in {
                            acc += (x[(j - 1) * c_in + ci] as f64)
                                * (tap_rm[r + stride][o * c_in + ci] as f64);
                        }
                    }
                    if j < in_len {
                        for ci in 0..c_in {
                            acc += (x[j * c_in + ci] as f64) * (tap_rm[r][o * c_in + ci] as f64);
                        }
                    }
                    let diff = (y[u * c_out + o] as f64 - acc).abs();
                    assert!(
                        diff < 1e-4,
                        "convT s={stride} mismatch at u={u} o={o}: diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_vnni_g64_gemm_accuracy_and_unsigned_signed_order() {
        let pool = CpuPool::new(Some(4)).unwrap();
        // 1. Explicit unsigned(250) * signed(-3) = -3000 silicon operand-order check!
        #[cfg(target_arch = "x86_64")]
        if pool.topology.has_avxvnni {
            unsafe {
                use std::arch::x86_64::*;
                let a = _mm256_set1_epi8(250u8 as i8);
                let b = _mm256_set1_epi8(-3i8);
                let r = dpbusd_avxvnni(_mm256_setzero_si256(), a, b);
                let mut out = [0i32; 8];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, r);
                assert_eq!(out, [-3000i32; 8], "vpdpbusd operand order broken!");
            }
        }

        // 2. DiT-representative shapes including non-64-divisible K=3680 tail (57*64 + 32)
        for &(m, n, k) in &[(1, 128, 128), (5, 160, 1280), (13, 128, 3680), (125, 96, 1280)] {
            let x = lcg_vec(m * k, 500 + (m * 13 + n) as u64);
            let w = lcg_vec(n * k, 900 + (k * 7 + n) as u64);
            let pw = PackedMatrix::pack_vnni_g64_from_f32(&pool, &w, n, k);
            let mut y = vec![0.0f32; m * n];
            gemm_packed_parallel(&pool, &x, &pw, &mut y, m, Epilogue::None);

            let mut dot = 0.0f64;
            let mut ny = 0.0f64;
            let mut nr = 0.0f64;
            let mut err2 = 0.0f64;
            for r in 0..m {
                for c in 0..n {
                    let mut ref_v = 0.0f64;
                    for kk in 0..k {
                        ref_v += (x[r * k + kk] as f64) * (w[c * k + kk] as f64);
                    }
                    let got = y[r * n + c] as f64;
                    dot += got * ref_v;
                    ny += got * got;
                    nr += ref_v * ref_v;
                    let d = got - ref_v;
                    err2 += d * d;
                }
            }
            let cos = dot / (ny.sqrt() * nr.sqrt()).max(1e-18);
            let snr = 10.0 * (nr / err2.max(1e-18)).log10();
            assert!(
                cos > 0.9999 && snr > 40.0,
                "VnniG64 accuracy too low for ({m},{n},{k}): cos={cos:.6}, snr={snr:.2} dB"
            );
        }

        // 3. SwiGLU-like skewed outlier test (asymmetric heavy tail + channel spikes on K=3680):
        //    proves block-FWHT (H_64 + H_32 tail) + asymmetric u8 destroys outlier quantization noise!
        let (m, n, k) = (16usize, 128usize, 3680usize);
        let mut x = lcg_vec(m * k, 1337);
        for r in 0..m {
            for kk in 0..k {
                // Skew positive like SiLU + inject 20x channel outliers every 64 cols
                let v = x[r * k + kk];
                let silu = v / (1.0 + (-v).exp());
                x[r * k + kk] = if kk % 64 == 7 || kk == 3660 {
                    silu.abs() * 25.0 + 12.0
                } else {
                    silu + 0.4
                };
            }
        }
        let w = lcg_vec(n * k, 4242);
        let pw = PackedMatrix::pack_vnni_g64_from_f32(&pool, &w, n, k);
        let mut y = vec![0.0f32; m * n];
        gemm_packed_parallel(&pool, &x, &pw, &mut y, m, Epilogue::None);

        let mut nr = 0.0f64;
        let mut err2 = 0.0f64;
        for r in 0..m {
            for c in 0..n {
                let mut ref_v = 0.0f64;
                for kk in 0..k {
                    ref_v += (x[r * k + kk] as f64) * (w[c * k + kk] as f64);
                }
                let d = (y[r * n + c] as f64) - ref_v;
                nr += ref_v * ref_v;
                err2 += d * d;
            }
        }
        let snr_outlier = 10.0 * (nr / err2.max(1e-18)).log10();
        eprintln!("[VnniG64 FWHT+Asym SwiGLU-outlier K=3680] SNR = {snr_outlier:.2} dB");
        assert!(
            snr_outlier > 44.0,
            "VnniG64 FWHT+Asym outlier SNR too low: {snr_outlier:.2} dB"
        );
    }

    #[test]
    fn test_conv7_vnni_g64_g32_g16_accuracy_with_snake() {
        let pool = CpuPool::new(Some(4)).unwrap();
        for &(c_in, rot_len, g_len, dilation) in &[
            (192usize, 64usize, 64usize, 1usize),
            (192, 64, 192, 1),
            (96, 32, 32, 3),
            (96, 32, 96, 3),
            (48, 16, 16, 9),
        ] {
            let len = 97;
            let c_out = c_in;
            let x = lcg_vec(len * c_in, 700 + c_in as u64);
            // Non-uniform Snake1d alphas spanning [0.15, 5.0] to test channel range disparity!
            let alpha: Vec<f32> = (0..c_in)
                .map(|i| 0.15 + 4.85 * ((i * 37 % c_in) as f32 / c_in as f32))
                .collect();
            let w_rm = lcg_vec(c_out * 7 * c_in, 800 + c_in as u64);
            let bias = lcg_vec(c_out, 900 + c_in as u64);

            // FP32 reference: Snake1d -> Conv7 -> Bias
            let mut x_sn = vec![0.0f32; len * c_in];
            snake1d_parallel(&pool, &x, &alpha, &mut x_sn, len, false);
            let pw_f32 = PackedMatrix::pack_f32(&w_rm, c_out, 7 * c_in);
            let mut y_ref = vec![0.0f32; len * c_out];
            conv1d_k7_implicit_parallel(
                &pool,
                &x_sn,
                len,
                c_in,
                dilation,
                &pw_f32,
                &mut y_ref,
                Epilogue::Bias(&bias),
            );

            // VnniConv7 path: fused snake1d_to_vnni -> conv1d_k7_vnni_prequant -> Bias
            let pw_v = PackedMatrix::pack_conv7_vnni_from_f32(&pool, &w_rm, c_out, c_in, rot_len, g_len);
            let mut act = VnniActScratch::default();
            snake1d_to_vnni_parallel(&pool, &x, &alpha, len, rot_len, g_len, true, &mut act);
            let mut y_v = vec![0.0f32; len * c_out];
            conv1d_k7_vnni_prequant_parallel(
                &pool,
                &act,
                len,
                c_in,
                dilation,
                &pw_v,
                &mut y_v,
                Epilogue::Bias(&bias),
            );

            let mut nr = 0.0f64;
            let mut err2 = 0.0f64;
            for i in 0..y_ref.len() {
                let r = y_ref[i] as f64;
                let d = (y_v[i] as f64) - r;
                nr += r * r;
                err2 += d * d;
            }
            let snr = 10.0 * (nr / err2.max(1e-18)).log10();
            eprintln!("[VnniConv7 C={c_in} rot={rot_len} g={g_len} d={dilation}] SNR = {snr:.2} dB");
            assert!(snr > 43.0, "VnniConv7 C={c_in} rot={rot_len} g={g_len} SNR too low: {snr:.2} dB");
        }
    }

    #[test]
    fn test_fused_conv7_snake_conv1_res_f32_matches_unfused() {
        let pool = CpuPool::new(Some(4)).unwrap();
        for &(c, dilation) in &[(24usize, 1usize), (48, 3), (48, 9), (64, 9)] {
            let len = 185;
            let x_res = lcg_vec(len * c, 111 + c as u64);
            let x_sn = lcg_vec(len * c, 222 + dilation as u64);
            let w7_rm = lcg_vec(c * 7 * c, 333 + c as u64);
            let b7 = lcg_vec(c, 444);
            let alpha1: Vec<f32> = (0..c).map(|i| 0.25 + 3.5 * (i as f32 / c as f32)).collect();
            let w1_rm = lcg_vec(c * c, 555 + c as u64);
            let b1 = lcg_vec(c, 666);

            let pw7 = PackedMatrix::pack_f32(&w7_rm, c, 7 * c);
            let pw1 = PackedMatrix::pack_f32(&w1_rm, c, c);

            // Reference unfused path
            let mut sb = vec![0.0f32; len * c];
            conv1d_k7_implicit_parallel(
                &pool,
                &x_sn,
                len,
                c,
                dilation,
                &pw7,
                &mut sb,
                Epilogue::BiasSnake {
                    bias: &b7,
                    alpha: &alpha1,
                    fast_avx2: true,
                },
            );
            let mut y_ref = vec![0.0f32; len * c];
            gemm_packed_parallel(
                &pool,
                &sb,
                &pw1,
                &mut y_ref,
                len,
                Epilogue::BiasResidual {
                    bias: &b1,
                    residual: &x_res,
                    res_stride: c,
                },
            );

            // Fused L1d path
            let mut y_fused = vec![0.0f32; len * c];
            conv7_snake_conv1_res_f32_parallel(
                &pool,
                &x_sn,
                &x_res,
                len,
                c,
                dilation,
                &pw7,
                &b7,
                &alpha1,
                &pw1,
                &b1,
                &mut y_fused,
                true,
            );

            let mut max_abs = 0.0f32;
            for i in 0..y_ref.len() {
                max_abs = max_abs.max((y_ref[i] - y_fused[i]).abs());
            }
            eprintln!("[Fused s3 FP32 C={c} d={dilation}] max_abs vs unfused = {max_abs:.3e}");
            assert!(max_abs < 1e-5, "Fused s3 C={c} d={dilation} max_abs={max_abs}");
        }
    }

    #[test]
    fn test_gemm_rm_bf16_matches_packed() {
        let pool = CpuPool::new(Some(4)).unwrap();
        let (m, n, k) = (23usize, 192usize, 768usize);
        let x = lcg_vec(m * k, 707);
        let w = lcg_vec(n * k, 808);
        let w_bf: Vec<u16> = w.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let pw = PackedMatrix::pack_bf16_bits(&w_bf, n, k);
        let mut y_ref = vec![0.0f32; m * n];
        gemm_packed_parallel(&pool, &x, &pw, &mut y_ref, m, Epilogue::RoundBf16);
        let mut y_rm = vec![0.0f32; m * n];
        gemm_rm_bf16_parallel(&pool, &x, &w_bf, &mut y_rm, m, n, k, true);
        let mut max_abs = 0.0f32;
        for i in 0..y_ref.len() {
            max_abs = max_abs.max((y_ref[i] - y_rm[i]).abs());
        }
        eprintln!("[Direct RM BF16 GEMM 23x192x768] max_abs vs packed = {max_abs:.3e}");
        assert!(max_abs < 1e-4, "Direct RM BF16 GEMM max_abs={max_abs}");
    }
}
