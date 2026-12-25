//! Exact pure-Rust CPU math kernels for ModernBERT, LatentEncoder, DurationPredictor, and DiT.
//!
//! Precision contracts for CPU inference:
//! - `round_bf16` always uses IEEE round-to-nearest-even (`half::bf16::from_f32`).
//! - All norms, softmax, attention accumulation, and Euler flow updates accumulate in FP32.
//! - `philox_normal_f32` matches `crates/iro-cuda/kernels/elem_flow.cu:216-245` bit-for-bit.

use crate::pool::CpuPool;
use half::bf16;
use std::cell::RefCell;

struct AttnScratch {
    scores: Vec<f32>,
    kv_tile_k: Vec<f32>,
    kv_tile_v: Vec<f32>,
}

impl AttnScratch {
    const fn new() -> Self {
        Self {
            scores: Vec::new(),
            kv_tile_k: Vec::new(),
            kv_tile_v: Vec::new(),
        }
    }
}

thread_local! {
    static ATTN_SCRATCH: RefCell<AttnScratch> = const { RefCell::new(AttnScratch::new()) };
}

/// Fast accurate AVX2+FMA3 8-wide `expf(x)` (`max_rel_err < 3e-7` over `[-87, 88]`, returns `0.0` for `x <= -88.0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub(crate) unsafe fn expf_vec8_avx2(
    x: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x_hi = _mm256_set1_ps(88.37626_f32);
    let x_lo = _mm256_set1_ps(-87.33654_f32);
    let xc = _mm256_max_ps(_mm256_min_ps(x, x_hi), x_lo);

    // n = round(xc * log2(e))
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm256_mul_ps(xc, _mm256_set1_ps(1.4426950408889634_f32)),
    );
    // Cody-Waite 2-part range reduction: r = xc - n * LN2_HI - n * LN2_LO, r in [-ln2/2, ln2/2]
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375_f32), xc);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4_f32), r);

    // Degree-6 Taylor polynomial on [-0.3466, 0.3466]: |r|^7 / 7! < 1.2e-7
    let mut p = _mm256_fmadd_ps(_mm256_set1_ps(1.3888889e-3_f32), r, _mm256_set1_ps(8.333334e-3_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0_f32));

    let ni = _mm256_cvtps_epi32(n);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        ni,
        _mm256_set1_epi32(127),
    )));
    let res = _mm256_mul_ps(p, pow2n);
    // Flush underflows (x <= -88.0, including -inf) cleanly to +0.0
    let not_underflow = _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_set1_ps(-88.0_f32));
    _mm256_and_ps(res, not_underflow)
}

/// Exact IEEE round-to-nearest-even f32 -> bf16 -> f32 on 8 lanes (bit-exact with `half::bf16::from_f32` on finite values).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn round_bf16_vec8_avx2(
    v: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let bits = _mm256_castps_si256(v);
    let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
    let rounded = _mm256_and_si256(
        _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7FFF)), lsb),
        _mm256_set1_epi32(0xFFFF_0000u32 as i32),
    );
    _mm256_castsi256_ps(rounded)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub(crate) unsafe fn silu_vec8_avx2(
    x: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0_f32));
    let denom = _mm256_add_ps(_mm256_set1_ps(1.0_f32), expf_vec8_avx2(neg_x));
    _mm256_div_ps(x, denom)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn sigmoid_vec8_avx2(
    x: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0_f32));
    let denom = _mm256_add_ps(_mm256_set1_ps(1.0_f32), expf_vec8_avx2(neg_x));
    _mm256_div_ps(_mm256_set1_ps(1.0_f32), denom)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi128 = _mm256_extractf128_ps::<1>(v);
    let lo128 = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let sum1 = _mm_add_ss(sum2, _mm_movehl_ps(shuf, sum2));
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub(crate) unsafe fn sum_sq_row_avx2(x: *const f32, d: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 32 <= d {
        let v0 = _mm256_loadu_ps(x.add(j));
        let v1 = _mm256_loadu_ps(x.add(j + 8));
        let v2 = _mm256_loadu_ps(x.add(j + 16));
        let v3 = _mm256_loadu_ps(x.add(j + 24));
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
        a2 = _mm256_fmadd_ps(v2, v2, a2);
        a3 = _mm256_fmadd_ps(v3, v3, a3);
        j += 32;
    }
    while j + 8 <= d {
        let v0 = _mm256_loadu_ps(x.add(j));
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        j += 8;
    }
    let mut ss = hsum_avx2(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while j < d {
        let v = *x.add(j);
        ss = v.mul_add(v, ss);
        j += 1;
    }
    ss
}

#[inline(always)]
pub fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[inline]
pub fn round_bf16_slice(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = bf16::from_f32(*v).to_f32();
    }
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// High-accuracy `erf(x)` (`max_abs_err < 1.5e-7`, Abramowitz & Stegun 7.1.26 in f64).
#[inline(always)]
pub fn erf_f32(x: f32) -> f32 {
    let xd = x as f64;
    let sign = if xd < 0.0 { -1.0 } else { 1.0 };
    let ax = xd.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    (sign * y) as f32
}

#[inline(always)]
pub fn gelu_erf_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * 0.70710678f32))
}

/// Bit-exact replica of `elem_flow.cu:216-245` Philox4x32-10 + Box-Muller normal generator.
pub fn philox_normal_f32(n: usize, seed: u64, offset: u64) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    let blocks = n.div_ceil(4);
    for i in 0..blocks {
        let j = i * 4;
        let ctr = offset.wrapping_add(i as u64);
        let mut a = ctr as u32;
        let mut c = 0u32;
        let mut z = (ctr >> 32) as u32;
        let mut d = 0u32;
        let mut k = seed as u32;
        let mut l = (seed >> 32) as u32;

        for _ in 0..10 {
            let p1 = (0xd251_1f53u64).wrapping_mul(a as u64);
            let hi = (p1 >> 32) as u32;
            let lo = p1 as u32;
            let p2 = (0xcd9e_8d57u64).wrapping_mul(c as u64);
            let hi2 = (p2 >> 32) as u32;
            let lo2 = p2 as u32;
            a = hi2 ^ z ^ k;
            z = lo2;
            c = hi ^ d ^ l;
            d = lo;
            k = k.wrapping_add(0x9e37_79b9u32);
            l = l.wrapping_add(0xbb67_ae85u32);
        }

        let inv_2_32: f32 = 2.0f32.powi(-32);
        for r in 0..2 {
            let u0 = if r != 0 { c } else { a };
            let u1 = if r != 0 { d } else { z };
            let radius = (-2.0f32 * ((u0 as f32 + 0.5f32) * inv_2_32).ln()).sqrt();
            let angle = (u1 as f32 + 0.5f32) * inv_2_32 * 6.283_185_5f32;
            let (s, co) = angle.sin_cos();
            if j + 2 * r < n {
                y[j + 2 * r] = radius * co;
            }
            if j + 2 * r + 1 < n {
                y[j + 2 * r + 1] = radius * s;
            }
        }
    }
    y
}

/// Timestep sinusoidal embedding (`norm_mod.cu:46-50`):
/// First 256 dims = `cos`, last 256 dims = `sin`. Input `t` must ALREADY be rounded to BF16.
pub fn timestep_embedding_bf16(times: &[f32]) -> Vec<f32> {
    let steps = times.len();
    let mut out = vec![0.0f32; steps * 512];
    let log_10000 = 10000.0f32.ln();
    let freqs: Vec<f32> = (0..256)
        .map(|j| 1000.0f32 * (-log_10000 * (j as f32) / 256.0f32).exp())
        .collect();
    for (i, &t_raw) in times.iter().enumerate() {
        let t_bf = round_bf16(t_raw);
        let base = i * 512;
        for j in 0..256 {
            let a = t_bf * freqs[j];
            let (s, c) = a.sin_cos();
            out[base + j] = round_bf16(c);
            out[base + 256 + j] = round_bf16(s);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rmsnorm_row_bf16_avx2(
    xr: *const f32,
    wt: Option<*const f32>,
    yr: *mut f32,
    d: usize,
    inv_d: f32,
    eps: f32,
) {
    use std::arch::x86_64::*;
    let ss = sum_sq_row_avx2(xr, d);
    let inv = (ss * inv_d + eps).sqrt().recip();
    let v_inv = _mm256_set1_ps(inv);
    let mut j = 0usize;
    if let Some(wp) = wt {
        while j + 16 <= d {
            let y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr.add(j)), v_inv), _mm256_loadu_ps(wp.add(j)));
            let y1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr.add(j + 8)), v_inv), _mm256_loadu_ps(wp.add(j + 8)));
            _mm256_storeu_ps(yr.add(j), round_bf16_vec8_avx2(y0));
            _mm256_storeu_ps(yr.add(j + 8), round_bf16_vec8_avx2(y1));
            j += 16;
        }
        while j + 8 <= d {
            let y0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr.add(j)), v_inv), _mm256_loadu_ps(wp.add(j)));
            _mm256_storeu_ps(yr.add(j), round_bf16_vec8_avx2(y0));
            j += 8;
        }
        while j < d {
            *yr.add(j) = round_bf16(*xr.add(j) * inv * *wp.add(j));
            j += 1;
        }
    } else {
        while j + 16 <= d {
            let y0 = _mm256_mul_ps(_mm256_loadu_ps(xr.add(j)), v_inv);
            let y1 = _mm256_mul_ps(_mm256_loadu_ps(xr.add(j + 8)), v_inv);
            _mm256_storeu_ps(yr.add(j), round_bf16_vec8_avx2(y0));
            _mm256_storeu_ps(yr.add(j + 8), round_bf16_vec8_avx2(y1));
            j += 16;
        }
        while j + 8 <= d {
            let y0 = _mm256_mul_ps(_mm256_loadu_ps(xr.add(j)), v_inv);
            _mm256_storeu_ps(yr.add(j), round_bf16_vec8_avx2(y0));
            j += 8;
        }
        while j < d {
            *yr.add(j) = round_bf16(*xr.add(j) * inv);
            j += 1;
        }
    }
}

/// RMSNorm across `[rows, d]` with optional weight `[d]` -> RNE BF16 in `dst`.
pub fn rmsnorm_rows_bf16(
    x: &[f32],
    w: Option<&[f32]>,
    dst: &mut [f32],
    rows: usize,
    d: usize,
    eps: f32,
) {
    debug_assert_eq!(x.len(), rows * d);
    debug_assert_eq!(dst.len(), rows * d);
    let inv_d = 1.0 / d as f32;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        let wp = w.map(|s| s.as_ptr());
        for r in 0..rows {
            unsafe {
                rmsnorm_row_bf16_avx2(x.as_ptr().add(r * d), wp, dst.as_mut_ptr().add(r * d), d, inv_d, eps);
            }
        }
        return;
    }
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let yr = &mut dst[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for &v in xr {
            ss = v.mul_add(v, ss);
        }
        let inv = (ss * inv_d + eps).sqrt().recip();
        if let Some(wt) = w {
            for j in 0..d {
                yr[j] = round_bf16(xr[j] * inv * wt[j]);
            }
        } else {
            for j in 0..d {
                yr[j] = round_bf16(xr[j] * inv);
            }
        }
    }
}

/// Parallel RMSNorm across `[rows, d]` with optional weight `[d]` -> RNE BF16 in `dst`.
pub fn rmsnorm_rows_bf16_parallel(
    pool: &CpuPool,
    x: &[f32],
    w: Option<&[f32]>,
    dst: &mut [f32],
    rows: usize,
    d: usize,
    eps: f32,
) {
    if rows < 32 || pool.num_threads <= 1 {
        rmsnorm_rows_bf16(x, w, dst, rows, d, eps);
        return;
    }
    let chunk = (rows / (pool.num_threads * 2)).clamp(8, 32);
    let tasks = rows.div_ceil(chunk);
    let dst_ptr = dst.as_mut_ptr() as usize;
    let inv_d = 1.0 / d as f32;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    let wp_addr = w.map_or(0usize, |s| s.as_ptr() as usize);
    pool.parallel_tasks(tasks, |_wid, t| {
        let r0 = t * chunk;
        let r1 = (r0 + chunk).min(rows);
        let wp = (wp_addr != 0).then_some(wp_addr as *const f32);
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    rmsnorm_row_bf16_avx2(
                        x.as_ptr().add(r * d),
                        wp,
                        (dst_ptr as *mut f32).add(r * d),
                        d,
                        inv_d,
                        eps,
                    );
                }
                continue;
            }
            let _ = (has_avx2_fma, wp);
            let xr = &x[r * d..(r + 1) * d];
            let yr = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * d), d) };
            let mut ss = 0.0f32;
            for &v in xr {
                ss = v.mul_add(v, ss);
            }
            let inv = (ss * inv_d + eps).sqrt().recip();
            if let Some(wt) = w {
                for j in 0..d {
                    yr[j] = round_bf16(xr[j] * inv * wt[j]);
                }
            } else {
                for j in 0..d {
                    yr[j] = round_bf16(xr[j] * inv);
                }
            }
        }
    });
}

/// LayerNorm (no bias) across `[rows, d]` with weight `[d]` -> RNE BF16 in `dst`.
pub fn layernorm_rows_bf16(
    x: &[f32],
    w: &[f32],
    dst: &mut [f32],
    rows: usize,
    d: usize,
    eps: f32,
) {
    debug_assert_eq!(x.len(), rows * d);
    debug_assert_eq!(dst.len(), rows * d);
    let inv_d = 1.0 / d as f32;
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let yr = &mut dst[r * d..(r + 1) * d];
        let mut mean = 0.0f32;
        for &v in xr {
            mean += v;
        }
        mean *= inv_d;
        let mut ss = 0.0f32;
        for &v in xr {
            let a = v - mean;
            ss = a.mul_add(a, ss);
        }
        let inv = (ss * inv_d + eps).sqrt().recip();
        for j in 0..d {
            yr[j] = round_bf16((xr[j] - mean) * inv * w[j]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn lowrank_adaln_row_bf16_avx2(
    xr: *const f32,
    shift: *const f32,
    scale: *const f32,
    yr: *mut f32,
    d: usize,
    inv_d: f32,
    eps: f32,
) {
    use std::arch::x86_64::*;
    let ss = sum_sq_row_avx2(xr, d);
    let inv = (ss * inv_d + eps).sqrt().recip();
    let v_inv = _mm256_set1_ps(inv);
    let v_one = _mm256_set1_ps(1.0_f32);
    let mut j = 0usize;
    while j + 16 <= d {
        let x0 = _mm256_mul_ps(_mm256_loadu_ps(xr.add(j)), v_inv);
        let s0 = _mm256_add_ps(v_one, _mm256_loadu_ps(scale.add(j)));
        let y0 = _mm256_fmadd_ps(x0, s0, _mm256_loadu_ps(shift.add(j)));
        let x1 = _mm256_mul_ps(_mm256_loadu_ps(xr.add(j + 8)), v_inv);
        let s1 = _mm256_add_ps(v_one, _mm256_loadu_ps(scale.add(j + 8)));
        let y1 = _mm256_fmadd_ps(x1, s1, _mm256_loadu_ps(shift.add(j + 8)));
        _mm256_storeu_ps(yr.add(j), round_bf16_vec8_avx2(y0));
        _mm256_storeu_ps(yr.add(j + 8), round_bf16_vec8_avx2(y1));
        j += 16;
    }
    while j + 8 <= d {
        let x0 = _mm256_mul_ps(_mm256_loadu_ps(xr.add(j)), v_inv);
        let s0 = _mm256_add_ps(v_one, _mm256_loadu_ps(scale.add(j)));
        let y0 = _mm256_fmadd_ps(x0, s0, _mm256_loadu_ps(shift.add(j)));
        _mm256_storeu_ps(yr.add(j), round_bf16_vec8_avx2(y0));
        j += 8;
    }
    while j < d {
        *yr.add(j) = round_bf16((*xr.add(j) * inv) * (1.0 + *scale.add(j)) + *shift.add(j));
        j += 1;
    }
}

/// LowRankAdaLN modulation: `y[r, j] = R(rmsnorm(x[r])[j] * (1 + scale[j]) + shift[j])`.
pub fn lowrank_adaln_rows_bf16(
    x: &[f32],
    shift: &[f32],
    scale: &[f32],
    dst: &mut [f32],
    rows: usize,
    d: usize,
    eps: f32,
) {
    debug_assert_eq!(x.len(), rows * d);
    debug_assert_eq!(dst.len(), rows * d);
    let inv_d = 1.0 / d as f32;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        for r in 0..rows {
            unsafe {
                lowrank_adaln_row_bf16_avx2(
                    x.as_ptr().add(r * d),
                    shift.as_ptr(),
                    scale.as_ptr(),
                    dst.as_mut_ptr().add(r * d),
                    d,
                    inv_d,
                    eps,
                );
            }
        }
        return;
    }
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let yr = &mut dst[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for &v in xr {
            ss = v.mul_add(v, ss);
        }
        let inv = (ss * inv_d + eps).sqrt().recip();
        for j in 0..d {
            yr[j] = round_bf16((xr[j] * inv) * (1.0 + scale[j]) + shift[j]);
        }
    }
}

/// Parallel row-wise LowRankAdaLN (AVX2+FMA3 vectorized).
pub fn lowrank_adaln_rows_bf16_parallel(
    pool: &CpuPool,
    x: &[f32],
    shift: &[f32],
    scale: &[f32],
    dst: &mut [f32],
    rows: usize,
    d: usize,
    eps: f32,
) {
    if rows < 24 || pool.num_threads <= 1 {
        lowrank_adaln_rows_bf16(x, shift, scale, dst, rows, d, eps);
        return;
    }
    let chunk = (rows / (pool.num_threads * 2)).clamp(4, 16);
    let tasks = rows.div_ceil(chunk);
    let dst_ptr = dst.as_mut_ptr() as usize;
    let inv_d = 1.0 / d as f32;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    pool.parallel_tasks(tasks, |_wid, t| {
        let r0 = t * chunk;
        let r1 = (r0 + chunk).min(rows);
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    lowrank_adaln_row_bf16_avx2(
                        x.as_ptr().add(r * d),
                        shift.as_ptr(),
                        scale.as_ptr(),
                        (dst_ptr as *mut f32).add(r * d),
                        d,
                        inv_d,
                        eps,
                    );
                }
                continue;
            }
            let _ = has_avx2_fma;
            let xr = &x[r * d..(r + 1) * d];
            let yr = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * d), d) };
            let mut ss = 0.0f32;
            for &v in xr {
                ss = v.mul_add(v, ss);
            }
            let inv = (ss * inv_d + eps).sqrt().recip();
            for j in 0..d {
                yr[j] = round_bf16((xr[j] * inv) * (1.0 + scale[j]) + shift[j]);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gated_residual_row_bf16_avx2(
    xr: *mut f32,
    yr: *const f32,
    tg: *const f32,
    d: usize,
) {
    use std::arch::x86_64::*;
    let mut j = 0usize;
    while j + 16 <= d {
        let a0 = _mm256_fmadd_ps(_mm256_loadu_ps(tg.add(j)), _mm256_loadu_ps(yr.add(j)), _mm256_loadu_ps(xr.add(j)));
        let a1 = _mm256_fmadd_ps(_mm256_loadu_ps(tg.add(j + 8)), _mm256_loadu_ps(yr.add(j + 8)), _mm256_loadu_ps(xr.add(j + 8)));
        _mm256_storeu_ps(xr.add(j), round_bf16_vec8_avx2(a0));
        _mm256_storeu_ps(xr.add(j + 8), round_bf16_vec8_avx2(a1));
        j += 16;
    }
    while j + 8 <= d {
        let a0 = _mm256_fmadd_ps(_mm256_loadu_ps(tg.add(j)), _mm256_loadu_ps(yr.add(j)), _mm256_loadu_ps(xr.add(j)));
        _mm256_storeu_ps(xr.add(j), round_bf16_vec8_avx2(a0));
        j += 8;
    }
    while j < d {
        *xr.add(j) = round_bf16(*xr.add(j) + *tg.add(j) * *yr.add(j));
        j += 1;
    }
}

/// Gated residual in-place: `x[r, j] = R(x[r, j] + tanh(gate[j]) * y[r, j])`.
pub fn gated_residual_bf16(x: &mut [f32], y: &[f32], gate: &[f32], rows: usize, d: usize) {
    debug_assert_eq!(x.len(), rows * d);
    debug_assert_eq!(y.len(), rows * d);
    let mut tanh_g = vec![0.0f32; d];
    for j in 0..d {
        tanh_g[j] = gate[j].tanh();
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        for r in 0..rows {
            unsafe {
                gated_residual_row_bf16_avx2(
                    x.as_mut_ptr().add(r * d),
                    y.as_ptr().add(r * d),
                    tanh_g.as_ptr(),
                    d,
                );
            }
        }
        return;
    }
    for r in 0..rows {
        let xr = &mut x[r * d..(r + 1) * d];
        let yr = &y[r * d..(r + 1) * d];
        for j in 0..d {
            xr[j] = round_bf16(xr[j] + tanh_g[j] * yr[j]);
        }
    }
}

/// Parallel gated residual taking precomputed `tanh_gate` (AVX2+FMA3 vectorized, zero alloc).
pub fn gated_residual_precomputed_bf16_parallel(
    pool: &CpuPool,
    x: &mut [f32],
    y: &[f32],
    tanh_gate: &[f32],
    rows: usize,
    d: usize,
) {
    debug_assert_eq!(x.len(), rows * d);
    debug_assert_eq!(y.len(), rows * d);
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    if rows < 24 || pool.num_threads <= 1 {
        for r in 0..rows {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    gated_residual_row_bf16_avx2(
                        x.as_mut_ptr().add(r * d),
                        y.as_ptr().add(r * d),
                        tanh_gate.as_ptr(),
                        d,
                    );
                }
                continue;
            }
            let xr = &mut x[r * d..(r + 1) * d];
            let yr = &y[r * d..(r + 1) * d];
            for j in 0..d {
                xr[j] = round_bf16(xr[j] + tanh_gate[j] * yr[j]);
            }
        }
        return;
    }
    let chunk = (rows / (pool.num_threads * 2)).clamp(4, 16);
    let tasks = rows.div_ceil(chunk);
    let x_ptr = x.as_mut_ptr() as usize;
    pool.parallel_tasks(tasks, |_wid, t| {
        let r0 = t * chunk;
        let r1 = (r0 + chunk).min(rows);
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    gated_residual_row_bf16_avx2(
                        (x_ptr as *mut f32).add(r * d),
                        y.as_ptr().add(r * d),
                        tanh_gate.as_ptr(),
                        d,
                    );
                }
                continue;
            }
            let _ = has_avx2_fma;
            let xr = unsafe { std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(r * d), d) };
            let yr = &y[r * d..(r + 1) * d];
            for j in 0..d {
                xr[j] = round_bf16(xr[j] + tanh_gate[j] * yr[j]);
            }
        }
    });
}

/// Broadcast affine modulation in-place: `x[r, j] = R(x[r, j] * (1 + scale[j]) + shift[j])`.
pub fn affine_mod_bf16(x: &mut [f32], shift: &[f32], scale: &[f32], rows: usize, d: usize) {
    for r in 0..rows {
        let xr = &mut x[r * d..(r + 1) * d];
        for j in 0..d {
            xr[j] = round_bf16(xr[j] * (1.0 + scale[j]) + shift[j]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn swiglu_row_bf16_avx2(a: *const f32, b: *const f32, out: *mut f32, h: usize) {
    use std::arch::x86_64::*;
    let mut j = 0usize;
    while j + 16 <= h {
        let s0 = _mm256_mul_ps(silu_vec8_avx2(_mm256_loadu_ps(a.add(j))), _mm256_loadu_ps(b.add(j)));
        let s1 = _mm256_mul_ps(
            silu_vec8_avx2(_mm256_loadu_ps(a.add(j + 8))),
            _mm256_loadu_ps(b.add(j + 8)),
        );
        _mm256_storeu_ps(out.add(j), round_bf16_vec8_avx2(s0));
        _mm256_storeu_ps(out.add(j + 8), round_bf16_vec8_avx2(s1));
        j += 16;
    }
    while j + 8 <= h {
        let s0 = _mm256_mul_ps(silu_vec8_avx2(_mm256_loadu_ps(a.add(j))), _mm256_loadu_ps(b.add(j)));
        _mm256_storeu_ps(out.add(j), round_bf16_vec8_avx2(s0));
        j += 8;
    }
    while j < h {
        *out.add(j) = round_bf16(silu_f32(*a.add(j)) * *b.add(j));
        j += 1;
    }
}

/// SwiGLU merged: input `[rows, 2*h]` -> output `[rows, h]`, `R(silu(a) * b)`.
pub fn swiglu_merged_bf16(x: &[f32], dst: &mut [f32], rows: usize, h: usize) {
    debug_assert_eq!(x.len(), rows * 2 * h);
    debug_assert_eq!(dst.len(), rows * h);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        for r in 0..rows {
            unsafe {
                swiglu_row_bf16_avx2(
                    x.as_ptr().add(r * 2 * h),
                    x.as_ptr().add(r * 2 * h + h),
                    dst.as_mut_ptr().add(r * h),
                    h,
                );
            }
        }
        return;
    }
    for r in 0..rows {
        let a = &x[r * 2 * h..r * 2 * h + h];
        let b = &x[r * 2 * h + h..(r + 1) * 2 * h];
        let out = &mut dst[r * h..(r + 1) * h];
        for j in 0..h {
            out[j] = round_bf16(silu_f32(a[j]) * b[j]);
        }
    }
}

/// Parallel SwiGLU merged across rows (AVX2+FMA3 vectorized `silu_vec8_avx2`).
pub fn swiglu_merged_bf16_parallel(
    pool: &CpuPool,
    x: &[f32],
    dst: &mut [f32],
    rows: usize,
    h: usize,
) {
    if rows < 12 || pool.num_threads <= 1 {
        swiglu_merged_bf16(x, dst, rows, h);
        return;
    }
    let chunk = (rows / (pool.num_threads * 2)).clamp(2, 12);
    let tasks = rows.div_ceil(chunk);
    let dst_ptr = dst.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    pool.parallel_tasks(tasks, |_wid, t| {
        let r0 = t * chunk;
        let r1 = (r0 + chunk).min(rows);
        for r in r0..r1 {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                unsafe {
                    swiglu_row_bf16_avx2(
                        x.as_ptr().add(r * 2 * h),
                        x.as_ptr().add(r * 2 * h + h),
                        (dst_ptr as *mut f32).add(r * h),
                        h,
                    );
                }
                continue;
            }
            let _ = has_avx2_fma;
            let a = &x[r * 2 * h..r * 2 * h + h];
            let b = &x[r * 2 * h + h..(r + 1) * 2 * h];
            let out = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * h), h) };
            for j in 0..h {
                out[j] = round_bf16(silu_f32(a[j]) * b[j]);
            }
        }
    });
}

/// GeGLU merged for ModernBERT: input `[rows, 2*h]` -> output `[rows, h]`, `R(gelu_erf(a) * b)`.
pub fn geglu_merged_bf16(x: &[f32], dst: &mut [f32], rows: usize, h: usize) {
    debug_assert_eq!(x.len(), rows * 2 * h);
    debug_assert_eq!(dst.len(), rows * h);
    for r in 0..rows {
        let a = &x[r * 2 * h..r * 2 * h + h];
        let b = &x[r * 2 * h + h..(r + 1) * 2 * h];
        let out = &mut dst[r * h..(r + 1) * h];
        for j in 0..h {
            out[j] = round_bf16(gelu_erf_f32(a[j]) * b[j]);
        }
    }
}

/// Parallel GeGLU merged for ModernBERT (bit-exact `gelu_erf_f32`).
pub fn geglu_merged_bf16_parallel(
    pool: &CpuPool,
    x: &[f32],
    dst: &mut [f32],
    rows: usize,
    h: usize,
) {
    if rows < 6 || pool.num_threads <= 1 {
        geglu_merged_bf16(x, dst, rows, h);
        return;
    }
    let chunk = (rows / (pool.num_threads * 2)).clamp(1, 8);
    let tasks = rows.div_ceil(chunk);
    let dst_ptr = dst.as_mut_ptr() as usize;
    pool.parallel_tasks(tasks, |_wid, t| {
        let r0 = t * chunk;
        let r1 = (r0 + chunk).min(rows);
        for r in r0..r1 {
            let a = &x[r * 2 * h..r * 2 * h + h];
            let b = &x[r * 2 * h + h..(r + 1) * 2 * h];
            let out = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * h), h) };
            for j in 0..h {
                out[j] = round_bf16(gelu_erf_f32(a[j]) * b[j]);
            }
        }
    });
}

pub fn silu_bf16_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = round_bf16(silu_f32(*v));
    }
}

pub fn add_bf16_inplace(dst: &mut [f32], rhs: &[f32]) {
    debug_assert_eq!(dst.len(), rhs.len());
    for (a, &b) in dst.iter_mut().zip(rhs.iter()) {
        *a = round_bf16(*a + b);
    }
}

/// ModernBERT QKV split + split-half RoPE (`rope_pack.cu` mode=0, H=12, D=64).
/// Input `qkv`: `[S, 3 * 768]`, outputs `q, k, v`: head-major `[12, S, 64]`.
pub fn modernbert_rope_qkv_bf16(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    seq_len: usize,
    theta: f32,
) {
    let h = 12usize;
    let d = 64usize;
    let inv_freq: [f32; 32] = std::array::from_fn(|lane| theta.powf(-(lane as f32) / 32.0));

    for r in 0..seq_len {
        let mut cos_tab = [0.0f32; 32];
        let mut sin_tab = [0.0f32; 32];
        for lane in 0..32 {
            let (s, c) = ((r as f32) * inv_freq[lane]).sin_cos();
            sin_tab[lane] = s;
            cos_tab[lane] = c;
        }
        let in_row = r * 3 * h * d;
        for head in 0..h {
            let out_off = (head * seq_len + r) * d;
            let q_in = &qkv[in_row + head * d..in_row + (head + 1) * d];
            let k_in = &qkv[in_row + h * d + head * d..in_row + h * d + (head + 1) * d];
            let v_in = &qkv[in_row + 2 * h * d + head * d..in_row + 2 * h * d + (head + 1) * d];
            v[out_off..out_off + d].copy_from_slice(v_in);
            for lane in 0..32 {
                let c = cos_tab[lane];
                let s = sin_tab[lane];
                let qa = q_in[lane];
                let qz = q_in[lane + 32];
                q[out_off + lane] = round_bf16(qa * c - qz * s);
                q[out_off + lane + 32] = round_bf16(qz * c + qa * s);

                let ka = k_in[lane];
                let kz = k_in[lane + 32];
                k[out_off + lane] = round_bf16(ka * c - kz * s);
                k[out_off + lane + 32] = round_bf16(kz * c + ka * s);
            }
        }
    }
}

/// LatentEncoder QK-norm + interleaved RoPE (`rope_pack.cu` mode=1, H=12, D=64, all 12 heads).
/// Input `qkvg`: `[S, 4 * 768]`, outputs `q, k, v`: `[12, S, 64]`, `gate`: `[S, 768]`.
#[allow(clippy::too_many_arguments)]
pub fn encoder_qk_norm_rope_bf16(
    qkvg: &[f32],
    wq: &[f32], // [12 * 64]
    wk: &[f32], // [12 * 64]
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    gate: &mut [f32],
    seq_len: usize,
    eps: f32,
) {
    let h = 12usize;
    let d = 64usize;
    let inv_freq: [f32; 32] = std::array::from_fn(|lane| 10000.0f32.powf(-(lane as f32) / 32.0));

    for r in 0..seq_len {
        let mut cos_tab = [0.0f32; 32];
        let mut sin_tab = [0.0f32; 32];
        for lane in 0..32 {
            let (s, c) = ((r as f32) * inv_freq[lane]).sin_cos();
            sin_tab[lane] = s;
            cos_tab[lane] = c;
        }
        let in_row = r * 4 * h * d;
        gate[r * h * d..(r + 1) * h * d]
            .copy_from_slice(&qkvg[in_row + 3 * h * d..in_row + 4 * h * d]);
        for head in 0..h {
            let out_off = (head * seq_len + r) * d;
            let q_in = &qkvg[in_row + head * d..in_row + (head + 1) * d];
            let k_in = &qkvg[in_row + h * d + head * d..in_row + h * d + (head + 1) * d];
            let v_in = &qkvg[in_row + 2 * h * d + head * d..in_row + 2 * h * d + (head + 1) * d];
            v[out_off..out_off + d].copy_from_slice(v_in);

            let q_ss: f32 = q_in.iter().map(|&x| x * x).sum();
            let q_inv = (q_ss / 64.0 + eps).sqrt().recip();
            let k_ss: f32 = k_in.iter().map(|&x| x * x).sum();
            let k_inv = (k_ss / 64.0 + eps).sqrt().recip();
            let wqh = &wq[head * d..(head + 1) * d];
            let wkh = &wk[head * d..(head + 1) * d];

            for lane in 0..32 {
                let c = cos_tab[lane];
                let s = sin_tab[lane];
                let j0 = 2 * lane;
                let j1 = j0 + 1;
                let qa = round_bf16(q_in[j0] * q_inv * wqh[j0]);
                let qz = round_bf16(q_in[j1] * q_inv * wqh[j1]);
                q[out_off + j0] = round_bf16(qa * c - qz * s);
                q[out_off + j1] = round_bf16(qz * c + qa * s);

                let ka = round_bf16(k_in[j0] * k_inv * wkh[j0]);
                let kz = round_bf16(k_in[j1] * k_inv * wkh[j1]);
                k[out_off + j0] = round_bf16(ka * c - kz * s);
                k[out_off + j1] = round_bf16(kz * c + ka * s);
            }
        }
    }
}

/// Precompute DiT half-RoPE `(cos_tab, sin_tab)` `[t_frames * 32]` once per synthesis.
pub fn build_dit_rope_table(t_frames: usize, target_start: usize) -> (Vec<f32>, Vec<f32>) {
    let inv_freq: [f32; 32] = std::array::from_fn(|lane| 10000.0f32.powf(-(lane as f32) / 32.0));
    let mut cos_tab = vec![0.0f32; t_frames * 32];
    let mut sin_tab = vec![0.0f32; t_frames * 32];
    for r in 0..t_frames {
        let pos = (r + target_start) as f32;
        for lane in 0..32 {
            let (s, c) = (pos * inv_freq[lane]).sin_cos();
            sin_tab[r * 32 + lane] = s;
            cos_tab[r * 32 + lane] = c;
        }
    }
    (cos_tab, sin_tab)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn qk_norm64_bf16_avx2(inp: *const f32, wt: *const f32, out: *mut f32, eps: f32) {
    use std::arch::x86_64::*;
    let x0 = _mm256_loadu_ps(inp);
    let x1 = _mm256_loadu_ps(inp.add(8));
    let x2 = _mm256_loadu_ps(inp.add(16));
    let x3 = _mm256_loadu_ps(inp.add(24));
    let x4 = _mm256_loadu_ps(inp.add(32));
    let x5 = _mm256_loadu_ps(inp.add(40));
    let x6 = _mm256_loadu_ps(inp.add(48));
    let x7 = _mm256_loadu_ps(inp.add(56));
    let s0 = _mm256_fmadd_ps(x4, x4, _mm256_mul_ps(x0, x0));
    let s1 = _mm256_fmadd_ps(x5, x5, _mm256_mul_ps(x1, x1));
    let s2 = _mm256_fmadd_ps(x6, x6, _mm256_mul_ps(x2, x2));
    let s3 = _mm256_fmadd_ps(x7, x7, _mm256_mul_ps(x3, x3));
    let ss = hsum_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    let v_inv = _mm256_set1_ps((ss * (1.0 / 64.0) + eps).sqrt().recip());
    macro_rules! st_norm {
        ($xv:expr, $off:expr) => {{
            let y = _mm256_mul_ps(_mm256_mul_ps($xv, v_inv), _mm256_loadu_ps(wt.add($off)));
            _mm256_storeu_ps(out.add($off), round_bf16_vec8_avx2(y));
        }};
    }
    st_norm!(x0, 0);
    st_norm!(x1, 8);
    st_norm!(x2, 16);
    st_norm!(x3, 24);
    st_norm!(x4, 32);
    st_norm!(x5, 40);
    st_norm!(x6, 48);
    st_norm!(x7, 56);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn qk_norm64_rope_bf16_avx2(
    inp: *const f32,
    wt: *const f32,
    ct_dup: *const f32, // [64] pre-duplicated [c0,c0,c1,c1,...]
    st_dup: *const f32, // [64] pre-duplicated [s0,s0,s1,s1,...]
    out: *mut f32,
    eps: f32,
) {
    use std::arch::x86_64::*;
    let x0 = _mm256_loadu_ps(inp);
    let x1 = _mm256_loadu_ps(inp.add(8));
    let x2 = _mm256_loadu_ps(inp.add(16));
    let x3 = _mm256_loadu_ps(inp.add(24));
    let x4 = _mm256_loadu_ps(inp.add(32));
    let x5 = _mm256_loadu_ps(inp.add(40));
    let x6 = _mm256_loadu_ps(inp.add(48));
    let x7 = _mm256_loadu_ps(inp.add(56));
    let s0 = _mm256_fmadd_ps(x4, x4, _mm256_mul_ps(x0, x0));
    let s1 = _mm256_fmadd_ps(x5, x5, _mm256_mul_ps(x1, x1));
    let s2 = _mm256_fmadd_ps(x6, x6, _mm256_mul_ps(x2, x2));
    let s3 = _mm256_fmadd_ps(x7, x7, _mm256_mul_ps(x3, x3));
    let ss = hsum_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    let v_inv = _mm256_set1_ps((ss * (1.0 / 64.0) + eps).sqrt().recip());
    macro_rules! st_rot {
        ($xv:expr, $off:expr) => {{
            let y = round_bf16_vec8_avx2(_mm256_mul_ps(
                _mm256_mul_ps($xv, v_inv),
                _mm256_loadu_ps(wt.add($off)),
            ));
            let y_swap = _mm256_permute_ps::<0xB1>(y);
            let c = _mm256_loadu_ps(ct_dup.add($off));
            let s = _mm256_loadu_ps(st_dup.add($off));
            // addsub: even lanes = y*c - y_swap*s, odd lanes = y*c + y_swap*s
            let rot = _mm256_addsub_ps(_mm256_mul_ps(y, c), _mm256_mul_ps(y_swap, s));
            _mm256_storeu_ps(out.add($off), round_bf16_vec8_avx2(rot));
        }};
    }
    st_rot!(x0, 0);
    st_rot!(x1, 8);
    st_rot!(x2, 16);
    st_rot!(x3, 24);
    st_rot!(x4, 32);
    st_rot!(x5, 40);
    st_rot!(x6, 48);
    st_rot!(x7, 56);
}

/// Parallel DiT QK-norm + half-RoPE using precomputed `(cos_tab, sin_tab)` (`[t_frames * 32]`).
#[allow(clippy::too_many_arguments)]
pub fn dit_qk_norm_half_rope_bf16_parallel(
    pool: &CpuPool,
    qkvg: &[f32],
    wq: &[f32], // [20 * 64]
    wk: &[f32], // [20 * 64]
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    gate: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    branches: usize,
    t_frames: usize,
    eps: f32,
) {
    let h = 20usize;
    let d = 64usize;
    let hd = h * d; // 1280
    let total_rows = branches * t_frames;
    let q_ptr = q.as_mut_ptr() as usize;
    let k_ptr = k.as_mut_ptr() as usize;
    let v_ptr = v.as_mut_ptr() as usize;
    let g_ptr = gate.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;

    let run_range = |r0: usize, r1: usize| {
        let mut ct_dup = [0.0f32; 64];
        let mut st_dup = [0.0f32; 64];
        for row in r0..r1 {
            let b = row / t_frames;
            let r = row % t_frames;
            let in_row = row * 4 * hd;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    qkvg.as_ptr().add(in_row + 3 * hd),
                    (g_ptr as *mut f32).add(row * hd),
                    hd,
                );
            }
            let ct = &cos_tab[r * 32..(r + 1) * 32];
            let st = &sin_tab[r * 32..(r + 1) * 32];
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma {
                for lane in 0..32 {
                    ct_dup[2 * lane] = ct[lane];
                    ct_dup[2 * lane + 1] = ct[lane];
                    st_dup[2 * lane] = st[lane];
                    st_dup[2 * lane + 1] = st[lane];
                }
                for head in 0..h {
                    let out_off = ((b * h + head) * t_frames + r) * d;
                    unsafe {
                        let qp_in = qkvg.as_ptr().add(in_row + head * d);
                        let kp_in = qkvg.as_ptr().add(in_row + hd + head * d);
                        let vp_in = qkvg.as_ptr().add(in_row + 2 * hd + head * d);
                        let qp_out = (q_ptr as *mut f32).add(out_off);
                        let kp_out = (k_ptr as *mut f32).add(out_off);
                        let vp_out = (v_ptr as *mut f32).add(out_off);
                        std::ptr::copy_nonoverlapping(vp_in, vp_out, d);
                        let wqh = wq.as_ptr().add(head * d);
                        let wkh = wk.as_ptr().add(head * d);
                        if head < 10 {
                            qk_norm64_rope_bf16_avx2(qp_in, wqh, ct_dup.as_ptr(), st_dup.as_ptr(), qp_out, eps);
                            qk_norm64_rope_bf16_avx2(kp_in, wkh, ct_dup.as_ptr(), st_dup.as_ptr(), kp_out, eps);
                        } else {
                            qk_norm64_bf16_avx2(qp_in, wqh, qp_out, eps);
                            qk_norm64_bf16_avx2(kp_in, wkh, kp_out, eps);
                        }
                    }
                }
                continue;
            }
            let _ = (has_avx2_fma, &mut ct_dup, &mut st_dup);
            for head in 0..h {
                let out_off = ((b * h + head) * t_frames + r) * d;
                let q_in = &qkvg[in_row + head * d..in_row + (head + 1) * d];
                let k_in = &qkvg[in_row + hd + head * d..in_row + hd + (head + 1) * d];
                let v_in = &qkvg[in_row + 2 * hd + head * d..in_row + 2 * hd + (head + 1) * d];
                let q_out = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(out_off), d) };
                let k_out = unsafe { std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(out_off), d) };
                let v_out = unsafe { std::slice::from_raw_parts_mut((v_ptr as *mut f32).add(out_off), d) };
                v_out.copy_from_slice(v_in);

                let q_ss: f32 = q_in.iter().map(|&x| x * x).sum();
                let q_inv = (q_ss / 64.0 + eps).sqrt().recip();
                let k_ss: f32 = k_in.iter().map(|&x| x * x).sum();
                let k_inv = (k_ss / 64.0 + eps).sqrt().recip();
                let wqh = &wq[head * d..(head + 1) * d];
                let wkh = &wk[head * d..(head + 1) * d];

                if head < 10 {
                    for lane in 0..32 {
                        let c = ct[lane];
                        let s = st[lane];
                        let j0 = 2 * lane;
                        let j1 = j0 + 1;
                        let qa = round_bf16(q_in[j0] * q_inv * wqh[j0]);
                        let qz = round_bf16(q_in[j1] * q_inv * wqh[j1]);
                        q_out[j0] = round_bf16(qa * c - qz * s);
                        q_out[j1] = round_bf16(qz * c + qa * s);

                        let ka = round_bf16(k_in[j0] * k_inv * wkh[j0]);
                        let kz = round_bf16(k_in[j1] * k_inv * wkh[j1]);
                        k_out[j0] = round_bf16(ka * c - kz * s);
                        k_out[j1] = round_bf16(kz * c + ka * s);
                    }
                } else {
                    for j in 0..d {
                        q_out[j] = round_bf16(q_in[j] * q_inv * wqh[j]);
                        k_out[j] = round_bf16(k_in[j] * k_inv * wkh[j]);
                    }
                }
            }
        }
    };

    if total_rows < 24 || pool.num_threads <= 1 {
        run_range(0, total_rows);
    } else {
        let chunk = (total_rows / (pool.num_threads * 2)).clamp(4, 16);
        let tasks = total_rows.div_ceil(chunk);
        pool.parallel_tasks(tasks, |_wid, t| {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(total_rows);
            run_range(r0, r1);
        });
    }
}

/// DiT QK-norm + half-RoPE (`rope_pack.cu` mode=2, H=20, D=64, rotate heads `0..10` only!).
/// Input `qkvg`: `[branches * T, 5120]`.
/// Outputs `q, k, v`: `[branches, 20, T, 64]`, `gate`: `[branches * T, 1280]`.
#[allow(clippy::too_many_arguments)]
pub fn dit_qk_norm_half_rope_bf16(
    qkvg: &[f32],
    wq: &[f32], // [20 * 64]
    wk: &[f32], // [20 * 64]
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    gate: &mut [f32],
    branches: usize,
    t_frames: usize,
    target_start: usize,
    eps: f32,
) {
    let h = 20usize;
    let d = 64usize;
    let hd = h * d; // 1280
    let (cos_tab, sin_tab) = build_dit_rope_table(t_frames, target_start);

    for b in 0..branches {
        for r in 0..t_frames {
            let row = b * t_frames + r;
            let in_row = row * 4 * hd;
            gate[row * hd..(row + 1) * hd]
                .copy_from_slice(&qkvg[in_row + 3 * hd..in_row + 4 * hd]);
            let ct = &cos_tab[r * 32..(r + 1) * 32];
            let st = &sin_tab[r * 32..(r + 1) * 32];
            for head in 0..h {
                let out_off = ((b * h + head) * t_frames + r) * d;
                let q_in = &qkvg[in_row + head * d..in_row + (head + 1) * d];
                let k_in = &qkvg[in_row + hd + head * d..in_row + hd + (head + 1) * d];
                let v_in = &qkvg[in_row + 2 * hd + head * d..in_row + 2 * hd + (head + 1) * d];
                v[out_off..out_off + d].copy_from_slice(v_in);

                let q_ss: f32 = q_in.iter().map(|&x| x * x).sum();
                let q_inv = (q_ss / 64.0 + eps).sqrt().recip();
                let k_ss: f32 = k_in.iter().map(|&x| x * x).sum();
                let k_inv = (k_ss / 64.0 + eps).sqrt().recip();
                let wqh = &wq[head * d..(head + 1) * d];
                let wkh = &wk[head * d..(head + 1) * d];

                if head < 10 {
                    for lane in 0..32 {
                        let c = ct[lane];
                        let s = st[lane];
                        let j0 = 2 * lane;
                        let j1 = j0 + 1;
                        let qa = round_bf16(q_in[j0] * q_inv * wqh[j0]);
                        let qz = round_bf16(q_in[j1] * q_inv * wqh[j1]);
                        q[out_off + j0] = round_bf16(qa * c - qz * s);
                        q[out_off + j1] = round_bf16(qz * c + qa * s);

                        let ka = round_bf16(k_in[j0] * k_inv * wkh[j0]);
                        let kz = round_bf16(k_in[j1] * k_inv * wkh[j1]);
                        k[out_off + j0] = round_bf16(ka * c - kz * s);
                        k[out_off + j1] = round_bf16(kz * c + ka * s);
                    }
                } else {
                    for j in 0..d {
                        q[out_off + j] = round_bf16(q_in[j] * q_inv * wqh[j]);
                        k[out_off + j] = round_bf16(k_in[j] * k_inv * wkh[j]);
                    }
                }
            }
        }
    }
}

/// Context KV pack (`rope_pack.cu` mode=3, H=20, D=64):
/// Applies `k_norm` -> RNE -> (if `is_prefix && head < 10`, RoPE at `pos = 4 * r`), packs to `[20, len, 64]` BF16 bits!
pub fn context_kv_pack_bf16_bits(
    k_raw: &[f32], // [len, 1280]
    v_raw: &[f32], // [len, 1280]
    wk: &[f32],    // [20 * 64]
    len: usize,
    is_prefix: bool,
    eps: f32,
) -> (Vec<u16>, Vec<u16>) {
    let h = 20usize;
    let d = 64usize;
    let mut k_out = vec![0u16; h * len * d];
    let mut v_out = vec![0u16; h * len * d];
    let inv_freq: [f32; 32] = std::array::from_fn(|lane| 10000.0f32.powf(-(lane as f32) / 32.0));

    for r in 0..len {
        let mut ct = [1.0f32; 32];
        let mut st = [0.0f32; 32];
        if is_prefix {
            let pos = (4 * r) as f32;
            for lane in 0..32 {
                let (s, c) = (pos * inv_freq[lane]).sin_cos();
                st[lane] = s;
                ct[lane] = c;
            }
        }
        for head in 0..h {
            let out_off = (head * len + r) * d;
            let k_in = &k_raw[r * h * d + head * d..r * h * d + (head + 1) * d];
            let v_in = &v_raw[r * h * d + head * d..r * h * d + (head + 1) * d];
            for j in 0..d {
                v_out[out_off + j] = bf16::from_f32(v_in[j]).to_bits();
            }
            let k_ss: f32 = k_in.iter().map(|&x| x * x).sum();
            let k_inv = (k_ss / 64.0 + eps).sqrt().recip();
            let wkh = &wk[head * d..(head + 1) * d];
            if is_prefix && head < 10 {
                for lane in 0..32 {
                    let c = ct[lane];
                    let s = st[lane];
                    let j0 = 2 * lane;
                    let j1 = j0 + 1;
                    let ka = round_bf16(k_in[j0] * k_inv * wkh[j0]);
                    let kz = round_bf16(k_in[j1] * k_inv * wkh[j1]);
                    k_out[out_off + j0] = bf16::from_f32(ka * c - kz * s).to_bits();
                    k_out[out_off + j1] = bf16::from_f32(kz * c + ka * s).to_bits();
                }
            } else {
                for j in 0..d {
                    k_out[out_off + j] = bf16::from_f32(k_in[j] * k_inv * wkh[j]).to_bits();
                }
            }
        }
    }
    (k_out, v_out)
}

// ============================================================================
// AVX2 + FMA3 Multi-Span Flash-Style Attention (D = 64)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot64_f32_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(a.add(8)), _mm256_loadu_ps(b.add(8)));
    let mut acc2 = _mm256_mul_ps(_mm256_loadu_ps(a.add(16)), _mm256_loadu_ps(b.add(16)));
    let mut acc3 = _mm256_mul_ps(_mm256_loadu_ps(a.add(24)), _mm256_loadu_ps(b.add(24)));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(32)), _mm256_loadu_ps(b.add(32)), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(40)), _mm256_loadu_ps(b.add(40)), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(48)), _mm256_loadu_ps(b.add(48)), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(56)), _mm256_loadu_ps(b.add(56)), acc3);
    let s01 = _mm256_add_ps(acc0, acc1);
    let s23 = _mm256_add_ps(acc2, acc3);
    let sum8 = _mm256_add_ps(s01, s23);
    let hi128 = _mm256_extractf128_ps::<1>(sum8);
    let lo128 = _mm256_castps256_ps128(sum8);
    let sum4 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let sum1 = _mm_add_ss(sum2, _mm_movehl_ps(shuf, sum2));
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot64_f32_bf16_avx2(a: *const f32, b_bf16: *const u16) -> f32 {
    use std::arch::x86_64::*;
    macro_rules! load_bf8 {
        ($off:expr) => {
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(b_bf16.add($off) as *const __m128i),
            )))
        };
    }
    let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(a), load_bf8!(0));
    let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(a.add(8)), load_bf8!(8));
    let mut acc2 = _mm256_mul_ps(_mm256_loadu_ps(a.add(16)), load_bf8!(16));
    let mut acc3 = _mm256_mul_ps(_mm256_loadu_ps(a.add(24)), load_bf8!(24));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(32)), load_bf8!(32), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(40)), load_bf8!(40), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(48)), load_bf8!(48), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(56)), load_bf8!(56), acc3);
    let s01 = _mm256_add_ps(acc0, acc1);
    let s23 = _mm256_add_ps(acc2, acc3);
    let sum8 = _mm256_add_ps(s01, s23);
    let hi128 = _mm256_extractf128_ps::<1>(sum8);
    let lo128 = _mm256_castps256_ps128(sum8);
    let sum4 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let sum1 = _mm_add_ss(sum2, _mm_movehl_ps(shuf, sum2));
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn axpy64_f32_avx2(out: *mut f32, p: f32, v: *const f32) {
    use std::arch::x86_64::*;
    let pv = _mm256_set1_ps(p);
    for off in (0..64).step_by(8) {
        let o = _mm256_loadu_ps(out.add(off));
        let vv = _mm256_loadu_ps(v.add(off));
        _mm256_storeu_ps(out.add(off), _mm256_fmadd_ps(pv, vv, o));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn axpy64_bf16_avx2(out: *mut f32, p: f32, v_bf16: *const u16) {
    use std::arch::x86_64::*;
    let pv = _mm256_set1_ps(p);
    for off in (0..64).step_by(8) {
        let o = _mm256_loadu_ps(out.add(off));
        let vv = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(v_bf16.add(off) as *const __m128i),
        )));
        _mm256_storeu_ps(out.add(off), _mm256_fmadd_ps(pv, vv, o));
    }
}

#[inline]
fn dot64_f32(a: &[f32], b: &[f32], has_avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma {
        return unsafe { dot64_f32_avx2(a.as_ptr(), b.as_ptr()) };
    }
    let _ = has_avx2_fma;
    let mut s = 0.0f32;
    for i in 0..64 {
        s = a[i].mul_add(b[i], s);
    }
    s
}

#[inline]
fn dot64_bf16(a: &[f32], b: &[u16], has_avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma {
        return unsafe { dot64_f32_bf16_avx2(a.as_ptr(), b.as_ptr()) };
    }
    let _ = has_avx2_fma;
    let mut s = 0.0f32;
    for i in 0..64 {
        s = a[i].mul_add(bf16::from_bits(b[i]).to_f32(), s);
    }
    s
}

#[inline]
fn axpy64_f32(out: &mut [f32; 64], p: f32, v: &[f32], has_avx2_fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma {
        unsafe { axpy64_f32_avx2(out.as_mut_ptr(), p, v.as_ptr()) };
        return;
    }
    let _ = has_avx2_fma;
    for i in 0..64 {
        out[i] = p.mul_add(v[i], out[i]);
    }
}

#[inline]
fn axpy64_bf16(out: &mut [f32; 64], p: f32, v: &[u16], has_avx2_fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma {
        unsafe { axpy64_bf16_avx2(out.as_mut_ptr(), p, v.as_ptr()) };
        return;
    }
    let _ = has_avx2_fma;
    for i in 0..64 {
        out[i] = p.mul_add(bf16::from_bits(v[i]).to_f32(), out[i]);
    }
}

/// Extra context KV span stored as head-major `[H, len, 64]` compact BF16 bits.
#[derive(Clone, Copy)]
pub struct CpuKvSpan<'a> {
    pub k_bf16: &'a [u16],
    pub v_bf16: &'a [u16],
    pub len: usize,
}

const ATTN_KV_TILE: usize = 32;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_bf16_rows64_avx2(src: *const u16, dst: *mut f32, rows: usize) {
    use std::arch::x86_64::*;
    let total = rows * 64;
    let mut i = 0usize;
    while i + 16 <= total {
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(src.add(i) as *const __m128i),
        )));
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(src.add(i + 8) as *const __m128i),
        )));
        _mm256_storeu_ps(dst.add(i), f0);
        _mm256_storeu_ps(dst.add(i + 8), f1);
        i += 16;
    }
}

/// Process a `[kv_len <= 32, 64]` L1-hot FP32 `(K, V)` tile against `q_len <= 16` queries
/// using 4-Query register-blocked dots + AVX2 8-wide `expf` softmax + 4Q×16d register-blocked AXPY!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn attend_kv_tile_f32_avx2(
    q_base: *const f32,
    q_len: usize,
    k_tile: *const f32,
    v_tile: *const f32,
    kv_len: usize,
    m_vals: &mut [f32; 16],
    l_vals: &mut [f32; 16],
    o_accs: &mut [[f32; 64]; 16],
) {
    use std::arch::x86_64::*;
    let scale4 = _mm_set1_ps(0.125_f32);
    let mut qb = 0usize;

    // 4-Query blocked path (shares every K[j] and V[j] load across 4 queries simultaneously!)
    while qb + 4 <= q_len {
        let qp0 = q_base.add(qb * 64);
        let qp1 = q_base.add((qb + 1) * 64);
        let qp2 = q_base.add((qb + 2) * 64);
        let qp3 = q_base.add((qb + 3) * 64);

        let mut sc = [[0.0f32; ATTN_KV_TILE]; 4];
        let mut seg_m4 = _mm_set1_ps(f32::NEG_INFINITY);

        for j in 0..kv_len {
            let kj = k_tile.add(j * 64);
            let mut d0 = _mm256_setzero_ps();
            let mut d1 = _mm256_setzero_ps();
            let mut d2 = _mm256_setzero_ps();
            let mut d3 = _mm256_setzero_ps();
            for off in (0..64).step_by(8) {
                let kv = _mm256_loadu_ps(kj.add(off));
                d0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(off)), kv, d0);
                d1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(off)), kv, d1);
                d2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2.add(off)), kv, d2);
                d3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3.add(off)), kv, d3);
            }
            let h01 = _mm256_hadd_ps(d0, d1);
            let h23 = _mm256_hadd_ps(d2, d3);
            let h0123 = _mm256_hadd_ps(h01, h23);
            let sum4 = _mm_add_ps(
                _mm256_castps256_ps128(h0123),
                _mm256_extractf128_ps::<1>(h0123),
            );
            let s4 = _mm_mul_ps(sum4, scale4);
            seg_m4 = _mm_max_ps(seg_m4, s4);
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), s4);
            sc[0][j] = tmp[0];
            sc[1][j] = tmp[1];
            sc[2][j] = tmp[2];
            sc[3][j] = tmp[3];
        }

        let mut seg_m = [0.0f32; 4];
        _mm_storeu_ps(seg_m.as_mut_ptr(), seg_m4);
        let mut probs = [[0.0f32; ATTN_KV_TILE]; 4];

        for qi in 0..4 {
            let gq = qb + qi;
            let old_m = m_vals[gq];
            let new_m = old_m.max(seg_m[qi]);
            if old_m != f32::NEG_INFINITY && new_m != old_m {
                let alpha = (old_m - new_m).exp();
                l_vals[gq] *= alpha;
                let va = _mm256_set1_ps(alpha);
                let op = o_accs[gq].as_mut_ptr();
                for off in (0..64).step_by(8) {
                    _mm256_storeu_ps(op.add(off), _mm256_mul_ps(_mm256_loadu_ps(op.add(off)), va));
                }
            }
            m_vals[gq] = new_m;

            let vm = _mm256_set1_ps(new_m);
            let mut l_vec = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 8 <= kv_len {
                let sv = _mm256_sub_ps(_mm256_loadu_ps(sc[qi].as_ptr().add(j)), vm);
                let pv = expf_vec8_avx2(sv);
                _mm256_storeu_ps(probs[qi].as_mut_ptr().add(j), pv);
                l_vec = _mm256_add_ps(l_vec, pv);
                j += 8;
            }
            let mut l_add = hsum_avx2(l_vec);
            if j < kv_len {
                let mut rem_buf = [-100.0f32; 8];
                let rem = kv_len - j;
                for r in 0..rem {
                    rem_buf[r] = sc[qi][j + r] - new_m;
                }
                let pv = expf_vec8_avx2(_mm256_loadu_ps(rem_buf.as_ptr()));
                let mut p_tmp = [0.0f32; 8];
                _mm256_storeu_ps(p_tmp.as_mut_ptr(), pv);
                for r in 0..rem {
                    probs[qi][j + r] = p_tmp[r];
                    l_add += p_tmp[r];
                }
            }
            l_vals[gq] += l_add;
        }

        // Register-blocked 4Q x 16d AXPY: keep 8 YMM accumulators in registers across ALL j!
        let op0 = o_accs[qb].as_mut_ptr();
        let op1 = o_accs[qb + 1].as_mut_ptr();
        let op2 = o_accs[qb + 2].as_mut_ptr();
        let op3 = o_accs[qb + 3].as_mut_ptr();
        for c in (0..64).step_by(16) {
            let mut o0a = _mm256_loadu_ps(op0.add(c));
            let mut o0b = _mm256_loadu_ps(op0.add(c + 8));
            let mut o1a = _mm256_loadu_ps(op1.add(c));
            let mut o1b = _mm256_loadu_ps(op1.add(c + 8));
            let mut o2a = _mm256_loadu_ps(op2.add(c));
            let mut o2b = _mm256_loadu_ps(op2.add(c + 8));
            let mut o3a = _mm256_loadu_ps(op3.add(c));
            let mut o3b = _mm256_loadu_ps(op3.add(c + 8));
            for j in 0..kv_len {
                let vj = v_tile.add(j * 64 + c);
                let va = _mm256_loadu_ps(vj);
                let vb = _mm256_loadu_ps(vj.add(8));
                let p0 = _mm256_set1_ps(probs[0][j]);
                o0a = _mm256_fmadd_ps(p0, va, o0a);
                o0b = _mm256_fmadd_ps(p0, vb, o0b);
                let p1 = _mm256_set1_ps(probs[1][j]);
                o1a = _mm256_fmadd_ps(p1, va, o1a);
                o1b = _mm256_fmadd_ps(p1, vb, o1b);
                let p2 = _mm256_set1_ps(probs[2][j]);
                o2a = _mm256_fmadd_ps(p2, va, o2a);
                o2b = _mm256_fmadd_ps(p2, vb, o2b);
                let p3 = _mm256_set1_ps(probs[3][j]);
                o3a = _mm256_fmadd_ps(p3, va, o3a);
                o3b = _mm256_fmadd_ps(p3, vb, o3b);
            }
            _mm256_storeu_ps(op0.add(c), o0a);
            _mm256_storeu_ps(op0.add(c + 8), o0b);
            _mm256_storeu_ps(op1.add(c), o1a);
            _mm256_storeu_ps(op1.add(c + 8), o1b);
            _mm256_storeu_ps(op2.add(c), o2a);
            _mm256_storeu_ps(op2.add(c + 8), o2b);
            _mm256_storeu_ps(op3.add(c), o3a);
            _mm256_storeu_ps(op3.add(c + 8), o3b);
        }
        qb += 4;
    }

    // Remainder 1..3 queries (still AVX2 vectorized expf + register-blocked AXPY)
    while qb < q_len {
        let qp = q_base.add(qb * 64);
        let mut sc = [0.0f32; ATTN_KV_TILE];
        let mut seg_m = f32::NEG_INFINITY;
        for j in 0..kv_len {
            let s = dot64_f32_avx2(qp, k_tile.add(j * 64)) * 0.125;
            sc[j] = s;
            if s > seg_m {
                seg_m = s;
            }
        }
        let old_m = m_vals[qb];
        let new_m = old_m.max(seg_m);
        if old_m != f32::NEG_INFINITY && new_m != old_m {
            let alpha = (old_m - new_m).exp();
            l_vals[qb] *= alpha;
            let va = _mm256_set1_ps(alpha);
            let op = o_accs[qb].as_mut_ptr();
            for off in (0..64).step_by(8) {
                _mm256_storeu_ps(op.add(off), _mm256_mul_ps(_mm256_loadu_ps(op.add(off)), va));
            }
        }
        m_vals[qb] = new_m;

        let mut probs = [0.0f32; ATTN_KV_TILE];
        let vm = _mm256_set1_ps(new_m);
        let mut l_vec = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 8 <= kv_len {
            let pv = expf_vec8_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc.as_ptr().add(j)), vm));
            _mm256_storeu_ps(probs.as_mut_ptr().add(j), pv);
            l_vec = _mm256_add_ps(l_vec, pv);
            j += 8;
        }
        let mut l_add = hsum_avx2(l_vec);
        if j < kv_len {
            let mut rem_buf = [-100.0f32; 8];
            let rem = kv_len - j;
            for r in 0..rem {
                rem_buf[r] = sc[j + r] - new_m;
            }
            let pv = expf_vec8_avx2(_mm256_loadu_ps(rem_buf.as_ptr()));
            let mut p_tmp = [0.0f32; 8];
            _mm256_storeu_ps(p_tmp.as_mut_ptr(), pv);
            for r in 0..rem {
                probs[j + r] = p_tmp[r];
                l_add += p_tmp[r];
            }
        }
        l_vals[qb] += l_add;

        let op = o_accs[qb].as_mut_ptr();
        let mut o0 = _mm256_loadu_ps(op);
        let mut o1 = _mm256_loadu_ps(op.add(8));
        let mut o2 = _mm256_loadu_ps(op.add(16));
        let mut o3 = _mm256_loadu_ps(op.add(24));
        let mut o4 = _mm256_loadu_ps(op.add(32));
        let mut o5 = _mm256_loadu_ps(op.add(40));
        let mut o6 = _mm256_loadu_ps(op.add(48));
        let mut o7 = _mm256_loadu_ps(op.add(56));
        for j in 0..kv_len {
            let pv = _mm256_set1_ps(probs[j]);
            let vj = v_tile.add(j * 64);
            o0 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj), o0);
            o1 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(8)), o1);
            o2 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(16)), o2);
            o3 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(24)), o3);
            o4 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(32)), o4);
            o5 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(40)), o5);
            o6 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(48)), o6);
            o7 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vj.add(56)), o7);
        }
        _mm256_storeu_ps(op, o0);
        _mm256_storeu_ps(op.add(8), o1);
        _mm256_storeu_ps(op.add(16), o2);
        _mm256_storeu_ps(op.add(24), o3);
        _mm256_storeu_ps(op.add(32), o4);
        _mm256_storeu_ps(op.add(40), o5);
        _mm256_storeu_ps(op.add(48), o6);
        _mm256_storeu_ps(op.add(56), o7);
        qb += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn attention_store_out64_avx2(
    o_acc: *const f32,
    inv_l: f32,
    gate_opt: Option<*const f32>,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;
    let v_inv = _mm256_set1_ps(inv_l);
    if let Some(gp) = gate_opt {
        for off in (0..64).step_by(8) {
            let v = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(o_acc.add(off)), v_inv),
                sigmoid_vec8_avx2(_mm256_loadu_ps(gp.add(off))),
            );
            _mm256_storeu_ps(dst.add(off), round_bf16_vec8_avx2(v));
        }
    } else {
        for off in (0..64).step_by(8) {
            let v = _mm256_mul_ps(_mm256_loadu_ps(o_acc.add(off)), v_inv);
            _mm256_storeu_ps(dst.add(off), round_bf16_vec8_avx2(v));
        }
    }
}

/// Multi-span Flash-style online softmax attention (`D = 64`, scale = `1/8 = 0.125`).
///
/// - `q, k, v`: `[branches, heads, t_len, 64]` f32 (BF16-rounded values)
/// - `extra_spans`: up to 5 context spans (for DiT joint attention), selected per branch via `branch_masks[b]`
/// - `window`: `0` = full attention; `> 0` = local sliding window `|i - j| <= window` (ModernBERT ±64)
/// - `gate`: optional `[branches * t_len, heads * 64]` f32 -> multiplies output by `sigmoid(gate)`
/// - `out`: `[branches * t_len, heads * 64]` f32 (RNE BF16)
#[allow(clippy::too_many_arguments)]
pub fn attention_multi_span_parallel(
    pool: &CpuPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    extra_spans: &[Option<CpuKvSpan<'_>>],
    branch_masks: Option<&[u32]>,
    gate: Option<&[f32]>,
    out: &mut [f32],
    branches: usize,
    heads: usize,
    t_len: usize,
    window: usize,
) {
    let d = 64usize;
    let hd = heads * d;
    debug_assert_eq!(q.len(), branches * heads * t_len * d);
    debug_assert_eq!(out.len(), branches * t_len * hd);

    let q_block = 16usize;
    let q_tiles = t_len.div_ceil(q_block);
    let total_tasks = branches * heads * q_tiles;
    let out_ptr = out.as_mut_ptr() as usize;
    let has_avx2_fma = pool.topology.has_avx2 && pool.topology.has_fma;
    let max_span_len = extra_spans
        .iter()
        .filter_map(|s| s.map(|sp| sp.len))
        .max()
        .unwrap_or(0)
        .max(t_len);

    let run_task = |task_idx: usize| {
        let qt = task_idx % q_tiles;
        let rem = task_idx / q_tiles;
        let h = rem % heads;
        let b = rem / heads;

        let mask = branch_masks.map_or(!0u32, |m| m[b]);
        let q0 = qt * q_block;
        let q1 = (q0 + q_block).min(t_len);
        let q_len = q1 - q0;

        let bh = b * heads + h;
        let q_head = &q[bh * t_len * d..(bh + 1) * t_len * d];
        let k_head = &k[bh * t_len * d..(bh + 1) * t_len * d];
        let v_head = &v[bh * t_len * d..(bh + 1) * t_len * d];

        // Fast AVX2+FMA3 4-Query Blocked L1-Tiled FlashAttention path for full attention (DiT & LatentEncoder)!
        #[cfg(target_arch = "x86_64")]
        if window == 0 && has_avx2_fma {
            ATTN_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let need_kv = ATTN_KV_TILE * 64;
                if sc.kv_tile_k.len() < need_kv {
                    sc.kv_tile_k.resize(need_kv, 0.0);
                    sc.kv_tile_v.resize(need_kv, 0.0);
                }
                let mut m_vals = [f32::NEG_INFINITY; 16];
                let mut l_vals = [0.0f32; 16];
                let mut o_accs = [[0.0f32; 64]; 16];
                let q_tile_ptr = unsafe { q_head.as_ptr().add(q0 * d) };

                // 1. Self span in L1-friendly KV tiles of 32 (zero copy!)
                let mut j0 = 0usize;
                while j0 < t_len {
                    let kv_len = (t_len - j0).min(ATTN_KV_TILE);
                    unsafe {
                        attend_kv_tile_f32_avx2(
                            q_tile_ptr,
                            q_len,
                            k_head.as_ptr().add(j0 * d),
                            v_head.as_ptr().add(j0 * d),
                            kv_len,
                            &mut m_vals,
                            &mut l_vals,
                            &mut o_accs,
                        );
                    }
                    j0 += kv_len;
                }

                // 2. Extra visible BF16 context spans: unpack each 32-row KV tile ONCE across ALL q_len<=16 queries!
                let k_buf = sc.kv_tile_k.as_mut_ptr();
                let v_buf = sc.kv_tile_v.as_mut_ptr();
                for (si, sp_opt) in extra_spans.iter().enumerate() {
                    if (mask & (1u32 << si)) == 0 {
                        continue;
                    }
                    let Some(sp) = sp_opt else {
                        continue;
                    };
                    if sp.len == 0 {
                        continue;
                    }
                    let sp_k = &sp.k_bf16[h * sp.len * d..(h + 1) * sp.len * d];
                    let sp_v = &sp.v_bf16[h * sp.len * d..(h + 1) * sp.len * d];
                    let mut kj0 = 0usize;
                    while kj0 < sp.len {
                        let kv_len = (sp.len - kj0).min(ATTN_KV_TILE);
                        unsafe {
                            unpack_bf16_rows64_avx2(sp_k.as_ptr().add(kj0 * d), k_buf, kv_len);
                            unpack_bf16_rows64_avx2(sp_v.as_ptr().add(kj0 * d), v_buf, kv_len);
                            attend_kv_tile_f32_avx2(
                                q_tile_ptr,
                                q_len,
                                k_buf,
                                v_buf,
                                kv_len,
                                &mut m_vals,
                                &mut l_vals,
                                &mut o_accs,
                            );
                        }
                        kj0 += kv_len;
                    }
                }

                // 3. Vectorized normalize + optional sigmoid(gate) + RNE BF16 store
                for qi_off in 0..q_len {
                    let qi = q0 + qi_off;
                    let inv_l = if l_vals[qi_off] > 0.0 {
                        1.0 / l_vals[qi_off]
                    } else {
                        0.0
                    };
                    let out_row = (b * t_len + qi) * hd + h * d;
                    let gp = gate.map(|g_all| unsafe { g_all.as_ptr().add(out_row) });
                    unsafe {
                        attention_store_out64_avx2(
                            o_accs[qi_off].as_ptr(),
                            inv_l,
                            gp,
                            (out_ptr as *mut f32).add(out_row),
                        );
                    }
                }
            });
            return;
        }

        // Fallback & sliding-window path (ModernBERT local window ±64 or non-AVX2 hosts)
        ATTN_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.scores.len() < max_span_len {
                sc.scores.resize(max_span_len, 0.0);
            }
            let scores = &mut sc.scores;

            for qi in q0..q1 {
                let q_vec = &q_head[qi * d..(qi + 1) * d];
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0f32;
                let mut o_acc = [0.0f32; 64];

                // 1. Self span (with optional sliding window)
                let lo = if window > 0 { qi.saturating_sub(window) } else { 0 };
                let hi = if window > 0 { (qi + window + 1).min(t_len) } else { t_len };
                if lo < hi {
                    let mut seg_m = f32::NEG_INFINITY;
                    for j in lo..hi {
                        let s = dot64_f32(q_vec, &k_head[j * d..(j + 1) * d], has_avx2_fma) * 0.125;
                        scores[j - lo] = s;
                        if s > seg_m {
                            seg_m = s;
                        }
                    }
                    let new_m = m_val.max(seg_m);
                    let alpha = if m_val == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m_val - new_m).exp()
                    };
                    if alpha != 1.0 {
                        l_val *= alpha;
                        for val in &mut o_acc {
                            *val *= alpha;
                        }
                    }
                    m_val = new_m;
                    for j in lo..hi {
                        let p = (scores[j - lo] - m_val).exp();
                        l_val += p;
                        axpy64_f32(&mut o_acc, p, &v_head[j * d..(j + 1) * d], has_avx2_fma);
                    }
                }

                // 2. Extra visible context spans (head-major BF16)
                for (si, sp_opt) in extra_spans.iter().enumerate() {
                    if (mask & (1u32 << si)) == 0 {
                        continue;
                    }
                    let Some(sp) = sp_opt else {
                        continue;
                    };
                    if sp.len == 0 {
                        continue;
                    }
                    let sp_k = &sp.k_bf16[h * sp.len * d..(h + 1) * sp.len * d];
                    let sp_v = &sp.v_bf16[h * sp.len * d..(h + 1) * sp.len * d];
                    let mut seg_m = f32::NEG_INFINITY;
                    for j in 0..sp.len {
                        let s = dot64_bf16(q_vec, &sp_k[j * d..(j + 1) * d], has_avx2_fma) * 0.125;
                        scores[j] = s;
                        if s > seg_m {
                            seg_m = s;
                        }
                    }
                    let new_m = m_val.max(seg_m);
                    let alpha = if m_val == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m_val - new_m).exp()
                    };
                    if alpha != 1.0 {
                        l_val *= alpha;
                        for val in &mut o_acc {
                            *val *= alpha;
                        }
                    }
                    m_val = new_m;
                    for j in 0..sp.len {
                        let p = (scores[j] - m_val).exp();
                        l_val += p;
                        axpy64_bf16(&mut o_acc, p, &sp_v[j * d..(j + 1) * d], has_avx2_fma);
                    }
                }

                // Normalize, optional sigmoid gate, RNE BF16, write to `[b * t_len + qi, h * 64..]`
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                let out_row = (b * t_len + qi) * hd + h * d;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(out_row), d)
                };
                if let Some(g_all) = gate {
                    let g_slice = &g_all[out_row..out_row + d];
                    for j in 0..d {
                        dst[j] = round_bf16(o_acc[j] * inv_l * sigmoid_f32(g_slice[j]));
                    }
                } else {
                    for j in 0..d {
                        dst[j] = round_bf16(o_acc[j] * inv_l);
                    }
                }
            }
        });
    };

    if total_tasks <= 2 || (branches * heads * t_len < 64) {
        for t in 0..total_tasks {
            run_task(t);
        }
    } else {
        pool.parallel_tasks(total_tasks, |_wid, t| run_task(t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn test_expf_avx2_accuracy() {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            use std::arch::x86_64::*;
            let mut max_rel = 0.0f64;
            for step in -8600..=8600 {
                let mut xs = [0.0f32; 8];
                for lane in 0..8 {
                    xs[lane] = (step as f32) * 0.01 + (lane as f32) * 0.00125;
                }
                let mut got = [0.0f32; 8];
                unsafe {
                    let v = expf_vec8_avx2(_mm256_loadu_ps(xs.as_ptr()));
                    _mm256_storeu_ps(got.as_mut_ptr(), v);
                }
                for lane in 0..8 {
                    let exact = (xs[lane] as f64).exp();
                    let rel = ((got[lane] as f64) - exact).abs() / exact.max(1e-36);
                    if rel > max_rel {
                        max_rel = rel;
                    }
                    assert!(
                        rel < 1e-6,
                        "expf_vec8_avx2 error at x={}: got={} exact={} rel={rel}",
                        xs[lane],
                        got[lane],
                        exact
                    );
                }
            }
            // Also test -inf / large negative underflow -> 0.0
            let xs = [-100.0f32, -88.5, f32::NEG_INFINITY, 0.0, 1.0, -1.0, 10.0, -10.0];
            let mut got = [0.0f32; 8];
            unsafe {
                _mm256_storeu_ps(got.as_mut_ptr(), expf_vec8_avx2(_mm256_loadu_ps(xs.as_ptr())));
            }
            assert_eq!(got[0], 0.0);
            assert_eq!(got[1], 0.0);
            assert_eq!(got[2], 0.0);
            assert!((got[3] - 1.0).abs() < 1e-6);
            eprintln!("[expf_vec8_avx2] max_rel_err across [-86, 86] = {max_rel:.3e}");
        }
    }

    #[test]
    fn test_dit_elem_and_attention_4q_match_scalar() {
        let pool = CpuPool::new(Some(4)).unwrap();

        // 1. SwiGLU AVX2 vs scalar
        let (rows, h) = (37, 3680);
        let x = lcg(rows * 2 * h, 101, 6.0);
        let mut got_sw = vec![0.0f32; rows * h];
        swiglu_merged_bf16_parallel(&pool, &x, &mut got_sw, rows, h);
        for r in 0..rows {
            for j in 0..h {
                let ref_v = round_bf16(silu_f32(x[r * 2 * h + j]) * x[r * 2 * h + h + j]);
                let diff = (got_sw[r * h + j] - ref_v).abs();
                assert!(diff <= ref_v.abs() * 1e-2 + 1e-4, "swiglu diff={diff}");
            }
        }

        // 2. LowRankAdaLN AVX2 vs scalar
        let d = 1280;
        let x2 = lcg(rows * d, 202, 2.0);
        let shift = lcg(d, 203, 0.5);
        let scale = lcg(d, 204, 0.5);
        let mut got_ad = vec![0.0f32; rows * d];
        lowrank_adaln_rows_bf16_parallel(&pool, &x2, &shift, &scale, &mut got_ad, rows, d, 1e-5);
        for r in 0..rows {
            let xr = &x2[r * d..(r + 1) * d];
            let ss: f32 = xr.iter().map(|&v| v * v).sum();
            let inv = (ss / d as f32 + 1e-5).sqrt().recip();
            for j in 0..d {
                let ref_v = round_bf16((xr[j] * inv) * (1.0 + scale[j]) + shift[j]);
                let diff = (got_ad[r * d + j] - ref_v).abs();
                assert!(diff <= ref_v.abs() * 1e-2 + 1e-4, "adaln diff={diff}");
            }
        }

        // 3. QK-norm + half-RoPE AVX2 vs scalar reference
        let (branches, t_frames) = (2, 19);
        let qkvg = lcg(branches * t_frames * 5120, 303, 2.0);
        let wq = lcg(1280, 304, 1.0);
        let wk = lcg(1280, 305, 1.0);
        let (ct, st) = build_dit_rope_table(t_frames, 3);
        let mut q1 = vec![0.0f32; branches * t_frames * 1280];
        let mut k1 = vec![0.0f32; branches * t_frames * 1280];
        let mut v1 = vec![0.0f32; branches * t_frames * 1280];
        let mut g1 = vec![0.0f32; branches * t_frames * 1280];
        dit_qk_norm_half_rope_bf16_parallel(
            &pool, &qkvg, &wq, &wk, &mut q1, &mut k1, &mut v1, &mut g1, &ct, &st, branches,
            t_frames, 1e-5,
        );
        let mut q2 = vec![0.0f32; branches * t_frames * 1280];
        let mut k2 = vec![0.0f32; branches * t_frames * 1280];
        let mut v2 = vec![0.0f32; branches * t_frames * 1280];
        let mut g2 = vec![0.0f32; branches * t_frames * 1280];
        dit_qk_norm_half_rope_bf16(
            &qkvg, &wq, &wk, &mut q2, &mut k2, &mut v2, &mut g2, branches, t_frames, 3, 1e-5,
        );
        for i in 0..q1.len() {
            assert!((q1[i] - q2[i]).abs() <= q2[i].abs() * 2e-2 + 1e-4, "q mismatch at {i}");
            assert!((k1[i] - k2[i]).abs() <= k2[i].abs() * 2e-2 + 1e-4, "k mismatch at {i}");
            assert_eq!(v1[i], v2[i]);
            assert_eq!(g1[i], g2[i]);
        }

        // 4. 4-Query Blocked FlashAttention (self + 2 BF16 extra spans + gate + masks) vs exact f64 scalar
        let (br, heads, t_len) = (2usize, 4usize, 39usize);
        let q = lcg(br * heads * t_len * 64, 401, 1.5);
        let k = lcg(br * heads * t_len * 64, 402, 1.5);
        let v = lcg(br * heads * t_len * 64, 403, 1.5);
        let gate = lcg(br * t_len * heads * 64, 404, 2.0);
        let sp0_k: Vec<u16> = lcg(heads * 41 * 64, 405, 1.5)
            .into_iter()
            .map(|x| bf16::from_f32(x).to_bits())
            .collect();
        let sp0_v: Vec<u16> = lcg(heads * 41 * 64, 406, 1.5)
            .into_iter()
            .map(|x| bf16::from_f32(x).to_bits())
            .collect();
        let sp1_k: Vec<u16> = lcg(heads * 17 * 64, 407, 1.5)
            .into_iter()
            .map(|x| bf16::from_f32(x).to_bits())
            .collect();
        let sp1_v: Vec<u16> = lcg(heads * 17 * 64, 408, 1.5)
            .into_iter()
            .map(|x| bf16::from_f32(x).to_bits())
            .collect();
        let spans = [
            Some(CpuKvSpan { k_bf16: &sp0_k, v_bf16: &sp0_v, len: 41 }),
            Some(CpuKvSpan { k_bf16: &sp1_k, v_bf16: &sp1_v, len: 17 }),
        ];
        let masks = [0b11u32, 0b01u32];
        let mut out_fast = vec![0.0f32; br * t_len * heads * 64];
        attention_multi_span_parallel(
            &pool,
            &q,
            &k,
            &v,
            &spans,
            Some(&masks),
            Some(&gate),
            &mut out_fast,
            br,
            heads,
            t_len,
            0,
        );
        // Verify every single element against exact f64 reference softmax!
        let mut max_err = 0.0f32;
        for b in 0..br {
            for h_idx in 0..heads {
                let bh = b * heads + h_idx;
                for qi in 0..t_len {
                    let qv = &q[(bh * t_len + qi) * 64..(bh * t_len + qi + 1) * 64];
                    let mut all_scores = Vec::new();
                    let mut all_vs: Vec<[f64; 64]> = Vec::new();
                    for j in 0..t_len {
                        let kv = &k[(bh * t_len + j) * 64..(bh * t_len + j + 1) * 64];
                        let vv = &v[(bh * t_len + j) * 64..(bh * t_len + j + 1) * 64];
                        let dot: f64 = (0..64).map(|c| qv[c] as f64 * kv[c] as f64).sum();
                        all_scores.push(dot * 0.125);
                        all_vs.push(std::array::from_fn(|c| vv[c] as f64));
                    }
                    for (si, sp) in spans.iter().enumerate() {
                        if (masks[b] & (1u32 << si)) == 0 {
                            continue;
                        }
                        let sp = sp.unwrap();
                        for j in 0..sp.len {
                            let off = (h_idx * sp.len + j) * 64;
                            let dot: f64 = (0..64)
                                .map(|c| qv[c] as f64 * bf16::from_bits(sp.k_bf16[off + c]).to_f32() as f64)
                                .sum();
                            all_scores.push(dot * 0.125);
                            all_vs.push(std::array::from_fn(|c| {
                                bf16::from_bits(sp.v_bf16[off + c]).to_f32() as f64
                            }));
                        }
                    }
                    let m = all_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = all_scores.iter().map(|&s| (s - m).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    let out_row = (b * t_len + qi) * (heads * 64) + h_idx * 64;
                    for c in 0..64 {
                        let mut acc = 0.0f64;
                        for (e, vv) in exps.iter().zip(all_vs.iter()) {
                            acc += e * vv[c];
                        }
                        let g = 1.0 / (1.0 + (-(gate[out_row + c] as f64)).exp());
                        let expected = round_bf16(((acc / denom) * g) as f32);
                        let err = (out_fast[out_row + c] - expected).abs();
                        if err > max_err {
                            max_err = err;
                        }
                        assert!(
                            err <= expected.abs() * 2e-2 + 2e-3,
                            "attn4q mismatch at b={b} h={h_idx} q={qi} c={c}: got={} exp={} err={err}",
                            out_fast[out_row + c],
                            expected
                        );
                    }
                }
            }
        }
        eprintln!("[attention_4q_avx2] max_abs_err vs f64 = {max_err:.3e}");
    }
}
