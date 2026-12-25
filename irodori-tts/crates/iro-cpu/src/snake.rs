//! Exact scalar and AVX2+FMA3 8-wide Snake1d activation (`x + sin^2(a * x) / (a + 1e-9)`).
//!
//! Matches `crates/iro-cuda/kernels/codec.cu:1-4` verbatim:
//!   `snake(x, a) = x + sinf(a * x)^2 / (a + 1e-9f)`
//!
//! Fast AVX2 path uses three-stage Cody-Waite `pi/2` range reduction + degree-7/6 minimax
//! odd/even polynomials (`max_err <= 1e-6 * max(1, |y|)`) and transparently falls back to
//! exact scalar `f32::sin` on any lane with `|a * x| > 8192`, `|a| < 1e-4`, or non-finite values.

#[inline(always)]
pub fn snake_scalar(x: f32, a: f32) -> f32 {
    let s = (a * x).sin();
    x + (s * s) / (a + 1e-9f32)
}

#[inline]
pub fn snake1d_row_scalar(src: &[f32], alpha: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), alpha.len());
    debug_assert_eq!(dst.len(), alpha.len());
    for i in 0..alpha.len() {
        dst[i] = snake_scalar(src[i], alpha[i]);
    }
}

#[inline]
pub fn snake1d_bias_row_scalar(
    src: &[f32],
    bias: &[f32],
    alpha: &[f32],
    dst: &mut [f32],
) {
    let c = alpha.len();
    debug_assert_eq!(src.len(), c);
    debug_assert_eq!(bias.len(), c);
    debug_assert_eq!(dst.len(), c);
    for i in 0..c {
        dst[i] = snake_scalar(src[i] + bias[i], alpha[i]);
    }
}

/// Apply Snake1d to one channel row `[C]`: `dst[i] = snake(src[i], alpha[i])`.
/// `src` and `dst` may alias (in-place update) when using `snake1d_row_inplace`.
#[inline]
pub fn snake1d_row(src: &[f32], alpha: &[f32], dst: &mut [f32], fast_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if fast_avx2
            && alpha.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                snake1d_row_avx2(src.as_ptr(), alpha.as_ptr(), dst.as_mut_ptr(), alpha.len());
            }
            return;
        }
    }
    let _ = fast_avx2;
    snake1d_row_scalar(src, alpha, dst);
}

/// In-place `x[i] = snake(x[i], alpha[i])`.
#[inline]
pub fn snake1d_row_inplace(x: &mut [f32], alpha: &[f32], fast_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if fast_avx2
            && alpha.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                snake1d_row_avx2(x.as_ptr(), alpha.as_ptr(), x.as_mut_ptr(), alpha.len());
            }
            return;
        }
    }
    let _ = fast_avx2;
    for i in 0..alpha.len() {
        x[i] = snake_scalar(x[i], alpha[i]);
    }
}

/// Fused `dst[i] = snake(src[i] + bias[i], alpha[i])` for one row `[C]`.
#[inline]
pub fn snake1d_bias_row(
    src: &[f32],
    bias: &[f32],
    alpha: &[f32],
    dst: &mut [f32],
    fast_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if fast_avx2
            && alpha.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                snake1d_bias_row_avx2(
                    src.as_ptr(),
                    bias.as_ptr(),
                    alpha.as_ptr(),
                    dst.as_mut_ptr(),
                    alpha.len(),
                );
            }
            return;
        }
    }
    let _ = fast_avx2;
    snake1d_bias_row_scalar(src, bias, alpha, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub(crate) unsafe fn snake_vec8_inv_avx2(
    x: std::arch::x86_64::__m256,
    a: std::arch::x86_64::__m256,
    inv_a: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let z = _mm256_mul_ps(a, x);
    let az = _mm256_and_ps(z, abs_mask);
    let aa = _mm256_and_ps(a, abs_mask);

    let ok_z = _mm256_cmp_ps::<_CMP_LE_OQ>(az, _mm256_set1_ps(8192.0));
    let ok_a = _mm256_cmp_ps::<_CMP_GE_OQ>(aa, _mm256_set1_ps(1e-4));
    let ok_mask = _mm256_movemask_ps(_mm256_and_ps(ok_z, ok_a));

    let inv_pio2 = _mm256_set1_ps(std::f32::consts::FRAC_2_PI);
    let q_f = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        az, inv_pio2,
    ));

    let pio2_1 = _mm256_set1_ps(1.5703125_f32);
    let pio2_2 = _mm256_set1_ps(4.837512969970703125e-4_f32);
    let pio2_3 = _mm256_set1_ps(7.54978995489188216e-8_f32);

    let r = _mm256_fnmadd_ps(q_f, pio2_1, az);
    let r = _mm256_fnmadd_ps(q_f, pio2_2, r);
    let r = _mm256_fnmadd_ps(q_f, pio2_3, r);
    let u = _mm256_mul_ps(r, r);

    let p2 = _mm256_set1_ps(-1.9515295891e-4_f32);
    let p1 = _mm256_set1_ps(8.3321608736e-3_f32);
    let p0 = _mm256_set1_ps(-1.6666654611e-1_f32);
    let mut sp = _mm256_fmadd_ps(p2, u, p1);
    sp = _mm256_fmadd_ps(sp, u, p0);
    let sin_r = _mm256_fmadd_ps(_mm256_mul_ps(r, u), sp, r);

    let q2 = _mm256_set1_ps(2.443315711809948e-5_f32);
    let q1 = _mm256_set1_ps(-1.388731625493765e-3_f32);
    let q0 = _mm256_set1_ps(4.166664568298827e-2_f32);
    let mut cp = _mm256_fmadd_ps(q2, u, q1);
    cp = _mm256_fmadd_ps(cp, u, q0);
    let cos_r = _mm256_fmadd_ps(
        _mm256_mul_ps(u, u),
        cp,
        _mm256_fnmadd_ps(_mm256_set1_ps(0.5_f32), u, _mm256_set1_ps(1.0_f32)),
    );

    let qi = _mm256_cvtps_epi32(q_f);
    let odd_mask = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(qi));
    let trig = _mm256_blendv_ps(sin_r, cos_r, odd_mask);
    let s2 = _mm256_mul_ps(trig, trig);

    // Zero hardware divisions! Uses precomputed `1.0 / (a + 1e-9)` -> single 0.5-cycle FMA!
    let y = _mm256_fmadd_ps(s2, inv_a, x);

    if ok_mask == 0xff {
        return y;
    }

    let mut xs = [0.0f32; 8];
    let mut as_ = [0.0f32; 8];
    let mut ys = [0.0f32; 8];
    _mm256_storeu_ps(xs.as_mut_ptr(), x);
    _mm256_storeu_ps(as_.as_mut_ptr(), a);
    _mm256_storeu_ps(ys.as_mut_ptr(), y);
    for lane in 0..8 {
        if (ok_mask & (1 << lane)) == 0 {
            ys[lane] = snake_scalar(xs[lane], as_[lane]);
        }
    }
    _mm256_loadu_ps(ys.as_ptr())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub(crate) unsafe fn snake_vec8_avx2(
    x: std::arch::x86_64::__m256,
    a: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let inv_a = _mm256_div_ps(_mm256_set1_ps(1.0_f32), _mm256_add_ps(a, _mm256_set1_ps(1e-9_f32)));
    snake_vec8_inv_avx2(x, a, inv_a)
}

/// Fused `dst[i] = snake(src[i] + bias[i], alpha[i])` using precomputed `inv_alpha[i] = 1/(alpha[i]+1e-9)` (zero vdivps!).
#[inline]
pub fn snake1d_bias_inv_row(
    src: &[f32],
    bias: &[f32],
    alpha: &[f32],
    inv_alpha: &[f32],
    dst: &mut [f32],
    fast_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if fast_avx2
            && alpha.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                snake1d_bias_inv_row_avx2(
                    src.as_ptr(),
                    bias.as_ptr(),
                    alpha.as_ptr(),
                    inv_alpha.as_ptr(),
                    dst.as_mut_ptr(),
                    alpha.len(),
                );
            }
            return;
        }
    }
    let _ = (inv_alpha, fast_avx2);
    snake1d_bias_row_scalar(src, bias, alpha, dst);
}

#[inline]
pub fn snake1d_inv_row(
    src: &[f32],
    alpha: &[f32],
    inv_alpha: &[f32],
    dst: &mut [f32],
    fast_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if fast_avx2
            && alpha.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                snake1d_inv_row_avx2(
                    src.as_ptr(),
                    alpha.as_ptr(),
                    inv_alpha.as_ptr(),
                    dst.as_mut_ptr(),
                    alpha.len(),
                );
            }
            return;
        }
    }
    let _ = (inv_alpha, fast_avx2);
    snake1d_row_scalar(src, alpha, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn snake1d_inv_row_avx2(
    src: *const f32,
    alpha: *const f32,
    inv_alpha: *const f32,
    dst: *mut f32,
    c: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= c {
        let y0 = snake_vec8_inv_avx2(
            _mm256_loadu_ps(src.add(i)),
            _mm256_loadu_ps(alpha.add(i)),
            _mm256_loadu_ps(inv_alpha.add(i)),
        );
        let y1 = snake_vec8_inv_avx2(
            _mm256_loadu_ps(src.add(i + 8)),
            _mm256_loadu_ps(alpha.add(i + 8)),
            _mm256_loadu_ps(inv_alpha.add(i + 8)),
        );
        _mm256_storeu_ps(dst.add(i), y0);
        _mm256_storeu_ps(dst.add(i + 8), y1);
        i += 16;
    }
    while i + 8 <= c {
        let y0 = snake_vec8_inv_avx2(
            _mm256_loadu_ps(src.add(i)),
            _mm256_loadu_ps(alpha.add(i)),
            _mm256_loadu_ps(inv_alpha.add(i)),
        );
        _mm256_storeu_ps(dst.add(i), y0);
        i += 8;
    }
    while i < c {
        *dst.add(i) = snake_scalar(*src.add(i), *alpha.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn snake1d_bias_inv_row_avx2(
    src: *const f32,
    bias: *const f32,
    alpha: *const f32,
    inv_alpha: *const f32,
    dst: *mut f32,
    c: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= c {
        let x0 = _mm256_add_ps(_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(bias.add(i)));
        let x1 = _mm256_add_ps(_mm256_loadu_ps(src.add(i + 8)), _mm256_loadu_ps(bias.add(i + 8)));
        _mm256_storeu_ps(
            dst.add(i),
            snake_vec8_inv_avx2(x0, _mm256_loadu_ps(alpha.add(i)), _mm256_loadu_ps(inv_alpha.add(i))),
        );
        _mm256_storeu_ps(
            dst.add(i + 8),
            snake_vec8_inv_avx2(
                x1,
                _mm256_loadu_ps(alpha.add(i + 8)),
                _mm256_loadu_ps(inv_alpha.add(i + 8)),
            ),
        );
        i += 16;
    }
    while i + 8 <= c {
        let x0 = _mm256_add_ps(_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(bias.add(i)));
        _mm256_storeu_ps(
            dst.add(i),
            snake_vec8_inv_avx2(x0, _mm256_loadu_ps(alpha.add(i)), _mm256_loadu_ps(inv_alpha.add(i))),
        );
        i += 8;
    }
    while i < c {
        *dst.add(i) = snake_scalar(*src.add(i) + *bias.add(i), *alpha.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn snake1d_row_avx2(src: *const f32, alpha: *const f32, dst: *mut f32, c: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= c {
        let x0 = _mm256_loadu_ps(src.add(i));
        let a0 = _mm256_loadu_ps(alpha.add(i));
        let x1 = _mm256_loadu_ps(src.add(i + 8));
        let a1 = _mm256_loadu_ps(alpha.add(i + 8));
        let y0 = snake_vec8_avx2(x0, a0);
        let y1 = snake_vec8_avx2(x1, a1);
        _mm256_storeu_ps(dst.add(i), y0);
        _mm256_storeu_ps(dst.add(i + 8), y1);
        i += 16;
    }
    while i + 8 <= c {
        let x0 = _mm256_loadu_ps(src.add(i));
        let a0 = _mm256_loadu_ps(alpha.add(i));
        let y0 = snake_vec8_avx2(x0, a0);
        _mm256_storeu_ps(dst.add(i), y0);
        i += 8;
    }
    while i < c {
        *dst.add(i) = snake_scalar(*src.add(i), *alpha.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn snake1d_bias_row_avx2(
    src: *const f32,
    bias: *const f32,
    alpha: *const f32,
    dst: *mut f32,
    c: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= c {
        let x0 = _mm256_add_ps(_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(bias.add(i)));
        let a0 = _mm256_loadu_ps(alpha.add(i));
        let x1 = _mm256_add_ps(
            _mm256_loadu_ps(src.add(i + 8)),
            _mm256_loadu_ps(bias.add(i + 8)),
        );
        let a1 = _mm256_loadu_ps(alpha.add(i + 8));
        _mm256_storeu_ps(dst.add(i), snake_vec8_avx2(x0, a0));
        _mm256_storeu_ps(dst.add(i + 8), snake_vec8_avx2(x1, a1));
        i += 16;
    }
    while i + 8 <= c {
        let x0 = _mm256_add_ps(_mm256_loadu_ps(src.add(i)), _mm256_loadu_ps(bias.add(i)));
        let a0 = _mm256_loadu_ps(alpha.add(i));
        _mm256_storeu_ps(dst.add(i), snake_vec8_avx2(x0, a0));
        i += 8;
    }
    while i < c {
        *dst.add(i) = snake_scalar(*src.add(i) + *bias.add(i), *alpha.add(i));
        i += 1;
    }
}

/// Apply Snake1d across `[rows, c]` slice.
pub fn snake1d_matrix_inplace(data: &mut [f32], alpha: &[f32], fast_avx2: bool) {
    let c = alpha.len();
    debug_assert_eq!(data.len() % c, 0);
    for row in data.chunks_exact_mut(c) {
        snake1d_row_inplace(row, alpha, fast_avx2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snake_avx2_accuracy_full_domain() {
        let alphas: Vec<f32> = vec![
            -0.18125336,
            -0.05,
            -1e-5,
            0.0,
            2.22489e-5,
            1e-4,
            0.25,
            0.78539816,
            1.0,
            1.5707963,
            2.5,
            3.7549777,
            10.0,
            0.5,
            -0.01,
            1.234567,
        ];
        let xs: Vec<f32> = vec![
            -1e5,
            -500.0,
            -std::f32::consts::FRAC_PI_2,
            -std::f32::consts::FRAC_PI_4,
            -1.0,
            -1e-3,
            0.0,
            1e-3,
            0.7853982,
            1.5707964,
            3.1415927,
            12.345,
            100.0,
            2100.0,
            9000.0,
            1e5,
        ];
        let mut out_fast = vec![0.0f32; alphas.len()];
        let mut out_ref = vec![0.0f32; alphas.len()];
        for shift in 0..xs.len() {
            let x_rot: Vec<f32> = (0..xs.len()).map(|i| xs[(i + shift) % xs.len()]).collect();
            snake1d_row(&x_rot, &alphas, &mut out_fast, true);
            snake1d_row(&x_rot, &alphas, &mut out_ref, false);
            for i in 0..alphas.len() {
                let diff = (out_fast[i] - out_ref[i]).abs();
                let tol = 1e-6 * out_ref[i].abs().max(1.0);
                assert!(
                    diff <= tol,
                    "snake mismatch at shift={shift} i={i} a={} x={}: fast={} ref={} diff={diff} tol={tol}",
                    alphas[i],
                    x_rot[i],
                    out_fast[i],
                    out_ref[i]
                );
            }
        }
    }
}
