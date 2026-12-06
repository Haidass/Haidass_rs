//! Cross-platform pure-Rust / Apple Accelerate FP32 SGEMM.
//!
//! On macOS, calls Apple's system `Accelerate` framework (`cblas_sgemm`), which runs
//! directly on Apple Silicon AMX / SIMD with zero third-party dynamic libraries.
//! On Linux and Windows, uses pure-Rust `matrixmultiply::sgemm` with Rayon parallelism.

#[cfg(target_os = "macos")]
mod accelerate {
    use std::ffi::c_int;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
    }

    pub fn sgemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            if beta == 0.0 {
                for row in 0..m {
                    c[row * ldc..row * ldc + n].fill(0.0);
                }
            } else if beta != 1.0 {
                for row in 0..m {
                    for v in &mut c[row * ldc..row * ldc + n] {
                        *v *= beta;
                    }
                }
            }
            return;
        }
        debug_assert!(a.len() >= (m - 1) * lda + k);
        debug_assert!(b.len() >= (k - 1) * ldb + n);
        debug_assert!(c.len() >= (m - 1) * ldc + n);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m as c_int,
                n as c_int,
                k as c_int,
                alpha,
                a.as_ptr(),
                lda as c_int,
                b.as_ptr(),
                ldb as c_int,
                beta,
                c.as_mut_ptr(),
                ldc as c_int,
            );
        }
    }

    #[allow(dead_code)]
    pub fn sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as c_int,
                n as c_int,
                k as c_int,
                alpha,
                a.as_ptr(),
                lda as c_int,
                b.as_ptr(),
                ldb as c_int,
                beta,
                c.as_mut_ptr(),
                ldc as c_int,
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod portable {
    use rayon::prelude::*;

    pub fn sgemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            if beta == 0.0 {
                for row in 0..m {
                    c[row * ldc..row * ldc + n].fill(0.0);
                }
            }
            return;
        }
        let work = m.saturating_mul(n).saturating_mul(k);
        if work < 262_144 || m < 8 {
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    alpha,
                    a.as_ptr(),
                    lda as isize,
                    1,
                    b.as_ptr(),
                    ldb as isize,
                    1,
                    beta,
                    c.as_mut_ptr(),
                    ldc as isize,
                    1,
                );
            }
            return;
        }

        let threads = rayon::current_num_threads().max(1);
        let chunk_rows = (m / (threads * 2)).clamp(4, 64);
        c.par_chunks_mut(chunk_rows * ldc)
            .enumerate()
            .for_each(|(idx, c_chunk)| {
                let row0 = idx * chunk_rows;
                let rows = (m - row0).min(chunk_rows);
                if rows == 0 {
                    return;
                }
                unsafe {
                    matrixmultiply::sgemm(
                        rows,
                        k,
                        n,
                        alpha,
                        a.as_ptr().add(row0 * lda),
                        lda as isize,
                        1,
                        b.as_ptr(),
                        ldb as isize,
                        1,
                        beta,
                        c_chunk.as_mut_ptr(),
                        ldc as isize,
                        1,
                    );
                }
            });
    }
}

/// Computes `C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C[M, N]` in row-major order.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    #[cfg(target_os = "macos")]
    accelerate::sgemm_nn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);

    #[cfg(not(target_os = "macos"))]
    portable::sgemm_nn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
