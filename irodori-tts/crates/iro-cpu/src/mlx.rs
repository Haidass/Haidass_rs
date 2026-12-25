//! MLX offload for the resident BF16 projections. The codec, sampling,
//! language processing and fused residual math remain in Rust.
use crate::{gemm_kernel::Epilogue, math::round_bf16, snake::snake1d_bias_row};
use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering},
};

extern "C" {
    fn iro_weight(data: *const u16, n: i32, k: i32) -> *mut c_void;
    fn iro_linear(w: *const c_void, x: *const f32, y: *mut f32, m: i32) -> bool;
    fn iro_free(w: *mut c_void);
}

static ENABLED: AtomicBool = AtomicBool::new(false);

pub struct Weight(NonNull<c_void>, usize, usize);
// All MLX accesses, including destruction, are serialized by the native mutex.
// The allocation owns a copy of the weights and never borrows the input slice.
unsafe impl Send for Weight {}
unsafe impl Sync for Weight {}
impl Drop for Weight {
    fn drop(&mut self) {
        unsafe { iro_free(self.0.as_ptr()) }
    }
}

pub(crate) fn enable(wanted: bool) -> bool {
    let enabled = wanted && probe();
    ENABLED.store(enabled, Ordering::Relaxed);
    enabled
}

pub(crate) fn offload(n: usize, k: usize) -> bool {
    n * k >= 65536 && ENABLED.load(Ordering::Relaxed)
}

fn probe() -> bool {
    let Some(w) = Weight::new(&[0x3f80; 32 * 32], 32, 32) else {
        return false;
    };
    let mut y = [0.; 32 * 32];
    w.run(&[1.; 32 * 32], &mut y, 32) && y.iter().all(|&z| z == 32.)
}

impl Weight {
    pub(crate) fn new(data: &[u16], n: usize, k: usize) -> Option<Self> {
        assert_eq!(data.len(), n.checked_mul(k)?);
        let ptr = unsafe { iro_weight(data.as_ptr(), n.try_into().ok()?, k.try_into().ok()?) };
        Some(Self(NonNull::new(ptr)?, n, k))
    }

    fn run(&self, x: &[f32], y: &mut [f32], m: usize) -> bool {
        assert_eq!(x.len(), m.checked_mul(self.2).unwrap());
        assert_eq!(y.len(), m.checked_mul(self.1).unwrap());
        unsafe {
            iro_linear(
                self.0.as_ptr(),
                x.as_ptr(),
                y.as_mut_ptr(),
                m.try_into().unwrap(),
            )
        }
    }

    pub(crate) fn apply(&self, x: &[f32], y: &mut [f32], m: usize, ep: Epilogue<'_>) {
        let n = self.1;
        let mut tmp = vec![0.; y.len()];
        assert!(self.run(x, &mut tmp, m), "MLX projection failed");
        for (i, (src, dst)) in tmp.chunks_exact(n).zip(y.chunks_exact_mut(n)).enumerate() {
            if let Epilogue::BiasSnake {
                bias,
                alpha,
                fast_avx2,
            } = ep
            {
                snake1d_bias_row(src, bias, alpha, dst, fast_avx2);
                continue;
            }
            for (j, &v) in src.iter().enumerate() {
                dst[j] = match ep {
                    Epilogue::None => v,
                    Epilogue::RoundBf16 => round_bf16(v),
                    Epilogue::Bias(b) => v + b[j],
                    Epilogue::BiasRoundBf16(b) => round_bf16(v + b[j]),
                    Epilogue::BiasResidual {
                        bias,
                        residual,
                        res_stride,
                    } => v + bias[j] + residual[i * res_stride + j],
                    Epilogue::GatedResidualBf16 { gate_tanh } => {
                        round_bf16(dst[j] + gate_tanh[j] * round_bf16(v))
                    }
                    Epilogue::BiasSnake { .. } => unreachable!(),
                };
            }
        }
    }
}
