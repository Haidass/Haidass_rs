//! Pure-Rust zero-CUDA CPU inference backend for Irodori-TTS v5 & DeNA PDD4.

pub mod codec;
pub mod dit;
pub mod encoders;
pub mod engine;
pub mod fast_decoder;
pub mod gemm_kernel;
pub mod math;
pub mod pool;
pub mod snake;
pub mod weights;

pub use codec::{CodecProfile, CpuDacPrecision, CpuDacvaeCodec};
pub use engine::{
    CpuCheckTrace, CpuEngineOptions, CpuIrodoriEngine, CpuSynthCandidate, CpuSynthOutput,
    CpuSynthTimings,
};
pub use fast_decoder::{LfmDecoderConfig, LfmFastDecoder};
pub use pool::{detect_topology, sample_host_mem, CpuPool, CpuTopology, HostMemInfo};

#[cfg(haidass_mlx)]
pub mod mlx;

pub fn select_backend(name: &str) -> anyhow::Result<&'static str> {
    anyhow::ensure!(matches!(name, "cpu" | "auto" | "mlx"), "backend must be auto, cpu or mlx");
    #[cfg(haidass_mlx)]
    if mlx::enable(name != "cpu") {
        return Ok("mlx");
    }
    anyhow::ensure!(name != "mlx", "MLX requires a Metal-capable Apple Silicon Mac and an MLX build");
    Ok("cpu")
}
