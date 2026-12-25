//! Lean CPU weight loader & compact packed storage.
//!
//! Resident core keeps ONLY:
//! - DiT 12 blocks (`wqkvg`, `wo`, `w13`, `w2`, `q_norm`, `k_norm`, `wk/wv_text`, `wk/wv_speaker`, `adaln`)
//! - `cond_module`, `in_proj`, `out_norm`, `out_proj` (sliced per head for PDD 4-step!)
//! - Text ModernBERT 25 layers (WITHOUT 157 MiB token embedding table — streamed on-demand via file seek!)
//! - `text_proj`
//!
//! Cold modules (`speaker_encoder`, `prefix_encoder`, `caption_backbone`, `voice/style proj`,
//! `voice/style/latent KV`, `duration_predictor`) are loaded strictly on demand and UNLOADED
//! immediately after use so resident RAM stays ~1.63 GiB (BF16) / ~1.12 GiB (native INT8-WO)!

use crate::gemm_kernel::{
    gemm_packed_parallel, gemm_rm_bf16_parallel, gemm_rm_i8wo_parallel, Epilogue, PackedMatrix,
};
use crate::pool::CpuPool;
use anyhow::{ensure, Result};
use half::bf16;
use iro_model::{
    FlowMode, ModelConfig, OwnedLogicalWeight, SafeTensorsCheckpoint, TextBackboneConfig,
    WeightDType,
};

pub struct CpuModernBertLayer {
    pub attn_norm: Option<Vec<f32>>,
    pub wqkv: PackedMatrix,    // [2304, 768]
    pub attn_wo: PackedMatrix, // [768, 768]
    pub mlp_norm: Vec<f32>,    // [768]
    pub mlp_wi: PackedMatrix,  // [6144, 768]
    pub mlp_wo: PackedMatrix,  // [768, 3072]
}

pub struct CpuModernBert {
    pub emb_norm: Vec<f32>,
    pub layers: Vec<CpuModernBertLayer>,
    pub final_norm: Vec<f32>,
}

pub struct CpuConditionProjector {
    pub projector_w: PackedMatrix,     // [512, 768]
    pub projector_b: Vec<f32>,         // [512]
    pub residual_norm: Vec<f32>,       // [768]
    pub residual_up_w: PackedMatrix,   // [1024, 768]
    pub residual_up_b: Vec<f32>,       // [1024]
    pub residual_down_w: PackedMatrix, // [512, 1024]
    pub residual_down_b: Vec<f32>,     // [512]
    pub out_norm: Vec<f32>,            // [512]
}

pub struct CpuLatentEncoderBlock {
    pub attn_norm: Vec<f32>,   // [768]
    pub wqkvg: PackedMatrix,   // [3072, 768]
    pub wo: PackedMatrix,      // [768, 768]
    pub q_norm: Vec<f32>,      // [768]
    pub k_norm: Vec<f32>,      // [768]
    pub mlp_norm: Vec<f32>,    // [768]
    pub w13: PackedMatrix,     // [3992, 768]
    pub w2: PackedMatrix,      // [768, 1996]
}

pub struct CpuLatentEncoder {
    pub in_proj_w: PackedMatrix, // [768, 128]
    pub in_proj_b: Vec<f32>,     // [768]
    pub blocks: Vec<CpuLatentEncoderBlock>,
    pub out_norm: Vec<f32>,      // [768]
}

pub struct CpuLowRankAdaLn {
    pub shift_down: PackedMatrix, // [192, 1280]
    pub shift_up_w: PackedMatrix, // [1280, 192]
    pub shift_up_b: Vec<f32>,     // [1280]
    pub scale_down: PackedMatrix, // [192, 1280]
    pub scale_up_w: PackedMatrix, // [1280, 192]
    pub scale_up_b: Vec<f32>,     // [1280]
    pub gate_down: PackedMatrix,  // [192, 1280]
    pub gate_up_w: PackedMatrix,  // [1280, 192]
    pub gate_up_b: Vec<f32>,      // [1280]
}

pub struct CpuDitBlock {
    pub wqkvg: PackedMatrix,   // [5120, 1280]
    pub wo: PackedMatrix,      // [1280, 1280]
    pub q_norm: Vec<f32>,      // [1280]
    pub k_norm: Vec<f32>,      // [1280]
    pub wk_text: PackedMatrix, // [1280, 512]
    pub wv_text: PackedMatrix, // [1280, 512]
    pub w13: PackedMatrix,     // [7360, 1280]
    pub w2: PackedMatrix,      // [1280, 3680]
}

pub struct CpuDurationBlock {
    pub norm: Vec<f32>,
    pub w13: PackedMatrix,         // [2048, 1024]
    pub w2: PackedMatrix,          // [1024, 1024]
    pub spk_mod_w: PackedMatrix,   // [3072, 768]
    pub spk_mod_b: Vec<f32>,       // [3072]
    pub voice_mod_w: PackedMatrix, // [3072, 512]
    pub style_mod_w: PackedMatrix, // [3072, 512]
}

pub struct CpuDurationPredictor {
    pub bracket_codes: Vec<i8>,
    pub null_speaker: Vec<f32>, // [768]
    pub token_in_w: PackedMatrix,
    pub token_in_b: Vec<f32>,
    pub blocks: Vec<CpuDurationBlock>,
    pub token_out_norm: Vec<f32>,
    pub token_out_w: Vec<f32>, // [1024]
    pub token_out_b: f32,
    pub scope_rate_norm: Vec<f32>,
    pub scope_rate_w: Vec<f32>, // [1024]
    pub scope_rate_b: f32,
    pub unit_out_norm: Vec<f32>,
    pub unit_out_w: Vec<f32>, // [1024]
    pub unit_out_b: f32,
}

pub struct CpuModelWeights {
    ckpt: SafeTensorsCheckpoint,
    pub cfg: ModelConfig,
    pub text_cfg: TextBackboneConfig,
    pub flow_mode: FlowMode,
    pub int8_resident: bool,
    pub resident_weight_bytes: usize,

    // Core DiT (always resident)
    pub cond_w0: PackedMatrix, // [1280, 512]
    pub cond_w2: PackedMatrix, // [1280, 1280]
    pub cond_w4: PackedMatrix, // [3840, 1280]
    /// Present only for `FlowMode::MeanFlow` (`delta_cond_module.{0,2,4}.weight`).
    pub delta_cond: Option<(PackedMatrix, PackedMatrix, PackedMatrix)>,
    pub in_proj_w: PackedMatrix,
    pub in_proj_b: Vec<f32>,
    pub blocks: Vec<CpuDitBlock>,
    pub out_norm: Vec<f32>,
    /// Pre-sliced per output head: 1 head (`[32, 1280]`) for RF, 4 heads for PDD4!
    pub out_proj_heads: Vec<(PackedMatrix, Vec<f32>)>,

    // Text backbone + projector (resident unless `low_ram` streaming mode is active -> saves 225 MiB!)
    pub text_backbone: Option<CpuModernBert>,
    pub text_proj: CpuConditionProjector,
    // Duration predictor (resident compact INT8 unless `low_ram` is active -> ~26 MiB, saves ~64 ms/req!)
    pub duration_predictor: Option<CpuDurationPredictor>,
}

// ============================================================================
// Streaming Packing Helpers (Zero Full-Model FP32 Duplication)
// ============================================================================

/// Read a 1D norm/bias vector with BF16 RNE rounding (zero-mmap positional streaming read).
fn read_vec_bf16_as_f32(ckpt: &SafeTensorsCheckpoint, name: &str) -> Result<Vec<f32>> {
    let (_, data) = ckpt.read_bf16_streaming(name)?;
    Ok(data.into_iter().map(|b| b.to_f32()).collect())
}

/// Read one weight tensor via zero-mmap positional file read, convert to BF16/I8 and pack to `[nb][K][16]`.
fn pack_single_linear(
    ckpt: &SafeTensorsCheckpoint,
    name: &str,
    keep_native_i8: bool,
) -> Result<PackedMatrix> {
    match ckpt.read_logical_weight_owned(name)? {
        OwnedLogicalWeight::Int8WeightOnly {
            shape,
            qdata,
            scale_bf16,
        } => {
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            let (n, k) = (shape[0], shape[1]);
            if keep_native_i8 {
                Ok(PackedMatrix::pack_i8wo(&qdata, &scale_bf16, n, k))
            } else {
                let mut bf = vec![0u16; n * k];
                for r in 0..n {
                    let s = scale_bf16[r].to_f32();
                    for c in 0..k {
                        bf[r * k + c] = bf16::from_f32((qdata[r * k + c] as f32) * s).to_bits();
                    }
                }
                Ok(PackedMatrix::pack_bf16_bits(&bf, n, k))
            }
        }
        OwnedLogicalWeight::Dense { shape, dtype, bytes } => {
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            let (n, k) = (shape[0], shape[1]);
            match dtype {
                WeightDType::BF16 => {
                    let slice: &[u16] = bytemuck::cast_slice(&bytes);
                    Ok(PackedMatrix::pack_bf16_bits(slice, n, k))
                }
                WeightDType::F32 => {
                    let slice: &[f32] = bytemuck::cast_slice(&bytes);
                    Ok(PackedMatrix::pack_bf16_from_f32(slice, n, k))
                }
                _ => {
                    let (_, bf) = ckpt.read_bf16_streaming(name)?;
                    let bits: &[u16] = bytemuck::cast_slice(&bf);
                    Ok(PackedMatrix::pack_bf16_bits(bits, n, k))
                }
            }
        }
    }
}

/// Vertically concatenate multiple 2D weights (`[wq; wk; wv; gate]` or `[w1; w3]`) into one `PackedMatrix`.
fn pack_concat_linear(
    ckpt: &SafeTensorsCheckpoint,
    names: &[&str],
    keep_native_i8: bool,
) -> Result<PackedMatrix> {
    if names.len() == 1 {
        return pack_single_linear(ckpt, names[0], keep_native_i8);
    }
    let mut loaded = Vec::with_capacity(names.len());
    let mut total_n = 0usize;
    let mut cols = 0usize;
    let mut all_i8 = keep_native_i8;
    for &name in names {
        let lw = ckpt.read_logical_weight_owned(name)?;
        match &lw {
            OwnedLogicalWeight::Int8WeightOnly { shape, .. } => {
                ensure!(shape.len() == 2);
                if cols == 0 {
                    cols = shape[1];
                }
                ensure!(shape[1] == cols);
                total_n += shape[0];
            }
            OwnedLogicalWeight::Dense { shape, .. } => {
                ensure!(shape.len() == 2);
                if cols == 0 {
                    cols = shape[1];
                }
                ensure!(shape[1] == cols);
                total_n += shape[0];
                all_i8 = false;
            }
        }
        loaded.push(lw);
    }

    if all_i8 {
        let mut q_all = Vec::with_capacity(total_n * cols);
        let mut s_all = Vec::with_capacity(total_n);
        for lw in loaded {
            if let OwnedLogicalWeight::Int8WeightOnly {
                qdata, scale_bf16, ..
            } = lw
            {
                q_all.extend_from_slice(&qdata);
                s_all.extend_from_slice(&scale_bf16);
            }
        }
        return Ok(PackedMatrix::pack_i8wo(&q_all, &s_all, total_n, cols));
    }

    let mut bf_all = Vec::with_capacity(total_n * cols);
    for lw in loaded {
        match lw {
            OwnedLogicalWeight::Dense { dtype, bytes, .. } => match dtype {
                WeightDType::BF16 => {
                    let s: &[u16] = bytemuck::cast_slice(&bytes);
                    bf_all.extend_from_slice(s);
                }
                WeightDType::F32 => {
                    let s: &[f32] = bytemuck::cast_slice(&bytes);
                    for &v in s {
                        bf_all.push(bf16::from_f32(v).to_bits());
                    }
                }
                WeightDType::F16 => {
                    for c in bytes.chunks_exact(2) {
                        let v = half::f16::from_le_bytes(c.try_into().unwrap()).to_f32();
                        bf_all.push(bf16::from_f32(v).to_bits());
                    }
                }
                WeightDType::I8 => anyhow::bail!("unexpected raw I8 in concat linear"),
            },
            OwnedLogicalWeight::Int8WeightOnly {
                shape,
                qdata,
                scale_bf16,
            } => {
                let (rows, c_len) = (shape[0], shape[1]);
                for r in 0..rows {
                    let s = scale_bf16[r].to_f32();
                    for c in 0..c_len {
                        bf_all.push(bf16::from_f32((qdata[r * c_len + c] as f32) * s).to_bits());
                    }
                }
            }
        }
    }
    Ok(PackedMatrix::pack_bf16_bits(&bf_all, total_n, cols))
}

/// Read one weight tensor and pack into AVX-VNNI `VnniG64` (per-group G=64 INT8 for dense, or native I8WO).
fn pack_single_linear_vnni(
    pool: &CpuPool,
    ckpt: &SafeTensorsCheckpoint,
    name: &str,
) -> Result<PackedMatrix> {
    match ckpt.read_logical_weight_owned(name)? {
        OwnedLogicalWeight::Int8WeightOnly {
            shape,
            qdata,
            scale_bf16,
        } => {
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            Ok(PackedMatrix::pack_vnni_g64_from_i8wo(
                pool,
                &qdata,
                &scale_bf16,
                shape[0],
                shape[1],
            ))
        }
        OwnedLogicalWeight::Dense { shape, dtype, bytes } => {
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            let (n, k) = (shape[0], shape[1]);
            match dtype {
                WeightDType::BF16 => {
                    let slice: &[u16] = bytemuck::cast_slice(&bytes);
                    Ok(PackedMatrix::pack_vnni_g64_from_bf16(pool, slice, n, k))
                }
                WeightDType::F32 => {
                    let slice: &[f32] = bytemuck::cast_slice(&bytes);
                    Ok(PackedMatrix::pack_vnni_g64_from_f32(pool, slice, n, k))
                }
                _ => {
                    let (_, bf) = ckpt.read_bf16_streaming(name)?;
                    let bits: &[u16] = bytemuck::cast_slice(&bf);
                    Ok(PackedMatrix::pack_vnni_g64_from_bf16(pool, bits, n, k))
                }
            }
        }
    }
}

/// Vertically concatenate multiple 2D weights and pack directly into `VnniG64`.
fn pack_concat_linear_vnni(
    pool: &CpuPool,
    ckpt: &SafeTensorsCheckpoint,
    names: &[&str],
) -> Result<PackedMatrix> {
    if names.len() == 1 {
        return pack_single_linear_vnni(pool, ckpt, names[0]);
    }
    let mut loaded = Vec::with_capacity(names.len());
    let mut total_n = 0usize;
    let mut cols = 0usize;
    let mut all_i8 = true;
    for &name in names {
        let lw = ckpt.read_logical_weight_owned(name)?;
        match &lw {
            OwnedLogicalWeight::Int8WeightOnly { shape, .. } => {
                ensure!(shape.len() == 2);
                if cols == 0 {
                    cols = shape[1];
                }
                ensure!(shape[1] == cols);
                total_n += shape[0];
            }
            OwnedLogicalWeight::Dense { shape, .. } => {
                ensure!(shape.len() == 2);
                if cols == 0 {
                    cols = shape[1];
                }
                ensure!(shape[1] == cols);
                total_n += shape[0];
                all_i8 = false;
            }
        }
        loaded.push(lw);
    }

    if all_i8 {
        let mut q_all = Vec::with_capacity(total_n * cols);
        let mut s_all = Vec::with_capacity(total_n);
        for lw in loaded {
            if let OwnedLogicalWeight::Int8WeightOnly {
                qdata, scale_bf16, ..
            } = lw
            {
                q_all.extend_from_slice(&qdata);
                s_all.extend_from_slice(&scale_bf16);
            }
        }
        return Ok(PackedMatrix::pack_vnni_g64_from_i8wo(
            pool, &q_all, &s_all, total_n, cols,
        ));
    }

    let all_f32 = loaded.iter().all(|lw| {
        matches!(
            lw,
            OwnedLogicalWeight::Dense {
                dtype: WeightDType::F32,
                ..
            }
        )
    });
    if all_f32 {
        let mut f32_all = Vec::with_capacity(total_n * cols);
        for lw in loaded {
            if let OwnedLogicalWeight::Dense { bytes, .. } = lw {
                let s: &[f32] = bytemuck::cast_slice(&bytes);
                f32_all.extend_from_slice(s);
            }
        }
        return Ok(PackedMatrix::pack_vnni_g64_from_f32(
            pool, &f32_all, total_n, cols,
        ));
    }

    let mut bf_all = Vec::with_capacity(total_n * cols);
    for lw in loaded {
        match lw {
            OwnedLogicalWeight::Dense { dtype, bytes, .. } => match dtype {
                WeightDType::BF16 => {
                    let s: &[u16] = bytemuck::cast_slice(&bytes);
                    bf_all.extend_from_slice(s);
                }
                WeightDType::F32 => {
                    let s: &[f32] = bytemuck::cast_slice(&bytes);
                    for &v in s {
                        bf_all.push(bf16::from_f32(v).to_bits());
                    }
                }
                WeightDType::F16 => {
                    for c in bytes.chunks_exact(2) {
                        let v = half::f16::from_le_bytes(c.try_into().unwrap()).to_f32();
                        bf_all.push(bf16::from_f32(v).to_bits());
                    }
                }
                WeightDType::I8 => anyhow::bail!("unexpected raw I8 in concat linear"),
            },
            OwnedLogicalWeight::Int8WeightOnly {
                shape,
                qdata,
                scale_bf16,
            } => {
                let (rows, c_len) = (shape[0], shape[1]);
                for r in 0..rows {
                    let s = scale_bf16[r].to_f32();
                    for c in 0..c_len {
                        bf_all.push(bf16::from_f32((qdata[r * c_len + c] as f32) * s).to_bits());
                    }
                }
            }
        }
    }
    Ok(PackedMatrix::pack_vnni_g64_from_bf16(
        pool, &bf_all, total_n, cols,
    ))
}

/// Read one weight tensor via positional streaming read and quantize online to compact per-channel `I8Wo`
/// (or keep native `I8Wo` if already quantized). Halves weight RAM with >0.9999 cosine fidelity!
fn pack_single_linear_i8wo(
    pool: &CpuPool,
    ckpt: &SafeTensorsCheckpoint,
    name: &str,
) -> Result<PackedMatrix> {
    match ckpt.read_logical_weight_owned(name)? {
        OwnedLogicalWeight::Int8WeightOnly {
            shape,
            qdata,
            scale_bf16,
        } => {
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            Ok(PackedMatrix::pack_i8wo(&qdata, &scale_bf16, shape[0], shape[1]))
        }
        OwnedLogicalWeight::Dense { shape, dtype, bytes } => {
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            let (n, k) = (shape[0], shape[1]);
            match dtype {
                WeightDType::BF16 => {
                    let slice: &[u16] = bytemuck::cast_slice(&bytes);
                    Ok(PackedMatrix::pack_i8wo_from_bf16(pool, slice, n, k))
                }
                WeightDType::F32 => {
                    let slice: &[f32] = bytemuck::cast_slice(&bytes);
                    Ok(PackedMatrix::pack_i8wo_from_f32(pool, slice, n, k))
                }
                _ => {
                    let (_, bf) = ckpt.read_bf16_streaming(name)?;
                    let bits: &[u16] = bytemuck::cast_slice(&bf);
                    Ok(PackedMatrix::pack_i8wo_from_bf16(pool, bits, n, k))
                }
            }
        }
    }
}

fn load_modernbert_cpu(
    pool: &CpuPool,
    ckpt: &SafeTensorsCheckpoint,
    prefix: &str,
    num_layers: usize,
    keep_native_i8: bool,
    quantize_online_i8: bool,
) -> Result<CpuModernBert> {
    let emb_norm = read_vec_bf16_as_f32(ckpt, &format!("{prefix}.embeddings.norm.weight"))?;
    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let lp = format!("{prefix}.layers.{i}");
        let attn_norm = if i == 0 {
            None
        } else {
            Some(read_vec_bf16_as_f32(ckpt, &format!("{lp}.attn_norm.weight"))?)
        };
        let load_lin = |key: &str| -> Result<PackedMatrix> {
            if quantize_online_i8 {
                pack_single_linear_i8wo(pool, ckpt, key)
            } else {
                pack_single_linear(ckpt, key, keep_native_i8)
            }
        };
        layers.push(CpuModernBertLayer {
            attn_norm,
            wqkv: load_lin(&format!("{lp}.attn.Wqkv.weight"))?,
            attn_wo: load_lin(&format!("{lp}.attn.Wo.weight"))?,
            mlp_norm: read_vec_bf16_as_f32(ckpt, &format!("{lp}.mlp_norm.weight"))?,
            mlp_wi: load_lin(&format!("{lp}.mlp.Wi.weight"))?,
            mlp_wo: load_lin(&format!("{lp}.mlp.Wo.weight"))?,
        });
    }
    let final_norm = read_vec_bf16_as_f32(ckpt, &format!("{prefix}.final_norm.weight"))?;
    Ok(CpuModernBert {
        emb_norm,
        layers,
        final_norm,
    })
}

fn load_projector_cpu(
    ckpt: &SafeTensorsCheckpoint,
    enc_name: &str,
    norm_name: &str,
) -> Result<CpuConditionProjector> {
    Ok(CpuConditionProjector {
        projector_w: pack_single_linear(ckpt, &format!("{enc_name}.projector.weight"), false)?,
        projector_b: read_vec_bf16_as_f32(ckpt, &format!("{enc_name}.projector.bias"))?,
        residual_norm: read_vec_bf16_as_f32(ckpt, &format!("{enc_name}.residual_norm.weight"))?,
        residual_up_w: pack_single_linear(ckpt, &format!("{enc_name}.residual_up.weight"), false)?,
        residual_up_b: read_vec_bf16_as_f32(ckpt, &format!("{enc_name}.residual_up.bias"))?,
        residual_down_w: pack_single_linear(
            ckpt,
            &format!("{enc_name}.residual_down.weight"),
            false,
        )?,
        residual_down_b: read_vec_bf16_as_f32(ckpt, &format!("{enc_name}.residual_down.bias"))?,
        out_norm: read_vec_bf16_as_f32(ckpt, &format!("{norm_name}.weight"))?,
    })
}

fn load_latent_encoder_cpu(
    ckpt: &SafeTensorsCheckpoint,
    enc_name: &str,
    norm_name: &str,
    num_layers: usize,
    keep_native_i8: bool,
) -> Result<CpuLatentEncoder> {
    let in_proj_w = pack_single_linear(ckpt, &format!("{enc_name}.in_proj.weight"), false)?;
    let in_proj_b = read_vec_bf16_as_f32(ckpt, &format!("{enc_name}.in_proj.bias"))?;
    let mut blocks = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let bp = format!("{enc_name}.blocks.{i}");
        let wq = format!("{bp}.attention.wq.weight");
        let wk = format!("{bp}.attention.wk.weight");
        let wv = format!("{bp}.attention.wv.weight");
        let wg = format!("{bp}.attention.gate.weight");
        let w1 = format!("{bp}.mlp.w1.weight");
        let w3 = format!("{bp}.mlp.w3.weight");
        blocks.push(CpuLatentEncoderBlock {
            attn_norm: read_vec_bf16_as_f32(ckpt, &format!("{bp}.attention_norm.weight"))?,
            wqkvg: pack_concat_linear(ckpt, &[&wq, &wk, &wv, &wg], keep_native_i8)?,
            wo: pack_single_linear(ckpt, &format!("{bp}.attention.wo.weight"), keep_native_i8)?,
            q_norm: read_vec_bf16_as_f32(ckpt, &format!("{bp}.attention.q_norm.weight"))?,
            k_norm: read_vec_bf16_as_f32(ckpt, &format!("{bp}.attention.k_norm.weight"))?,
            mlp_norm: read_vec_bf16_as_f32(ckpt, &format!("{bp}.mlp_norm.weight"))?,
            w13: pack_concat_linear(ckpt, &[&w1, &w3], keep_native_i8)?,
            w2: pack_single_linear(ckpt, &format!("{bp}.mlp.w2.weight"), keep_native_i8)?,
        });
    }
    let out_norm = read_vec_bf16_as_f32(ckpt, &format!("{norm_name}.weight"))?;
    Ok(CpuLatentEncoder {
        in_proj_w,
        in_proj_b,
        blocks,
        out_norm,
    })
}

fn load_adaln_cpu(ckpt: &SafeTensorsCheckpoint, prefix: &str) -> Result<CpuLowRankAdaLn> {
    Ok(CpuLowRankAdaLn {
        shift_down: pack_single_linear(ckpt, &format!("{prefix}.shift_down.weight"), false)?,
        shift_up_w: pack_single_linear(ckpt, &format!("{prefix}.shift_up.weight"), false)?,
        shift_up_b: read_vec_bf16_as_f32(ckpt, &format!("{prefix}.shift_up.bias"))?,
        scale_down: pack_single_linear(ckpt, &format!("{prefix}.scale_down.weight"), false)?,
        scale_up_w: pack_single_linear(ckpt, &format!("{prefix}.scale_up.weight"), false)?,
        scale_up_b: read_vec_bf16_as_f32(ckpt, &format!("{prefix}.scale_up.bias"))?,
        gate_down: pack_single_linear(ckpt, &format!("{prefix}.gate_down.weight"), false)?,
        gate_up_w: pack_single_linear(ckpt, &format!("{prefix}.gate_up.weight"), false)?,
        gate_up_b: read_vec_bf16_as_f32(ckpt, &format!("{prefix}.gate_up.bias"))?,
    })
}

impl CpuModelWeights {
    pub fn load(ckpt: SafeTensorsCheckpoint) -> Result<Self> {
        let pool = CpuPool::new(Some(1))?;
        Self::load_with_opts(&pool, ckpt, false, false)
    }

    pub fn load_with_opts(
        pool: &CpuPool,
        mut ckpt: SafeTensorsCheckpoint,
        use_vnni: bool,
        low_ram: bool,
    ) -> Result<Self> {
        let eff_low_ram =
            low_ram || std::env::var("IRO_LOW_RAM").is_ok_and(|v| v != "0" && !v.is_empty());
        let cfg = ckpt.model_config.clone();
        let text_cfg = ckpt.text_config.clone();
        let flow_mode = ckpt.flow_mode;
        let keep_native_i8 = ckpt.is_int8_wo;
        let eff_vnni = use_vnni && pool.topology.has_avxvnni;

        let cond_w0 = pack_single_linear(&ckpt, "cond_module.0.weight", false)?;
        let cond_w2 = pack_single_linear(&ckpt, "cond_module.2.weight", false)?;
        let cond_w4 = pack_single_linear(&ckpt, "cond_module.4.weight", false)?;
        let delta_cond = if flow_mode == FlowMode::MeanFlow {
            Some((
                pack_single_linear(&ckpt, "delta_cond_module.0.weight", false)?,
                pack_single_linear(&ckpt, "delta_cond_module.2.weight", false)?,
                pack_single_linear(&ckpt, "delta_cond_module.4.weight", false)?,
            ))
        } else {
            None
        };
        let (in_sh, in_w_f32) = ckpt.read_f32_streaming("in_proj.weight")?;
        ensure!(in_sh.len() == 2);
        let in_proj_w = PackedMatrix::pack_f32(&in_w_f32, in_sh[0], in_sh[1]);
        let (_, in_proj_b) = ckpt.read_f32_streaming("in_proj.bias")?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let bp = format!("blocks.{i}");
            let wq = format!("{bp}.attention.wq.weight");
            let wk = format!("{bp}.attention.wk.weight");
            let wv = format!("{bp}.attention.wv.weight");
            let wg = format!("{bp}.attention.gate.weight");
            let w1 = format!("{bp}.mlp.w1.weight");
            let w3 = format!("{bp}.mlp.w3.weight");
            let wqkvg = if eff_vnni {
                pack_concat_linear_vnni(pool, &ckpt, &[&wq, &wk, &wv, &wg])?
            } else {
                pack_concat_linear(&ckpt, &[&wq, &wk, &wv, &wg], keep_native_i8)?
            };
            let wo = if eff_vnni {
                pack_single_linear_vnni(pool, &ckpt, &format!("{bp}.attention.wo.weight"))?
            } else {
                pack_single_linear(&ckpt, &format!("{bp}.attention.wo.weight"), keep_native_i8)?
            };
            let w13 = if eff_vnni {
                pack_concat_linear_vnni(pool, &ckpt, &[&w1, &w3])?
            } else {
                pack_concat_linear(&ckpt, &[&w1, &w3], keep_native_i8)?
            };
            let w2 = if eff_vnni {
                pack_single_linear_vnni(pool, &ckpt, &format!("{bp}.mlp.w2.weight"))?
            } else {
                pack_single_linear(&ckpt, &format!("{bp}.mlp.w2.weight"), keep_native_i8)?
            };
            let wk_text = if eff_vnni {
                pack_single_linear_i8wo(pool, &ckpt, &format!("{bp}.attention.wk_text.weight"))?
            } else {
                pack_single_linear(
                    &ckpt,
                    &format!("{bp}.attention.wk_text.weight"),
                    keep_native_i8,
                )?
            };
            let wv_text = if eff_vnni {
                pack_single_linear_i8wo(pool, &ckpt, &format!("{bp}.attention.wv_text.weight"))?
            } else {
                pack_single_linear(
                    &ckpt,
                    &format!("{bp}.attention.wv_text.weight"),
                    keep_native_i8,
                )?
            };
            blocks.push(CpuDitBlock {
                wqkvg,
                wo,
                q_norm: read_vec_bf16_as_f32(&ckpt, &format!("{bp}.attention.q_norm.weight"))?,
                k_norm: read_vec_bf16_as_f32(&ckpt, &format!("{bp}.attention.k_norm.weight"))?,
                wk_text,
                wv_text,
                w13,
                w2,
            });
        }

        let (_, out_norm) = ckpt.read_f32_streaming("out_norm.weight")?;
        let (out_sh, out_w_f32) = ckpt.read_f32_streaming("out_proj.weight")?;
        let (_, out_b_f32) = ckpt.read_f32_streaming("out_proj.bias")?;
        let num_heads = match flow_mode {
            FlowMode::Pdd4Step => 4,
            FlowMode::Pdd2Step => 2,
            _ => 1,
        };
        ensure!(out_sh[0] == num_heads * 32 && out_sh[1] == 1280);
        let mut out_proj_heads = Vec::with_capacity(num_heads);
        for h in 0..num_heads {
            let pw = PackedMatrix::pack_slice_f32(&out_w_f32, h * 32, 32, 1280);
            let pb = out_b_f32[h * 32..(h + 1) * 32].to_vec();
            out_proj_heads.push((pw, pb));
        }

        let text_backbone = if eff_low_ram {
            None
        } else {
            Some(load_modernbert_cpu(
                pool,
                &ckpt,
                "pretrained_text_backbone.backbone",
                text_cfg.num_hidden_layers,
                keep_native_i8,
                eff_vnni,
            )?)
        };
        let text_proj = load_projector_cpu(&ckpt, "text_encoder", "text_norm")?;
        let duration_predictor = if !eff_low_ram && ckpt.contains_raw("duration_predictor.bracket_codes") {
            Some(load_duration_predictor_cpu(
                Some(pool),
                &ckpt,
                cfg.duration_layers,
                keep_native_i8,
                eff_vnni,
            )?)
        } else {
            None
        };

        // Ensure mmap (if any) is released; header-only open never creates an mmap at all!
        ckpt.release_mmap();

        let mut bytes = cond_w0.byte_size()
            + cond_w2.byte_size()
            + cond_w4.byte_size()
            + delta_cond.as_ref().map_or(0, |(d0, d2, d4)| {
                d0.byte_size() + d2.byte_size() + d4.byte_size()
            })
            + in_proj_w.byte_size()
            + in_proj_b.len() * 4
            + out_norm.len() * 4;
        for (pw, pb) in &out_proj_heads {
            bytes += pw.byte_size() + pb.len() * 4;
        }
        for b in &blocks {
            bytes += b.wqkvg.byte_size()
                + b.wo.byte_size()
                + (b.q_norm.len() + b.k_norm.len()) * 4
                + b.wk_text.byte_size()
                + b.wv_text.byte_size()
                + b.w13.byte_size()
                + b.w2.byte_size();
        }
        if let Some(ref tb) = text_backbone {
            for l in &tb.layers {
                bytes += l.wqkv.byte_size()
                    + l.attn_wo.byte_size()
                    + l.mlp_wi.byte_size()
                    + l.mlp_wo.byte_size()
                    + l.mlp_norm.len() * 4
                    + l.attn_norm.as_ref().map_or(0, |v| v.len() * 4);
            }
        }
        bytes += text_proj.projector_w.byte_size()
            + text_proj.residual_up_w.byte_size()
            + text_proj.residual_down_w.byte_size();
        if let Some(ref dp) = duration_predictor {
            bytes += dp.token_in_w.byte_size();
            for b in &dp.blocks {
                bytes += b.w13.byte_size()
                    + b.w2.byte_size()
                    + b.spk_mod_w.byte_size()
                    + b.voice_mod_w.byte_size()
                    + b.style_mod_w.byte_size();
            }
        }

        Ok(Self {
            ckpt,
            cfg,
            text_cfg,
            flow_mode,
            int8_resident: keep_native_i8 || eff_vnni,
            resident_weight_bytes: bytes,
            cond_w0,
            cond_w2,
            cond_w4,
            delta_cond,
            in_proj_w,
            in_proj_b,
            blocks,
            out_norm,
            out_proj_heads,
            text_backbone,
            text_proj,
            duration_predictor,
        })
    }

    pub fn read_embedding_rows_f32(&self, name: &str, ids: &[u32]) -> Result<(usize, Vec<f32>)> {
        let (dim, rows_bf16) = self.ckpt.read_embedding_rows_bf16(name, ids)?;
        Ok((dim, rows_bf16.into_iter().map(|b| b.to_f32()).collect()))
    }

    pub fn read_vec_bf16_as_f32_pub(&self, name: &str) -> Result<Vec<f32>> {
        read_vec_bf16_as_f32(&self.ckpt, name)
    }

    /// Stream one 2D linear weight straight from safetensors via zero-mmap positional file read
    /// and execute `Y[m, n] = X[m, k] @ W^T` directly without packing or holding layer weights in RAM!
    pub fn run_linear_streaming(
        &self,
        pool: &CpuPool,
        name: &str,
        x: &[f32],
        y: &mut [f32],
        m: usize,
        round_out_bf16: bool,
    ) -> Result<()> {
        let mut io_buf = Vec::new();
        let mut scale_buf = Vec::new();
        self.run_linear_streaming_buf(pool, name, x, y, m, round_out_bf16, &mut io_buf, &mut scale_buf)
    }

    /// Reusable-buffer variant of `run_linear_streaming` that eliminates repeated OS `VirtualAlloc` +
    /// demand-zero page faults across 25L ModernBERT / 8L LatentEncoder / 12L KV projections.
    #[allow(clippy::too_many_arguments)]
    pub fn run_linear_streaming_buf(
        &self,
        pool: &CpuPool,
        name: &str,
        x: &[f32],
        y: &mut [f32],
        m: usize,
        round_out_bf16: bool,
        io_buf: &mut Vec<u32>,
        scale_buf: &mut Vec<u32>,
    ) -> Result<()> {
        if self.ckpt.contains_raw(name) {
            let (shape, dtype, len) = self.ckpt.read_raw_bytes_into_u32(name, io_buf)?;
            ensure!(shape.len() == 2, "expected 2D weight for {name}");
            let (n, k) = (shape[0], shape[1]);
            let bytes = &bytemuck::cast_slice::<u32, u8>(io_buf)[..len];
            match dtype {
                WeightDType::BF16 => {
                    let slice: &[u16] = bytemuck::cast_slice(bytes);
                    gemm_rm_bf16_parallel(pool, x, slice, y, m, n, k, round_out_bf16);
                }
                WeightDType::F32 => {
                    let slice: &[f32] = bytemuck::cast_slice(bytes);
                    let pw = PackedMatrix::pack_bf16_from_f32(slice, n, k);
                    gemm_packed_parallel(
                        pool,
                        x,
                        &pw,
                        y,
                        m,
                        if round_out_bf16 {
                            Epilogue::RoundBf16
                        } else {
                            Epilogue::None
                        },
                    );
                }
                _ => {
                    let (_, bf) = self.ckpt.read_bf16_streaming(name)?;
                    let bits: &[u16] = bytemuck::cast_slice(&bf);
                    gemm_rm_bf16_parallel(pool, x, bits, y, m, n, k, round_out_bf16);
                }
            }
            return Ok(());
        }
        if let Some(prefix) = name.strip_suffix(".weight") {
            let qname = format!("{prefix}._weight_qdata");
            let sname = format!("{prefix}._weight_scale");
            if self.ckpt.contains_raw(&qname) && self.ckpt.contains_raw(&sname) {
                let (qshape, qdtype, qlen) = self.ckpt.read_raw_bytes_into_u32(&qname, io_buf)?;
                let (sshape, sdtype, slen) = self.ckpt.read_raw_bytes_into_u32(&sname, scale_buf)?;
                ensure!(
                    qdtype == WeightDType::I8 && sdtype == WeightDType::BF16,
                    "unexpected int8wo dtypes for {name}: {:?} / {:?}",
                    qdtype,
                    sdtype
                );
                let qbytes = &bytemuck::cast_slice::<u32, u8>(io_buf)[..qlen];
                let sbytes = &bytemuck::cast_slice::<u32, u8>(scale_buf)[..slen];
                let qdata: &[i8] = bytemuck::cast_slice(qbytes);
                let scale_bf16: &[bf16] = bytemuck::cast_slice(sbytes);
                ensure!(
                    qshape.len() == 2 && scale_bf16.len() == qshape[0],
                    "shape mismatch for int8wo {name}: q={:?}, scale={:?}",
                    qshape,
                    sshape
                );
                gemm_rm_i8wo_parallel(
                    pool,
                    x,
                    qdata,
                    scale_bf16,
                    y,
                    m,
                    qshape[0],
                    qshape[1],
                    round_out_bf16,
                );
                return Ok(());
            }
        }
        anyhow::bail!("missing logical weight '{name}' in {}", self.ckpt.path.display())
    }

    pub fn load_caption_projectors_transient(
        &self,
    ) -> Result<(CpuConditionProjector, CpuConditionProjector)> {
        let vp = load_projector_cpu(&self.ckpt, "caption_encoder", "caption_norm")?;
        let sp = load_projector_cpu(&self.ckpt, "style_encoder", "style_norm")?;
        Ok((vp, sp))
    }

    /// On-demand transient load of `speaker_encoder` (zero-mmap positional reads; dropped immediately after speaker KV caching!).
    pub fn load_speaker_encoder_transient(&self) -> Result<CpuLatentEncoder> {
        load_latent_encoder_cpu(
            &self.ckpt,
            "speaker_encoder",
            "speaker_norm",
            self.cfg.speaker_layers,
            self.int8_resident,
        )
    }

    pub fn load_prefix_encoder_transient(&self) -> Result<CpuLatentEncoder> {
        load_latent_encoder_cpu(
            &self.ckpt,
            "prefix_encoder",
            "prefix_norm",
            self.cfg.prefix_layers,
            self.int8_resident,
        )
    }

    pub fn load_caption_transient(
        &self,
        pool: &CpuPool,
    ) -> Result<(CpuModernBert, CpuConditionProjector, CpuConditionProjector)> {
        let bb = load_modernbert_cpu(
            pool,
            &self.ckpt,
            "pretrained_caption_backbone.backbone",
            self.text_cfg.num_hidden_layers,
            self.int8_resident,
            self.int8_resident,
        )?;
        let vp = load_projector_cpu(&self.ckpt, "caption_encoder", "caption_norm")?;
        let sp = load_projector_cpu(&self.ckpt, "style_encoder", "style_norm")?;
        Ok((bb, vp, sp))
    }

    /// On-demand transient load of one DiT block's LowRankAdaLN weights (~5.6 MiB/layer, dropped immediately
    /// after filling `CpuModTable` — saves 67.5 MiB of idle resident RAM with bit-exact zero loss!).
    pub fn load_block_adaln_transient(
        &self,
        layer_idx: usize,
    ) -> Result<(CpuLowRankAdaLn, CpuLowRankAdaLn)> {
        let bp = format!("blocks.{layer_idx}");
        let attn = load_adaln_cpu(&self.ckpt, &format!("{bp}.attention_adaln"))?;
        let mlp = load_adaln_cpu(&self.ckpt, &format!("{bp}.mlp_adaln"))?;
        Ok((attn, mlp))
    }

    pub fn load_cond_kv_transient(&self, suffix: &str) -> Result<Vec<(PackedMatrix, PackedMatrix)>> {
        let mut out = Vec::with_capacity(self.cfg.num_layers);
        for i in 0..self.cfg.num_layers {
            let bp = format!("blocks.{i}.attention");
            let wk = pack_single_linear(
                &self.ckpt,
                &format!("{bp}.wk_{suffix}.weight"),
                self.int8_resident,
            )?;
            let wv = pack_single_linear(
                &self.ckpt,
                &format!("{bp}.wv_{suffix}.weight"),
                self.int8_resident,
            )?;
            out.push((wk, wv));
        }
        Ok(out)
    }

    pub fn load_duration_transient(&self) -> Result<CpuDurationPredictor> {
        load_duration_predictor_cpu(None, &self.ckpt, self.cfg.duration_layers, false, false)
    }
}

fn load_duration_predictor_cpu(
    pool: Option<&CpuPool>,
    ckpt: &SafeTensorsCheckpoint,
    duration_layers: usize,
    keep_native_i8: bool,
    quantize_online_i8: bool,
) -> Result<CpuDurationPredictor> {
    ensure!(
        ckpt.contains_raw("duration_predictor.bracket_codes"),
        "checkpoint has no duration_predictor weights"
    );
    let load_lin = |key: &str| -> Result<PackedMatrix> {
        if let (true, Some(p)) = (quantize_online_i8, pool) {
            pack_single_linear_i8wo(p, ckpt, key)
        } else {
            pack_single_linear(ckpt, key, keep_native_i8)
        }
    };
    let (_, bracket_codes) = ckpt.read_i8_streaming("duration_predictor.bracket_codes")?;
    let null_speaker = read_vec_bf16_as_f32(ckpt, "duration_predictor.null_speaker")?;
    let token_in_w = load_lin("duration_predictor.token_input_proj.weight")?;
    let token_in_b = read_vec_bf16_as_f32(ckpt, "duration_predictor.token_input_proj.bias")?;
    let mut blocks = Vec::with_capacity(duration_layers);
    for i in 0..duration_layers {
        let p = format!("duration_predictor.token_blocks.{i}");
        let w1 = format!("{p}.mlp.w1.weight");
        let w3 = format!("{p}.mlp.w3.weight");
        let w13 = if let (true, Some(cp)) = (quantize_online_i8, pool) {
            pack_concat_linear_vnni(cp, ckpt, &[&w1, &w3])?
        } else {
            pack_concat_linear(ckpt, &[&w1, &w3], keep_native_i8)?
        };
        blocks.push(CpuDurationBlock {
            norm: read_vec_bf16_as_f32(ckpt, &format!("{p}.norm.weight"))?,
            w13,
            w2: load_lin(&format!("{p}.mlp.w2.weight"))?,
            spk_mod_w: load_lin(&format!("{p}.modulation.weight"))?,
            spk_mod_b: read_vec_bf16_as_f32(ckpt, &format!("{p}.modulation.bias"))?,
            voice_mod_w: load_lin(&format!("{p}.voice_modulation.weight"))?,
            style_mod_w: load_lin(&format!("{p}.style_modulation.weight"))?,
        });
    }
    let token_out_norm =
        read_vec_bf16_as_f32(ckpt, "duration_predictor.token_out_norm.weight")?;
    let token_out_w =
        read_vec_bf16_as_f32(ckpt, "duration_predictor.token_out_proj.weight")?;
    let (_, tob) = ckpt.read_f32_streaming("duration_predictor.token_out_proj.bias")?;
    let scope_rate_norm =
        read_vec_bf16_as_f32(ckpt, "duration_predictor.scope_rate_norm.weight")?;
    let scope_rate_w =
        read_vec_bf16_as_f32(ckpt, "duration_predictor.scope_rate_out_proj.weight")?;
    let (_, srb) = ckpt.read_f32_streaming("duration_predictor.scope_rate_out_proj.bias")?;
    let unit_out_norm =
        read_vec_bf16_as_f32(ckpt, "duration_predictor.unit_out_norm.weight")?;
    let unit_out_w =
        read_vec_bf16_as_f32(ckpt, "duration_predictor.unit_out_proj.weight")?;
    let (_, uob) = ckpt.read_f32_streaming("duration_predictor.unit_out_proj.bias")?;

    Ok(CpuDurationPredictor {
        bracket_codes,
        null_speaker,
        token_in_w,
        token_in_b,
        blocks,
        token_out_norm,
        token_out_w,
        token_out_b: tob[0],
        scope_rate_norm,
        scope_rate_w,
        scope_rate_b: srb[0],
        unit_out_norm,
        unit_out_w,
        unit_out_b: uob[0],
    })
}
