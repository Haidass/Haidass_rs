//! CPU Condition Encoders: ModernBERT (25L), LatentEncoder (8L), and DurationPredictor (3L).

use crate::gemm_kernel::{gemm_packed_parallel, Epilogue};
use crate::math::{
    add_bf16_inplace, affine_mod_bf16, attention_multi_span_parallel, encoder_qk_norm_rope_bf16,
    gated_residual_bf16, geglu_merged_bf16_parallel, layernorm_rows_bf16, modernbert_rope_qkv_bf16,
    rmsnorm_rows_bf16, round_bf16, round_bf16_slice, silu_bf16_inplace, swiglu_merged_bf16_parallel,
};
use crate::pool::CpuPool;
use crate::weights::{
    CpuConditionProjector, CpuLatentEncoder, CpuModelWeights, CpuModernBert,
};
use anyhow::{ensure, Result};
use iro_model::{build_duration_token_layout, TextBackboneConfig};

/// Run 25-layer ModernBERT + ConditionProjector + final RMSNorm -> `[seq_len, 512]` f32 (BF16-rounded).
pub fn encode_modernbert_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    backbone: &CpuModernBert,
    proj: &CpuConditionProjector,
    emb_key: &str,
    ids: &[u32],
    text_cfg: &TextBackboneConfig,
) -> Result<Vec<f32>> {
    ensure!(!ids.is_empty(), "empty token sequence");
    let s = ids.len();
    let d = text_cfg.hidden_size; // 768
    let eps = text_cfg.norm_eps;
    let norm_eps = weights.cfg.norm_eps;

    let (edim, mut x) = weights.read_embedding_rows_f32(emb_key, ids)?;
    ensure!(edim == d, "embedding dim mismatch");

    let mut h = vec![0.0f32; s * d];
    let mut qkv = vec![0.0f32; s * 3 * d];
    let mut q = vec![0.0f32; s * d];
    let mut k = vec![0.0f32; s * d];
    let mut v = vec![0.0f32; s * d];
    let mut attn_out = vec![0.0f32; s * d];
    let mut proj_out = vec![0.0f32; s * d];
    let mut wi_out = vec![0.0f32; s * 6144];
    let mut geglu_out = vec![0.0f32; s * 3072];

    layernorm_rows_bf16(&x, &backbone.emb_norm, &mut h, s, d, eps);
    std::mem::swap(&mut x, &mut h);

    for (i, layer) in backbone.layers.iter().enumerate() {
        let attn_in: &[f32] = if let Some(an) = &layer.attn_norm {
            layernorm_rows_bf16(&x, an, &mut h, s, d, eps);
            &h
        } else {
            &x
        };
        let theta = text_cfg.layer_rope_theta(i);
        let window = text_cfg.layer_window_half(i);

        gemm_packed_parallel(pool, attn_in, &layer.wqkv, &mut qkv, s, Epilogue::RoundBf16);
        modernbert_rope_qkv_bf16(&qkv, &mut q, &mut k, &mut v, s, theta);
        attention_multi_span_parallel(
            pool,
            &q,
            &k,
            &v,
            &[],
            None,
            None,
            &mut attn_out,
            1,
            12,
            s,
            window,
        );
        gemm_packed_parallel(pool, &attn_out, &layer.attn_wo, &mut proj_out, s, Epilogue::RoundBf16);
        add_bf16_inplace(&mut x, &proj_out);

        layernorm_rows_bf16(&x, &layer.mlp_norm, &mut h, s, d, eps);
        gemm_packed_parallel(pool, &h, &layer.mlp_wi, &mut wi_out, s, Epilogue::RoundBf16);
        geglu_merged_bf16_parallel(pool, &wi_out, &mut geglu_out, s, 3072);
        gemm_packed_parallel(pool, &geglu_out, &layer.mlp_wo, &mut proj_out, s, Epilogue::RoundBf16);
        add_bf16_inplace(&mut x, &proj_out);
    }

    layernorm_rows_bf16(&x, &backbone.final_norm, &mut h, s, d, eps);
    std::mem::swap(&mut x, &mut h);

    // PretrainedConditionProjector: projector(x) + residual_down(silu(residual_up(RMSNorm(x))))
    let out_dim = weights.cfg.text_dim; // 512
    let mut projected = vec![0.0f32; s * out_dim];
    let mut res_up = vec![0.0f32; s * 1024];
    let mut res_down = vec![0.0f32; s * out_dim];
    let mut final_out = vec![0.0f32; s * out_dim];

    gemm_packed_parallel(
        pool,
        &x,
        &proj.projector_w,
        &mut projected,
        s,
        Epilogue::BiasRoundBf16(&proj.projector_b),
    );
    rmsnorm_rows_bf16(&x, Some(&proj.residual_norm), &mut h, s, d, norm_eps);
    gemm_packed_parallel(
        pool,
        &h,
        &proj.residual_up_w,
        &mut res_up,
        s,
        Epilogue::BiasRoundBf16(&proj.residual_up_b),
    );
    silu_bf16_inplace(&mut res_up);
    gemm_packed_parallel(
        pool,
        &res_up,
        &proj.residual_down_w,
        &mut res_down,
        s,
        Epilogue::BiasRoundBf16(&proj.residual_down_b),
    );
    add_bf16_inplace(&mut projected, &res_down);
    rmsnorm_rows_bf16(
        &projected,
        Some(&proj.out_norm),
        &mut final_out,
        s,
        out_dim,
        norm_eps,
    );
    Ok(final_out)
}

/// Zero-resident-RAM layer-by-layer streaming ModernBERT (25L) + ConditionProjector.
/// Streams ONE weight tensor at a time directly from safetensors (peak transient RAM <= 9.4 MiB,
/// 0 MiB permanent RAM, 100% strict BF16 accuracy!).
pub fn encode_modernbert_streaming_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    prefix: &str,
    proj: &CpuConditionProjector,
    emb_key: &str,
    ids: &[u32],
    text_cfg: &TextBackboneConfig,
) -> Result<Vec<f32>> {
    ensure!(!ids.is_empty(), "empty token sequence");
    let s = ids.len();
    let d = text_cfg.hidden_size; // 768
    let eps = text_cfg.norm_eps;
    let norm_eps = weights.cfg.norm_eps;

    let (edim, mut x) = weights.read_embedding_rows_f32(emb_key, ids)?;
    ensure!(edim == d, "embedding dim mismatch");

    let mut h = vec![0.0f32; s * d];
    let mut qkv = vec![0.0f32; s * 3 * d];
    let mut q = vec![0.0f32; s * d];
    let mut k = vec![0.0f32; s * d];
    let mut v = vec![0.0f32; s * d];
    let mut attn_out = vec![0.0f32; s * d];
    let mut proj_out = vec![0.0f32; s * d];
    let mut wi_out = vec![0.0f32; s * 6144];
    let mut geglu_out = vec![0.0f32; s * 3072];

    let emb_norm = weights.read_vec_bf16_as_f32_pub(&format!("{prefix}.embeddings.norm.weight"))?;
    layernorm_rows_bf16(&x, &emb_norm, &mut h, s, d, eps);
    std::mem::swap(&mut x, &mut h);

    // Reusable 4-byte-aligned streaming IO buffer (allocated once <= 9.4 MiB, eliminates 100x VirtualAlloc!)
    let mut io_buf: Vec<u32> = Vec::with_capacity((6144 * 768 * 2) / 4);
    let mut scale_buf: Vec<u32> = Vec::with_capacity(6144);

    for i in 0..text_cfg.num_hidden_layers {
        let lp = format!("{prefix}.layers.{i}");
        let attn_in: &[f32] = if i > 0 {
            let an = weights.read_vec_bf16_as_f32_pub(&format!("{lp}.attn_norm.weight"))?;
            layernorm_rows_bf16(&x, &an, &mut h, s, d, eps);
            &h
        } else {
            &x
        };
        let theta = text_cfg.layer_rope_theta(i);
        let window = text_cfg.layer_window_half(i);

        weights.run_linear_streaming_buf(pool, &format!("{lp}.attn.Wqkv.weight"), attn_in, &mut qkv, s, true, &mut io_buf, &mut scale_buf)?;
        modernbert_rope_qkv_bf16(&qkv, &mut q, &mut k, &mut v, s, theta);
        attention_multi_span_parallel(
            pool, &q, &k, &v, &[], None, None, &mut attn_out, 1, 12, s, window,
        );
        weights.run_linear_streaming_buf(pool, &format!("{lp}.attn.Wo.weight"), &attn_out, &mut proj_out, s, true, &mut io_buf, &mut scale_buf)?;
        add_bf16_inplace(&mut x, &proj_out);

        let mlp_norm = weights.read_vec_bf16_as_f32_pub(&format!("{lp}.mlp_norm.weight"))?;
        layernorm_rows_bf16(&x, &mlp_norm, &mut h, s, d, eps);
        weights.run_linear_streaming_buf(pool, &format!("{lp}.mlp.Wi.weight"), &h, &mut wi_out, s, true, &mut io_buf, &mut scale_buf)?;
        geglu_merged_bf16_parallel(pool, &wi_out, &mut geglu_out, s, 3072);
        weights.run_linear_streaming_buf(pool, &format!("{lp}.mlp.Wo.weight"), &geglu_out, &mut proj_out, s, true, &mut io_buf, &mut scale_buf)?;
        add_bf16_inplace(&mut x, &proj_out);
    }

    let final_norm = weights.read_vec_bf16_as_f32_pub(&format!("{prefix}.final_norm.weight"))?;
    layernorm_rows_bf16(&x, &final_norm, &mut h, s, d, eps);
    std::mem::swap(&mut x, &mut h);

    let out_dim = weights.cfg.text_dim; // 512
    let mut projected = vec![0.0f32; s * out_dim];
    let mut res_up = vec![0.0f32; s * 1024];
    let mut res_down = vec![0.0f32; s * out_dim];
    let mut final_out = vec![0.0f32; s * out_dim];

    gemm_packed_parallel(pool, &x, &proj.projector_w, &mut projected, s, Epilogue::BiasRoundBf16(&proj.projector_b));
    rmsnorm_rows_bf16(&x, Some(&proj.residual_norm), &mut h, s, d, norm_eps);
    gemm_packed_parallel(pool, &h, &proj.residual_up_w, &mut res_up, s, Epilogue::BiasRoundBf16(&proj.residual_up_b));
    silu_bf16_inplace(&mut res_up);
    gemm_packed_parallel(pool, &res_up, &proj.residual_down_w, &mut res_down, s, Epilogue::BiasRoundBf16(&proj.residual_down_b));
    add_bf16_inplace(&mut projected, &res_down);
    rmsnorm_rows_bf16(&projected, Some(&proj.out_norm), &mut final_out, s, out_dim, norm_eps);
    Ok(final_out)
}

/// Encode patched codec latents `[frames, 32]` FP32 via 8-layer `LatentEncoder` ->
/// `([num_patches (+1 if prepend_mean), 768] BF16-rounded f32, num_tokens)`.
pub fn encode_latent_sequence_cpu(
    pool: &CpuPool,
    enc: &CpuLatentEncoder,
    latent_f32: &[f32],
    frames: usize,
    patch_size: usize,
    norm_eps: f32,
    prepend_mean: bool,
) -> Result<(Vec<f32>, usize)> {
    ensure!(frames > 0 && latent_f32.len() == frames * 32, "latent shape mismatch");
    let num_patches = frames.div_ceil(patch_size);
    let d = 768usize;
    let mlp_h = 1996usize;
    let in_dim = 32 * patch_size; // 128

    // Round latent to BF16 and zero-pad to multiple of patch_size
    let mut patched = vec![0.0f32; num_patches * in_dim];
    for f in 0..frames {
        let dst_off = f * 32;
        let src_off = f * 32;
        for c in 0..32 {
            patched[dst_off + c] = round_bf16(latent_f32[src_off + c]);
        }
    }

    let mut x = vec![0.0f32; num_patches * d];
    gemm_packed_parallel(
        pool,
        &patched,
        &enc.in_proj_w,
        &mut x,
        num_patches,
        Epilogue::Bias(&enc.in_proj_b),
    );
    for v in &mut x {
        *v = round_bf16(round_bf16(*v) * (1.0 / 6.0));
    }

    let mut h = vec![0.0f32; num_patches * d];
    let mut qkvg = vec![0.0f32; num_patches * 4 * d];
    let mut q = vec![0.0f32; num_patches * d];
    let mut k = vec![0.0f32; num_patches * d];
    let mut v = vec![0.0f32; num_patches * d];
    let mut gate = vec![0.0f32; num_patches * d];
    let mut attn_out = vec![0.0f32; num_patches * d];
    let mut proj_out = vec![0.0f32; num_patches * d];
    let mut w13_out = vec![0.0f32; num_patches * 2 * mlp_h];
    let mut swiglu_out = vec![0.0f32; num_patches * mlp_h];

    for block in &enc.blocks {
        rmsnorm_rows_bf16(&x, Some(&block.attn_norm), &mut h, num_patches, d, norm_eps);
        gemm_packed_parallel(pool, &h, &block.wqkvg, &mut qkvg, num_patches, Epilogue::RoundBf16);
        encoder_qk_norm_rope_bf16(
            &qkvg,
            &block.q_norm,
            &block.k_norm,
            &mut q,
            &mut k,
            &mut v,
            &mut gate,
            num_patches,
            norm_eps,
        );
        attention_multi_span_parallel(
            pool,
            &q,
            &k,
            &v,
            &[],
            None,
            Some(&gate),
            &mut attn_out,
            1,
            12,
            num_patches,
            0,
        );
        gemm_packed_parallel(pool, &attn_out, &block.wo, &mut proj_out, num_patches, Epilogue::RoundBf16);
        add_bf16_inplace(&mut x, &proj_out);

        rmsnorm_rows_bf16(&x, Some(&block.mlp_norm), &mut h, num_patches, d, norm_eps);
        gemm_packed_parallel(pool, &h, &block.w13, &mut w13_out, num_patches, Epilogue::RoundBf16);
        swiglu_merged_bf16_parallel(pool, &w13_out, &mut swiglu_out, num_patches, mlp_h);
        gemm_packed_parallel(pool, &swiglu_out, &block.w2, &mut proj_out, num_patches, Epilogue::RoundBf16);
        add_bf16_inplace(&mut x, &proj_out);
    }

    rmsnorm_rows_bf16(&x, Some(&enc.out_norm), &mut h, num_patches, d, norm_eps);
    if prepend_mean {
        let mut out = vec![0.0f32; (num_patches + 1) * d];
        let inv = 1.0 / (num_patches as f32);
        for c in 0..d {
            let mut sum = 0.0f32;
            for r in 0..num_patches {
                sum += h[r * d + c];
            }
            out[c] = round_bf16(sum * inv);
        }
        out[d..].copy_from_slice(&h);
        Ok((out, num_patches + 1))
    } else {
        Ok((h, num_patches))
    }
}

/// Zero-pack layer-by-layer streaming 8L `LatentEncoder` (`speaker_encoder` / `prefix_encoder`).
/// Eliminates the 121 MiB transient weight allocation AND single-threaded packing on short/medium refs!
#[allow(clippy::too_many_arguments)]
pub fn encode_latent_sequence_streaming_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    enc_name: &str,
    norm_name: &str,
    num_layers: usize,
    latent_f32: &[f32],
    frames: usize,
    patch_size: usize,
    norm_eps: f32,
    prepend_mean: bool,
) -> Result<(Vec<f32>, usize)> {
    ensure!(frames > 0 && latent_f32.len() == frames * 32, "latent shape mismatch");
    let num_patches = frames.div_ceil(patch_size);
    let d = 768usize;
    let mlp_h = 1996usize;
    let in_dim = 32 * patch_size; // 128

    let mut patched = vec![0.0f32; num_patches * in_dim];
    for f in 0..frames {
        let off = f * 32;
        for c in 0..32 {
            patched[off + c] = round_bf16(latent_f32[off + c]);
        }
    }

    let in_proj_b = weights.read_vec_bf16_as_f32_pub(&format!("{enc_name}.in_proj.bias"))?;
    let mut io_buf: Vec<u32> = Vec::with_capacity((mlp_h * d * 2) / 4);
    let mut scale_buf: Vec<u32> = Vec::with_capacity(mlp_h);
    let mut x = vec![0.0f32; num_patches * d];
    weights.run_linear_streaming_buf(
        pool,
        &format!("{enc_name}.in_proj.weight"),
        &patched,
        &mut x,
        num_patches,
        false,
        &mut io_buf,
        &mut scale_buf,
    )?;
    for r in 0..num_patches {
        for c in 0..d {
            x[r * d + c] = round_bf16(round_bf16(x[r * d + c] + in_proj_b[c]) * (1.0 / 6.0));
        }
    }

    let mut h = vec![0.0f32; num_patches * d];
    let mut qkvg = vec![0.0f32; num_patches * 4 * d];
    let mut tmp_d = vec![0.0f32; num_patches * d];
    let mut q = vec![0.0f32; num_patches * d];
    let mut k = vec![0.0f32; num_patches * d];
    let mut v = vec![0.0f32; num_patches * d];
    let mut gate = vec![0.0f32; num_patches * d];
    let mut attn_out = vec![0.0f32; num_patches * d];
    let mut proj_out = vec![0.0f32; num_patches * d];
    let mut w13_out = vec![0.0f32; num_patches * 2 * mlp_h];
    let mut tmp_h = vec![0.0f32; num_patches * mlp_h];
    let mut swiglu_out = vec![0.0f32; num_patches * mlp_h];

    for i in 0..num_layers {
        let bp = format!("{enc_name}.blocks.{i}");
        let attn_norm = weights.read_vec_bf16_as_f32_pub(&format!("{bp}.attention_norm.weight"))?;
        rmsnorm_rows_bf16(&x, Some(&attn_norm), &mut h, num_patches, d, norm_eps);

        for (slot, sub) in ["wq", "wk", "wv", "gate"].iter().enumerate() {
            weights.run_linear_streaming_buf(
                pool,
                &format!("{bp}.attention.{sub}.weight"),
                &h,
                &mut tmp_d,
                num_patches,
                true,
                &mut io_buf,
                &mut scale_buf,
            )?;
            for r in 0..num_patches {
                qkvg[r * 4 * d + slot * d..r * 4 * d + (slot + 1) * d]
                    .copy_from_slice(&tmp_d[r * d..(r + 1) * d]);
            }
        }
        let q_norm = weights.read_vec_bf16_as_f32_pub(&format!("{bp}.attention.q_norm.weight"))?;
        let k_norm = weights.read_vec_bf16_as_f32_pub(&format!("{bp}.attention.k_norm.weight"))?;
        encoder_qk_norm_rope_bf16(
            &qkvg,
            &q_norm,
            &k_norm,
            &mut q,
            &mut k,
            &mut v,
            &mut gate,
            num_patches,
            norm_eps,
        );
        attention_multi_span_parallel(
            pool,
            &q,
            &k,
            &v,
            &[],
            None,
            Some(&gate),
            &mut attn_out,
            1,
            12,
            num_patches,
            0,
        );
        weights.run_linear_streaming_buf(
            pool,
            &format!("{bp}.attention.wo.weight"),
            &attn_out,
            &mut proj_out,
            num_patches,
            true,
            &mut io_buf,
            &mut scale_buf,
        )?;
        add_bf16_inplace(&mut x, &proj_out);

        let mlp_norm = weights.read_vec_bf16_as_f32_pub(&format!("{bp}.mlp_norm.weight"))?;
        rmsnorm_rows_bf16(&x, Some(&mlp_norm), &mut h, num_patches, d, norm_eps);
        for (slot, sub) in ["w1", "w3"].iter().enumerate() {
            weights.run_linear_streaming_buf(
                pool,
                &format!("{bp}.mlp.{sub}.weight"),
                &h,
                &mut tmp_h,
                num_patches,
                true,
                &mut io_buf,
                &mut scale_buf,
            )?;
            for r in 0..num_patches {
                w13_out[r * 2 * mlp_h + slot * mlp_h..r * 2 * mlp_h + (slot + 1) * mlp_h]
                    .copy_from_slice(&tmp_h[r * mlp_h..(r + 1) * mlp_h]);
            }
        }
        swiglu_merged_bf16_parallel(pool, &w13_out, &mut swiglu_out, num_patches, mlp_h);
        weights.run_linear_streaming_buf(
            pool,
            &format!("{bp}.mlp.w2.weight"),
            &swiglu_out,
            &mut proj_out,
            num_patches,
            true,
            &mut io_buf,
            &mut scale_buf,
        )?;
        add_bf16_inplace(&mut x, &proj_out);
    }

    let out_norm = weights.read_vec_bf16_as_f32_pub(&format!("{norm_name}.weight"))?;
    rmsnorm_rows_bf16(&x, Some(&out_norm), &mut h, num_patches, d, norm_eps);
    if prepend_mean {
        let mut out = vec![0.0f32; (num_patches + 1) * d];
        let inv = 1.0 / (num_patches as f32);
        for c in 0..d {
            let mut sum = 0.0f32;
            for r in 0..num_patches {
                sum += h[r * d + c];
            }
            out[c] = round_bf16(sum * inv);
        }
        out[d..].copy_from_slice(&h);
        Ok((out, num_patches + 1))
    } else {
        Ok((h, num_patches))
    }
}

/// Predict output duration in frames using the 3-layer tag-aware `DurationPredictor` (transient load!).
pub fn predict_duration_frames_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    text_state: &[f32],
    text_ids: &[u32],
    speaker_state: Option<&[f32]>,
    voice_state: Option<(&[f32], usize)>,
    style_state: Option<(&[f32], usize)>,
) -> Result<f64> {
    let dp_transient;
    let dp = if let Some(ref cached) = weights.duration_predictor {
        cached
    } else {
        dp_transient = weights.load_duration_transient()?;
        &dp_transient
    };
    let s = text_ids.len();
    let hdim = weights.cfg.duration_hidden_dim; // 1024
    let eps = weights.cfg.norm_eps;

    let mut spk_vec = if let Some(spk) = speaker_state {
        spk[..768].to_vec()
    } else {
        dp.null_speaker.clone()
    };
    silu_bf16_inplace(&mut spk_vec);

    let mean_silu = |st: Option<(&[f32], usize)>| -> Option<Vec<f32>> {
        st.map(|(buf, rows)| {
            let mut mean = vec![0.0f32; 512];
            let inv = 1.0 / (rows.max(1) as f32);
            for c in 0..512 {
                let mut sum = 0.0f32;
                for r in 0..rows {
                    sum += buf[r * 512 + c];
                }
                mean[c] = round_bf16(sum * inv);
            }
            silu_bf16_inplace(&mut mean);
            mean
        })
    };
    let voice_vec = mean_silu(voice_state);
    let style_vec = mean_silu(style_state);

    let mut h = vec![0.0f32; s * hdim];
    gemm_packed_parallel(
        pool,
        text_state,
        &dp.token_in_w,
        &mut h,
        s,
        Epilogue::Bias(&dp.token_in_b),
    );
    round_bf16_slice(&mut h);

    let mut norm_h = vec![0.0f32; s * hdim];
    let mut mod_buf = vec![0.0f32; 3 * hdim];
    let mut mod_tmp = vec![0.0f32; 3 * hdim];
    let mut w13_out = vec![0.0f32; s * 2 * hdim];
    let mut swiglu_out = vec![0.0f32; s * hdim];
    let mut mlp_out = vec![0.0f32; s * hdim];

    for block in &dp.blocks {
        gemm_packed_parallel(
            pool,
            &spk_vec,
            &block.spk_mod_w,
            &mut mod_buf,
            1,
            Epilogue::Bias(&block.spk_mod_b),
        );
        round_bf16_slice(&mut mod_buf);
        if let Some(vv) = &voice_vec {
            gemm_packed_parallel(pool, vv, &block.voice_mod_w, &mut mod_tmp, 1, Epilogue::None);
            round_bf16_slice(&mut mod_tmp);
            add_bf16_inplace(&mut mod_buf, &mod_tmp);
        }
        if let Some(sv) = &style_vec {
            gemm_packed_parallel(pool, sv, &block.style_mod_w, &mut mod_tmp, 1, Epilogue::None);
            round_bf16_slice(&mut mod_tmp);
            add_bf16_inplace(&mut mod_buf, &mod_tmp);
        }
        rmsnorm_rows_bf16(&h, Some(&block.norm), &mut norm_h, s, hdim, eps);
        affine_mod_bf16(
            &mut norm_h,
            &mod_buf[..hdim],
            &mod_buf[hdim..2 * hdim],
            s,
            hdim,
        );
        gemm_packed_parallel(pool, &norm_h, &block.w13, &mut w13_out, s, Epilogue::RoundBf16);
        swiglu_merged_bf16_parallel(pool, &w13_out, &mut swiglu_out, s, hdim);
        gemm_packed_parallel(pool, &swiglu_out, &block.w2, &mut mlp_out, s, Epilogue::RoundBf16);
        gated_residual_bf16(&mut h, &mlp_out, &mod_buf[2 * hdim..3 * hdim], s, hdim);
    }

    let mut tok_n = vec![0.0f32; s * hdim];
    let mut scope_n = vec![0.0f32; s * hdim];
    rmsnorm_rows_bf16(&h, Some(&dp.token_out_norm), &mut tok_n, s, hdim, eps);
    rmsnorm_rows_bf16(&h, Some(&dp.scope_rate_norm), &mut scope_n, s, hdim, eps);

    let dot_row = |row: &[f32], w: &[f32]| -> f32 {
        let mut acc = 0.0f32;
        for i in 0..row.len() {
            acc = row[i].mul_add(w[i], acc);
        }
        acc
    };
    let tok_l: Vec<f32> = (0..s)
        .map(|i| dot_row(&tok_n[i * hdim..(i + 1) * hdim], &dp.token_out_w))
        .collect();
    let scope_l: Vec<f32> = (0..s)
        .map(|i| dot_row(&scope_n[i * hdim..(i + 1) * hdim], &dp.scope_rate_w))
        .collect();

    let pairs = weights.cfg.scope_token_pairs();
    let layout = build_duration_token_layout(text_ids, &dp.bracket_codes, &pairs);
    let softplus = |x: f64| -> f64 {
        if x > 20.0 {
            x
        } else {
            (1.0 + x.exp()).ln()
        }
    };

    let mut frames_per_tok: Vec<f64> = tok_l
        .iter()
        .map(|&v| softplus((v + dp.token_out_b) as f64))
        .collect();

    for i in 0..s {
        let mut log_rate = 0.0f64;
        for &src in &layout.scope_source[i] {
            if src >= 0 {
                log_rate += (scope_l[src as usize] + dp.scope_rate_b) as f64;
            }
        }
        if log_rate != 0.0 {
            frames_per_tok[i] *= log_rate.clamp(-3.0, 3.0).exp();
        }
        if layout.silent[i] {
            frames_per_tok[i] = 0.0;
        }
    }

    let mut total: f64 = frames_per_tok.iter().sum();

    if layout.num_units > 0 {
        let mut unit_means = vec![0.0f32; layout.num_units * hdim];
        for u in 0..layout.num_units {
            let mut sum = vec![0.0f64; hdim];
            let mut cnt = 0usize;
            for (i, &ui) in layout.unit.iter().enumerate() {
                if ui == u as i32 {
                    cnt += 1;
                    for c in 0..hdim {
                        sum[c] += h[i * hdim + c] as f64;
                    }
                }
            }
            if cnt > 0 {
                let inv = 1.0 / (cnt as f64);
                for c in 0..hdim {
                    unit_means[u * hdim + c] = round_bf16((sum[c] * inv) as f32);
                }
            }
        }
        let mut u_norm = vec![0.0f32; layout.num_units * hdim];
        rmsnorm_rows_bf16(
            &unit_means,
            Some(&dp.unit_out_norm),
            &mut u_norm,
            layout.num_units,
            hdim,
            eps,
        );
        for u in 0..layout.num_units {
            let v = dot_row(&u_norm[u * hdim..(u + 1) * hdim], &dp.unit_out_w);
            total += softplus((v + dp.unit_out_b) as f64);
        }
    }

    Ok(total.max(0.0))
}
