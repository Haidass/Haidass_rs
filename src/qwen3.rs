//! Qwen3 causal text encoder shared by image conditioning and text embeddings.

use crate::format::{HimgFile, QuantMatrixView, TensorDType};
use crate::simd::{ActQuantBuf, axpy_f32, dot_f32, linear, rms_norm_inplace, silu};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::borrow::Cow;

pub const QWEN3_LAYERS: usize = 28;
pub const QWEN3_HIDDEN: usize = 1024;
pub const QWEN3_INTER: usize = 3072;
pub const QWEN3_Q_HEADS: usize = 16;
pub const QWEN3_KV_HEADS: usize = 8;
pub const QWEN3_HEAD_DIM: usize = 128;
pub const QWEN3_RMS_EPS: f32 = 1e-6;
pub const QWEN3_ROPE_THETA: f32 = 1_000_000.0;
pub const QWEN3_EOS_ID: u32 = 151645;
pub const QWEN3_MAX_LEN: usize = 256;

#[derive(Clone, Copy)]
pub(crate) struct Qwen3Geometry {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub theta: f32,
}

pub(crate) const IMAGE_GEOMETRY: Qwen3Geometry = Qwen3Geometry {
    layers: QWEN3_LAYERS,
    hidden: QWEN3_HIDDEN,
    intermediate: QWEN3_INTER,
    query_heads: QWEN3_Q_HEADS,
    kv_heads: QWEN3_KV_HEADS,
    head_dim: QWEN3_HEAD_DIM,
    eps: QWEN3_RMS_EPS,
    theta: QWEN3_ROPE_THETA,
};

pub(crate) enum Projection<'a, const N: usize> {
    Packed(QuantMatrixView<'a>),
    Split([QuantMatrixView<'a>; N]),
}

impl<const N: usize> Projection<'_, N> {
    fn forward(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        quant: &mut ActQuantBuf,
        split: &mut Vec<f32>,
    ) {
        match self {
            Self::Packed(matrix) => linear(input, rows, *matrix, None, output, quant),
            Self::Split(matrices) => {
                let stride = output.len() / rows;
                let mut column = 0;
                for &matrix in matrices {
                    split.resize(rows * matrix.n, 0.0);
                    linear(input, rows, matrix, None, split, quant);
                    for (dst, src) in output
                        .chunks_exact_mut(stride)
                        .zip(split.chunks_exact(matrix.n))
                    {
                        dst[column..column + matrix.n].copy_from_slice(src);
                    }
                    column += matrix.n;
                }
            }
        }
    }
}

pub(crate) struct Qwen3Layer<'a> {
    pub input_ln: Cow<'a, [f32]>,
    pub qkv: Projection<'a, 3>,
    pub q_norm: Cow<'a, [f32]>,
    pub k_norm: Cow<'a, [f32]>,
    pub o_proj: QuantMatrixView<'a>,
    pub post_ln: Cow<'a, [f32]>,
    pub gate_up: Projection<'a, 2>,
    pub down_proj: QuantMatrixView<'a>,
}

pub struct Qwen3Encoder<'a> {
    geometry: Qwen3Geometry,
    embed_dtype: TensorDType,
    embed_bytes: &'a [u8],
    vocab_size: usize,
    layers: Vec<Qwen3Layer<'a>>,
    final_norm: Cow<'a, [f32]>,
}

impl<'a> Qwen3Encoder<'a> {
    pub fn load(file: &'a HimgFile) -> Result<Self> {
        let (emb_meta, embed_bytes) = file.raw_bytes("qwen3.embed_tokens")?;
        if emb_meta.shape.len() != 2 || emb_meta.shape[1] != QWEN3_HIDDEN {
            bail!("Unexpected qwen3.embed_tokens shape {:?}", emb_meta.shape);
        }
        let vocab_size = emb_meta.shape[0];
        let mut layers = Vec::with_capacity(QWEN3_LAYERS);
        for l in 0..QWEN3_LAYERS {
            let p = format!("qwen3.layers.{l}");
            layers.push(Qwen3Layer {
                input_ln: Cow::Borrowed(file.f32_slice(&format!("{p}.input_layernorm"))?.1),
                qkv: Projection::Packed(file.quantized_matrix(&format!("{p}.qkv"))?),
                q_norm: Cow::Borrowed(file.f32_slice(&format!("{p}.q_norm"))?.1),
                k_norm: Cow::Borrowed(file.f32_slice(&format!("{p}.k_norm"))?.1),
                o_proj: file.quantized_matrix(&format!("{p}.o_proj"))?,
                post_ln: Cow::Borrowed(file.f32_slice(&format!("{p}.post_attention_layernorm"))?.1),
                gate_up: Projection::Packed(file.quantized_matrix(&format!("{p}.gate_up"))?),
                down_proj: file.quantized_matrix(&format!("{p}.down_proj"))?,
            });
        }
        let final_norm = file.f32_slice("qwen3.norm")?.1;
        Ok(Self::new(
            IMAGE_GEOMETRY,
            emb_meta.dtype,
            embed_bytes,
            vocab_size,
            layers,
            Cow::Borrowed(final_norm),
        ))
    }

    pub(crate) fn new(
        geometry: Qwen3Geometry,
        embed_dtype: TensorDType,
        embed_bytes: &'a [u8],
        vocab_size: usize,
        layers: Vec<Qwen3Layer<'a>>,
        final_norm: Cow<'a, [f32]>,
    ) -> Self {
        Self {
            geometry,
            embed_dtype,
            embed_bytes,
            vocab_size,
            layers,
            final_norm,
        }
    }

    fn lookup_embeddings(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.geometry.hidden;
        let seq_len = token_ids.len();
        let mut x = vec![0.0f32; seq_len * hidden];
        match self.embed_dtype {
            TensorDType::EmbQ8 => {
                let q_len = self.vocab_size * hidden;
                let q_data = &self.embed_bytes[..q_len];
                let scales: &[f32] = bytemuck::cast_slice(&self.embed_bytes[q_len..]);
                for (t, &tid) in token_ids.iter().enumerate() {
                    let id = tid as usize;
                    if id >= self.vocab_size {
                        bail!("Token ID {id} >= vocab_size {}", self.vocab_size);
                    }
                    let s = scales[id];
                    let src = &q_data[id * hidden..(id + 1) * hidden];
                    let dst = &mut x[t * hidden..(t + 1) * hidden];
                    for j in 0..hidden {
                        dst[j] = (src[j] as i8 as f32) * s;
                    }
                }
            }
            TensorDType::F32 => {
                let f_data: &[f32] = bytemuck::cast_slice(self.embed_bytes);
                for (t, &tid) in token_ids.iter().enumerate() {
                    let id = tid as usize;
                    if id >= self.vocab_size {
                        bail!("Token ID {id} >= vocab_size {}", self.vocab_size);
                    }
                    x[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&f_data[id * hidden..(id + 1) * hidden]);
                }
            }
            TensorDType::BF16 => {
                let b_data: &[u16] = bytemuck::cast_slice(self.embed_bytes);
                for (t, &tid) in token_ids.iter().enumerate() {
                    let id = tid as usize;
                    if id >= self.vocab_size {
                        bail!("Token ID {id} >= vocab_size {}", self.vocab_size);
                    }
                    let src = &b_data[id * hidden..(id + 1) * hidden];
                    let dst = &mut x[t * hidden..(t + 1) * hidden];
                    for j in 0..hidden {
                        dst[j] = f32::from_bits((src[j] as u32) << 16);
                    }
                }
            }
            other => bail!("Unsupported embedding dtype {:?}", other),
        }
        Ok(x)
    }

    /// Encode one unpadded sequence into row-major `[seq_len, hidden]` states.
    pub fn encode(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let seq_len = token_ids.len();
        ensure!(seq_len != 0, "Empty token sequence");
        let Qwen3Geometry {
            hidden,
            intermediate,
            query_heads,
            kv_heads,
            head_dim,
            ..
        } = self.geometry;
        let mut x = self.lookup_embeddings(token_ids)?;

        // Precompute the half-split rotary position tables.
        let half = head_dim / 2;
        let mut inv_freq = vec![0.0f32; half];
        for i in 0..half {
            inv_freq[i] = 1.0 / self.geometry.theta.powf((2 * i) as f32 / (head_dim as f32));
        }
        let mut cos_tab = vec![0.0f32; seq_len * half];
        let mut sin_tab = vec![0.0f32; seq_len * half];
        for pos in 0..seq_len {
            let p = pos as f32;
            for i in 0..half {
                let ang = p * inv_freq[i];
                cos_tab[pos * half + i] = ang.cos();
                sin_tab[pos * half + i] = ang.sin();
            }
        }

        let q_dim = query_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        let mut h_norm = vec![0.0f32; seq_len * hidden];
        let mut qkv = vec![0.0f32; seq_len * qkv_dim];
        let mut q_buf = vec![0.0f32; query_heads * seq_len * head_dim];
        let mut k_buf = vec![0.0f32; kv_heads * seq_len * head_dim];
        let mut v_buf = vec![0.0f32; kv_heads * seq_len * head_dim];
        let mut attn_ctx = vec![0.0f32; seq_len * q_dim];
        let mut o_out = vec![0.0f32; seq_len * hidden];
        let mut gate_up = vec![0.0f32; seq_len * (2 * intermediate)];
        let mut mlp_mid = vec![0.0f32; seq_len * intermediate];
        let mut scratch = ActQuantBuf::default();
        let mut split = Vec::new();
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        for layer in &self.layers {
            // 1. Input RMSNorm
            for t in 0..seq_len {
                let s = &x[t * hidden..(t + 1) * hidden];
                let d = &mut h_norm[t * hidden..(t + 1) * hidden];
                d.copy_from_slice(s);
                rms_norm_inplace(d, &layer.input_ln, self.geometry.eps);
            }

            // 2. QKV projection
            layer
                .qkv
                .forward(&h_norm, seq_len, &mut qkv, &mut scratch, &mut split);

            // 3. Split Q/K/V into head-first layout, apply QK-RMSNorm + half-split RoPE
            for t in 0..seq_len {
                let row = &qkv[t * qkv_dim..(t + 1) * qkv_dim];
                let cos = &cos_tab[t * half..(t + 1) * half];
                let sin = &sin_tab[t * half..(t + 1) * half];

                for h in 0..query_heads {
                    let dst =
                        &mut q_buf[(h * seq_len + t) * head_dim..(h * seq_len + t + 1) * head_dim];
                    dst.copy_from_slice(&row[h * head_dim..(h + 1) * head_dim]);
                    rms_norm_inplace(dst, &layer.q_norm, self.geometry.eps);
                    apply_rope_half_split(dst, cos, sin);
                }
                for h in 0..kv_heads {
                    let k_off = q_dim + h * head_dim;
                    let v_off = q_dim + kv_dim + h * head_dim;
                    let k_dst =
                        &mut k_buf[(h * seq_len + t) * head_dim..(h * seq_len + t + 1) * head_dim];
                    k_dst.copy_from_slice(&row[k_off..k_off + head_dim]);
                    rms_norm_inplace(k_dst, &layer.k_norm, self.geometry.eps);
                    apply_rope_half_split(k_dst, cos, sin);

                    let v_dst =
                        &mut v_buf[(h * seq_len + t) * head_dim..(h * seq_len + t + 1) * head_dim];
                    v_dst.copy_from_slice(&row[v_off..v_off + head_dim]);
                }
            }

            // 4. Causal GQA SDPA (parallel across Q heads)
            let attn_ptr = attn_ctx.as_mut_ptr() as usize;
            (0..query_heads).into_par_iter().for_each(|qh| {
                let kvh = qh / (query_heads / kv_heads);
                let q_head = &q_buf[qh * seq_len * head_dim..(qh + 1) * seq_len * head_dim];
                let k_head = &k_buf[kvh * seq_len * head_dim..(kvh + 1) * seq_len * head_dim];
                let v_head = &v_buf[kvh * seq_len * head_dim..(kvh + 1) * seq_len * head_dim];
                let mut scores = vec![0.0f32; seq_len];
                let mut out_vec = vec![0.0f32; head_dim];
                for t in 0..seq_len {
                    let qv = &q_head[t * head_dim..(t + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let kv = &k_head[s * head_dim..(s + 1) * head_dim];
                        let sc = dot_f32(qv, kv) * attn_scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in 0..=t {
                        let e = (scores[s] - max_s).exp();
                        scores[s] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    out_vec.fill(0.0);
                    for s in 0..=t {
                        let w = scores[s] * inv_sum;
                        let vv = &v_head[s * head_dim..(s + 1) * head_dim];
                        axpy_f32(&mut out_vec, vv, w);
                    }
                    unsafe {
                        let dst = (attn_ptr as *mut f32).add(t * q_dim + qh * head_dim);
                        std::ptr::copy_nonoverlapping(out_vec.as_ptr(), dst, head_dim);
                    }
                }
            });

            // 5. O projection + residual
            linear(
                &attn_ctx,
                seq_len,
                layer.o_proj,
                None,
                &mut o_out,
                &mut scratch,
            );
            for i in 0..x.len() {
                x[i] += o_out[i];
            }

            // 6. Post-attention RMSNorm + SwiGLU MLP + residual
            for t in 0..seq_len {
                let s = &x[t * hidden..(t + 1) * hidden];
                let d = &mut h_norm[t * hidden..(t + 1) * hidden];
                d.copy_from_slice(s);
                rms_norm_inplace(d, &layer.post_ln, self.geometry.eps);
            }
            layer
                .gate_up
                .forward(&h_norm, seq_len, &mut gate_up, &mut scratch, &mut split);
            for t in 0..seq_len {
                let gu = &gate_up[t * 2 * intermediate..(t + 1) * 2 * intermediate];
                let mid = &mut mlp_mid[t * intermediate..(t + 1) * intermediate];
                for j in 0..intermediate {
                    mid[j] = silu(gu[j]) * gu[intermediate + j];
                }
            }
            linear(
                &mlp_mid,
                seq_len,
                layer.down_proj,
                None,
                &mut o_out,
                &mut scratch,
            );
            for i in 0..x.len() {
                x[i] += o_out[i];
            }
        }

        // Final RMSNorm
        for t in 0..seq_len {
            let row = &mut x[t * hidden..(t + 1) * hidden];
            rms_norm_inplace(row, &self.final_norm, self.geometry.eps);
        }

        Ok(x)
    }
}

#[inline]
fn apply_rope_half_split(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x1 * c - x2 * s;
        vec[i + half] = x2 * c + x1 * s;
    }
}
