//! Pure-Rust AVX2+FMA3 Aratako Fast-Decoder (`LFMDecoder`: Liquid Codec non-causal iSTFT, 9.2M, 24 kHz).
//!
//! Drop-in compatible with the 25 Hz 32-dim Semantic-DACVAE latent space (960 samples/latent frame @ 24 kHz).
//! Matches `Aratako/Irodori-TTS` `irodori_tts/lfm_decoder.py` numerically (> 95 dB SNR vs PyTorch FP32).

use crate::gemm_kernel::{gemm_packed_parallel, Epilogue, PackedMatrix};
use crate::pool::CpuPool;
use anyhow::{anyhow, ensure, Context, Result};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::f32::consts::PI;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct LfmDecoderConfig {
    pub latent_dim: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub num_layers: usize,
    pub attention_layers: Vec<usize>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub window: usize,
    pub kernel_size: usize,
    pub upsample: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub sample_rate: u32,
    pub rope_theta: f32,
    pub max_log_magnitude: f32,
    pub output_gain: f32,
}

enum LfmOp {
    ShortConv {
        in_proj: PackedMatrix,  // [3*dim, dim]
        conv_w: Vec<f32>,       // [dim, kernel_size]
        kernel_size: usize,
        out_proj: PackedMatrix, // [dim, dim]
    },
    WindowAttn {
        qkvg_proj: PackedMatrix, // fused [q(dim) + k(kv_dim) + v(kv_dim) + g(num_heads), dim]
        o_proj: PackedMatrix,    // [dim, dim]
        q_norm: Vec<f32>,        // [head_dim]
        k_norm: Vec<f32>,        // [head_dim]
    },
}

struct LfmLayer {
    op: LfmOp,
    w13: PackedMatrix, // fused [2*ffn_dim, dim]
    w2: PackedMatrix,  // [dim, ffn_dim]
    operator_norm: Vec<f32>,
    post_operator_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
}

pub struct LfmFastDecoder {
    pub cfg: LfmDecoderConfig,
    in_proj_w: PackedMatrix, // [dim, latent_dim]
    in_proj_b: Vec<f32>,     // [dim]
    layers: Vec<LfmLayer>,
    norm: Vec<f32>,      // [dim]
    head_w: PackedMatrix, // [n_fft + 2, dim]
    head_b: Vec<f32>,    // [n_fft + 2]
    hann: Vec<f32>,      // [n_fft]
    inv_freq: Vec<f32>,  // [head_dim / 2]
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let shape = view.shape().to_vec();
    let bytes = view.data();
    ensure!(bytes.len() % 4 == 0, "expected f32 bytes for {name}");
    let mut out = vec![0.0f32; bytes.len() / 4];
    for (i, ch) in bytes.chunks_exact(4).enumerate() {
        out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
    }
    Ok((shape, out))
}

impl LfmFastDecoder {
    /// Load from a directory containing `fast_decoder_config.json` and `fast_decoder.safetensors`.
    /// When `use_f16_weights` is true, linear layers are packed as F16 (2x less memory bandwidth, >70 dB SNR).
    pub fn load(dir: &Path, use_f16_weights: bool) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(dir.join("fast_decoder_config.json"))
            .context("read fast_decoder_config.json")?;
        let cfg: LfmDecoderConfig = serde_json::from_str(&cfg_text)?;
        ensure!(cfg.n_fft == 1280 && cfg.hop_length == 320, "expected n_fft=1280 hop=320");
        ensure!(cfg.dim % cfg.num_heads == 0 && cfg.num_heads % cfg.num_kv_heads == 0);

        let raw = std::fs::read(dir.join("fast_decoder.safetensors"))
            .context("read fast_decoder.safetensors")?;
        let st = SafeTensors::deserialize(&raw).map_err(|e| anyhow!("safetensors: {e}"))?;

        let pack = |src: &[f32], n: usize, k: usize| -> PackedMatrix {
            if use_f16_weights {
                PackedMatrix::pack_f16_from_f32(src, n, k)
            } else {
                PackedMatrix::pack_f32(src, n, k)
            }
        };

        let (_, in_w) = read_st_f32(&st, "in_proj.weight")?;
        let (_, in_b) = read_st_f32(&st, "in_proj.bias")?;
        let in_proj_w = PackedMatrix::pack_f32(&in_w, cfg.dim, cfg.latent_dim);

        let head_dim = cfg.dim / cfg.num_heads;
        let kv_dim = cfg.num_kv_heads * head_dim;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            let is_attn = cfg.attention_layers.contains(&i);
            let op = if is_attn {
                let (_, qw) = read_st_f32(&st, &format!("{p}.self_attn.q_proj.weight"))?;
                let (_, kw) = read_st_f32(&st, &format!("{p}.self_attn.k_proj.weight"))?;
                let (_, vw) = read_st_f32(&st, &format!("{p}.self_attn.v_proj.weight"))?;
                let (_, gw) = read_st_f32(&st, &format!("{p}.self_attn.g_proj.weight"))?;
                let (_, ow) = read_st_f32(&st, &format!("{p}.self_attn.o_proj.weight"))?;
                let (_, q_norm) = read_st_f32(&st, &format!("{p}.self_attn.q_norm.weight"))?;
                let (_, k_norm) = read_st_f32(&st, &format!("{p}.self_attn.k_norm.weight"))?;
                let mut qkvg = Vec::with_capacity((cfg.dim + 2 * kv_dim + cfg.num_heads) * cfg.dim);
                qkvg.extend_from_slice(&qw);
                qkvg.extend_from_slice(&kw);
                qkvg.extend_from_slice(&vw);
                qkvg.extend_from_slice(&gw);
                let qkvg_n = cfg.dim + 2 * kv_dim + cfg.num_heads;
                LfmOp::WindowAttn {
                    qkvg_proj: pack(&qkvg, qkvg_n, cfg.dim),
                    o_proj: pack(&ow, cfg.dim, cfg.dim),
                    q_norm,
                    k_norm,
                }
            } else {
                let (_, iw) = read_st_f32(&st, &format!("{p}.conv.in_proj.weight"))?;
                let (_, cw) = read_st_f32(&st, &format!("{p}.conv.conv.weight"))?;
                let (_, ow) = read_st_f32(&st, &format!("{p}.conv.out_proj.weight"))?;
                LfmOp::ShortConv {
                    in_proj: pack(&iw, 3 * cfg.dim, cfg.dim),
                    conv_w: cw,
                    kernel_size: cfg.kernel_size,
                    out_proj: pack(&ow, cfg.dim, cfg.dim),
                }
            };
            let (_, w1) = read_st_f32(&st, &format!("{p}.feed_forward.w1.weight"))?;
            let (_, w3) = read_st_f32(&st, &format!("{p}.feed_forward.w3.weight"))?;
            let (_, w2) = read_st_f32(&st, &format!("{p}.feed_forward.w2.weight"))?;
            let mut w13_cat = Vec::with_capacity(2 * cfg.ffn_dim * cfg.dim);
            w13_cat.extend_from_slice(&w1);
            w13_cat.extend_from_slice(&w3);
            let (_, operator_norm) = read_st_f32(&st, &format!("{p}.operator_norm.weight"))?;
            let (_, post_operator_norm) =
                read_st_f32(&st, &format!("{p}.post_operator_norm.weight"))?;
            let (_, ffn_norm) = read_st_f32(&st, &format!("{p}.ffn_norm.weight"))?;
            let (_, post_ffn_norm) = read_st_f32(&st, &format!("{p}.post_ffn_norm.weight"))?;
            layers.push(LfmLayer {
                op,
                w13: pack(&w13_cat, 2 * cfg.ffn_dim, cfg.dim),
                w2: pack(&w2, cfg.dim, cfg.ffn_dim),
                operator_norm,
                post_operator_norm,
                ffn_norm,
                post_ffn_norm,
            });
        }

        let (_, norm) = read_st_f32(&st, "norm.weight")?;
        let (_, head_w_f32) = read_st_f32(&st, "head.weight")?;
        let (_, head_b) = read_st_f32(&st, "head.bias")?;
        let head_w = PackedMatrix::pack_f32(&head_w_f32, cfg.n_fft + 2, cfg.dim);

        // Periodic Hann window matching `torch.hann_window(n_fft)`
        let hann: Vec<f32> = (0..cfg.n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / cfg.n_fft as f32).cos()))
            .collect();
        let half_hd = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half_hd)
            .map(|j| 1.0 / cfg.rope_theta.powf((2 * j) as f32 / head_dim as f32))
            .collect();

        Ok(Self {
            cfg,
            in_proj_w,
            in_proj_b: in_b,
            layers,
            norm,
            head_w,
            head_b,
            hann,
            inv_freq,
        })
    }

    pub fn samples_per_frame(&self) -> usize {
        self.cfg.upsample * self.cfg.hop_length
    }

    /// Decode latents `[t_lat, 32]` (row-major frames) into 24 kHz mono f32 audio `[t_lat * 960]`.
    pub fn decode(&self, pool: &CpuPool, latents_tc: &[f32], t_lat: usize) -> Vec<f32> {
        if t_lat == 0 {
            return Vec::new();
        }
        let dim = self.cfg.dim;
        let ffn_dim = self.cfg.ffn_dim;
        let upsample = self.cfg.upsample;
        let t_stft = t_lat * upsample;
        let head_dim = dim / self.cfg.num_heads;
        let half_hd = head_dim / 2;
        let kv_dim = self.cfg.num_kv_heads * head_dim;
        let qkvg_n = dim + 2 * kv_dim + self.cfg.num_heads;

        // 1. in_proj + repeat_interleave(3)
        let mut proj = vec![0.0f32; t_lat * dim];
        gemm_packed_parallel(
            pool,
            latents_tc,
            &self.in_proj_w,
            &mut proj,
            t_lat,
            Epilogue::Bias(&self.in_proj_b),
        );
        let mut x = vec![0.0f32; t_stft * dim];
        for i in 0..t_lat {
            let src = &proj[i * dim..(i + 1) * dim];
            for u in 0..upsample {
                let dst = &mut x[(i * upsample + u) * dim..(i * upsample + u + 1) * dim];
                dst.copy_from_slice(src);
            }
        }

        // Precompute RoPE cos/sin [t_stft, half_hd]
        let mut rope_cos = vec![0.0f32; t_stft * half_hd];
        let mut rope_sin = vec![0.0f32; t_stft * half_hd];
        for t in 0..t_stft {
            let tf = t as f32;
            for j in 0..half_hd {
                let ang = tf * self.inv_freq[j];
                rope_cos[t * half_hd + j] = ang.cos();
                rope_sin[t * half_hd + j] = ang.sin();
            }
        }

        // Reusable scratch buffers (zero per-layer allocs!)
        let mut h = vec![0.0f32; t_stft * dim];
        let mut op_out = vec![0.0f32; t_stft * dim];
        let mut conv_bch = vec![0.0f32; t_stft * 3 * dim];
        let mut conv_bh = vec![0.0f32; t_stft * dim];
        let mut conv_gated = vec![0.0f32; t_stft * dim];
        let mut qkvg_buf = vec![0.0f32; t_stft * qkvg_n];
        let mut q_buf = vec![0.0f32; t_stft * dim];
        let mut k_buf = vec![0.0f32; t_stft * kv_dim];
        let mut v_buf = vec![0.0f32; t_stft * kv_dim];
        let mut g_buf = vec![0.0f32; t_stft * self.cfg.num_heads];
        let mut attn_out = vec![0.0f32; t_stft * dim];
        let mut ffn_13 = vec![0.0f32; t_stft * 2 * ffn_dim];
        let mut ffn_act = vec![0.0f32; t_stft * ffn_dim];

        for layer in &self.layers {
            rmsnorm_rows_parallel(pool, &x, &layer.operator_norm, &mut h, t_stft, dim);

            match &layer.op {
                LfmOp::ShortConv {
                    in_proj,
                    conv_w,
                    kernel_size,
                    out_proj,
                } => {
                    gemm_packed_parallel(pool, &h, in_proj, &mut conv_bch, t_stft, Epilogue::None);
                    // bh[t, d] = b[t, d] * h_in[t, d]
                    for t in 0..t_stft {
                        let row = &conv_bch[t * 3 * dim..(t + 1) * 3 * dim];
                        let dst = &mut conv_bh[t * dim..(t + 1) * dim];
                        let b = &row[0..dim];
                        let hi = &row[2 * dim..3 * dim];
                        for d in 0..dim {
                            dst[d] = b[d] * hi[d];
                        }
                    }
                    // Centred depthwise conv1d + c-gate in parallel over t
                    let pad = (*kernel_size / 2) as isize;
                    let ksz = *kernel_size;
                    let bh_ref = &conv_bh;
                    let bch_ref = &conv_bch;
                    let cw_ref = conv_w;
                    let gated_ptr = conv_gated.as_mut_ptr() as usize;
                    pool.parallel_tasks(t_stft, |_wid, t| {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((gated_ptr as *mut f32).add(t * dim), dim)
                        };
                        let c_row = &bch_ref[t * 3 * dim + dim..t * 3 * dim + 2 * dim];
                        dst.fill(0.0);
                        for kk in 0..ksz {
                            let src_t = t as isize + kk as isize - pad;
                            if src_t >= 0 && (src_t as usize) < t_stft {
                                let st = src_t as usize;
                                let bh_row = &bh_ref[st * dim..(st + 1) * dim];
                                for d in 0..dim {
                                    dst[d] += bh_row[d] * cw_ref[d * ksz + kk];
                                }
                            }
                        }
                        for d in 0..dim {
                            dst[d] *= c_row[d];
                        }
                    });
                    gemm_packed_parallel(pool, &conv_gated, out_proj, &mut op_out, t_stft, Epilogue::None);
                }
                LfmOp::WindowAttn {
                    qkvg_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    gemm_packed_parallel(pool, &h, qkvg_proj, &mut qkvg_buf, t_stft, Epilogue::None);
                    let nh = self.cfg.num_heads;
                    let nkv = self.cfg.num_kv_heads;
                    let q_ptr = q_buf.as_mut_ptr() as usize;
                    let k_ptr = k_buf.as_mut_ptr() as usize;
                    let v_ptr = v_buf.as_mut_ptr() as usize;
                    let g_ptr = g_buf.as_mut_ptr() as usize;
                    let qkvg_ref = &qkvg_buf;
                    let rcos = &rope_cos;
                    let rsin = &rope_sin;
                    // Split + QK RMSNorm + RoPE + sigmoid(g) in parallel
                    pool.parallel_tasks(t_stft, |_wid, t| {
                        let row = &qkvg_ref[t * qkvg_n..(t + 1) * qkvg_n];
                        let q_dst = unsafe {
                            std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(t * dim), dim)
                        };
                        let k_dst = unsafe {
                            std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(t * kv_dim), kv_dim)
                        };
                        let v_dst = unsafe {
                            std::slice::from_raw_parts_mut((v_ptr as *mut f32).add(t * kv_dim), kv_dim)
                        };
                        let g_dst = unsafe {
                            std::slice::from_raw_parts_mut((g_ptr as *mut f32).add(t * nh), nh)
                        };
                        let c = &rcos[t * half_hd..(t + 1) * half_hd];
                        let s = &rsin[t * half_hd..(t + 1) * half_hd];

                        for hd in 0..nh {
                            let src = &row[hd * head_dim..(hd + 1) * head_dim];
                            let dst = &mut q_dst[hd * head_dim..(hd + 1) * head_dim];
                            rmsnorm_rope_one(src, q_norm, c, s, dst);
                        }
                        let k_off = dim;
                        for kv in 0..nkv {
                            let src = &row[k_off + kv * head_dim..k_off + (kv + 1) * head_dim];
                            let dst = &mut k_dst[kv * head_dim..(kv + 1) * head_dim];
                            rmsnorm_rope_one(src, k_norm, c, s, dst);
                        }
                        let v_off = dim + kv_dim;
                        v_dst.copy_from_slice(&row[v_off..v_off + kv_dim]);
                        let g_off = dim + 2 * kv_dim;
                        for hd in 0..nh {
                            g_dst[hd] = 1.0 / (1.0 + (-row[g_off + hd]).exp());
                        }
                    });

                    // Symmetric local windowed GQA (`|i - j| <= window`) in parallel over queries
                    let win = self.cfg.window;
                    let groups = nh / nkv;
                    let scale = 1.0f32 / (head_dim as f32).sqrt();
                    let q_ref = &q_buf;
                    let k_ref = &k_buf;
                    let v_ref = &v_buf;
                    let g_ref = &g_buf;
                    let ao_ptr = attn_out.as_mut_ptr() as usize;
                    pool.parallel_tasks(t_stft, |_wid, t| {
                        let j_lo = t.saturating_sub(win);
                        let j_hi = (t + win).min(t_stft - 1);
                        let span = j_hi - j_lo + 1;
                        let mut scores = [0.0f32; 128];
                        debug_assert!(span <= scores.len());
                        let out_t = unsafe {
                            std::slice::from_raw_parts_mut((ao_ptr as *mut f32).add(t * dim), dim)
                        };
                        for hd in 0..nh {
                            let kv = hd / groups;
                            let qv = &q_ref[t * dim + hd * head_dim..t * dim + (hd + 1) * head_dim];
                            let mut max_s = f32::NEG_INFINITY;
                            for (si, j) in (j_lo..=j_hi).enumerate() {
                                let kv_vec =
                                    &k_ref[j * kv_dim + kv * head_dim..j * kv_dim + (kv + 1) * head_dim];
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += qv[d] * kv_vec[d];
                                }
                                let sc = dot * scale;
                                scores[si] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for si in 0..span {
                                let e = (scores[si] - max_s).exp();
                                scores[si] = e;
                                sum_e += e;
                            }
                            let inv_sum = g_ref[t * nh + hd] / sum_e;
                            let dst = &mut out_t[hd * head_dim..(hd + 1) * head_dim];
                            dst.fill(0.0);
                            for (si, j) in (j_lo..=j_hi).enumerate() {
                                let w = scores[si] * inv_sum;
                                let vv =
                                    &v_ref[j * kv_dim + kv * head_dim..j * kv_dim + (kv + 1) * head_dim];
                                for d in 0..head_dim {
                                    dst[d] += w * vv[d];
                                }
                            }
                        }
                    });
                    gemm_packed_parallel(pool, &attn_out, o_proj, &mut op_out, t_stft, Epilogue::None);
                }
            }

            // Residual + post_operator_norm
            rmsnorm_add_rows_parallel(pool, &op_out, &layer.post_operator_norm, &mut x, t_stft, dim);

            // FFN: rmsnorm -> w13 -> silu(w1)*w3 -> w2 -> post_ffn_norm + residual
            rmsnorm_rows_parallel(pool, &x, &layer.ffn_norm, &mut h, t_stft, dim);
            gemm_packed_parallel(pool, &h, &layer.w13, &mut ffn_13, t_stft, Epilogue::None);
            let f13_ref = &ffn_13;
            let act_ptr = ffn_act.as_mut_ptr() as usize;
            pool.parallel_tasks(t_stft, |_wid, t| {
                let row = &f13_ref[t * 2 * ffn_dim..(t + 1) * 2 * ffn_dim];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((act_ptr as *mut f32).add(t * ffn_dim), ffn_dim)
                };
                let a = &row[0..ffn_dim];
                let b = &row[ffn_dim..2 * ffn_dim];
                for j in 0..ffn_dim {
                    let v = a[j];
                    dst[j] = (v / (1.0 + (-v).exp())) * b[j];
                }
            });
            gemm_packed_parallel(pool, &ffn_act, &layer.w2, &mut op_out, t_stft, Epilogue::None);
            rmsnorm_add_rows_parallel(pool, &op_out, &layer.post_ffn_norm, &mut x, t_stft, dim);
        }

        // Final norm + linear head [t_stft, 1282]
        rmsnorm_rows_parallel(pool, &x, &self.norm, &mut h, t_stft, dim);
        let n_fft = self.cfg.n_fft;
        let n_bins = n_fft / 2 + 1;
        let mut head_out = vec![0.0f32; t_stft * (n_fft + 2)];
        gemm_packed_parallel(
            pool,
            &h,
            &self.head_w,
            &mut head_out,
            t_stft,
            Epilogue::Bias(&self.head_b),
        );

        // Parallel 1280-pt IRFFT per STFT frame -> windowed time-domain frames [t_stft, 1280]
        let mut frames_td = vec![0.0f32; t_stft * n_fft];
        let head_ref = &head_out;
        let hann_ref = &self.hann;
        let max_lm = self.cfg.max_log_magnitude;
        let td_ptr = frames_td.as_mut_ptr() as usize;
        pool.parallel_tasks(t_stft, |_wid, t| {
            let row = &head_ref[t * (n_fft + 2)..(t + 1) * (n_fft + 2)];
            let log_mag = &row[0..n_bins];
            let phase = &row[n_bins..2 * n_bins];
            let dst = unsafe {
                std::slice::from_raw_parts_mut((td_ptr as *mut f32).add(t * n_fft), n_fft)
            };
            irfft_1280(log_mag, phase, max_lm, dst);
            for n in 0..n_fft {
                dst[n] *= hann_ref[n];
            }
        });

        // Overlap-add + window-squared envelope normalization
        let hop = self.cfg.hop_length;
        let size = (t_stft - 1) * hop + n_fft;
        let mut audio_full = vec![0.0f32; size];
        let mut env_full = vec![0.0f32; size];
        let hann_sq: Vec<f32> = self.hann.iter().map(|&w| w * w).collect();
        for t in 0..t_stft {
            let off = t * hop;
            let fr = &frames_td[t * n_fft..(t + 1) * n_fft];
            for n in 0..n_fft {
                audio_full[off + n] += fr[n];
                env_full[off + n] += hann_sq[n];
            }
        }

        let trim = (n_fft - hop) / 2;
        let out_len = t_stft * hop;
        let gain = self.cfg.output_gain;
        let mut out = vec![0.0f32; out_len];
        for i in 0..out_len {
            let e = env_full[trim + i];
            out[i] = if e > 1e-12 {
                (audio_full[trim + i] / e) * gain
            } else {
                0.0
            };
        }
        out
    }
}

#[inline]
fn rmsnorm_rope_one(src: &[f32], w: &[f32], cos: &[f32], sin: &[f32], dst: &mut [f32]) {
    let d = src.len();
    let half = d / 2;
    let mut ss = 0.0f32;
    for &v in src {
        ss += v * v;
    }
    let inv = 1.0 / (ss / d as f32 + 1e-5).sqrt();
    for j in 0..half {
        let x1 = src[j] * inv * w[j];
        let x2 = src[half + j] * inv * w[half + j];
        let c = cos[j];
        let s = sin[j];
        dst[j] = x1 * c - x2 * s;
        dst[half + j] = x2 * c + x1 * s;
    }
}

fn rmsnorm_rows_parallel(pool: &CpuPool, x: &[f32], w: &[f32], out: &mut [f32], rows: usize, dim: usize) {
    let out_ptr = out.as_mut_ptr() as usize;
    pool.parallel_tasks(rows, |_wid, t| {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(t * dim), dim) };
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + 1e-5).sqrt();
        for d in 0..dim {
            dst[d] = src[d] * inv * w[d];
        }
    });
}

fn rmsnorm_add_rows_parallel(pool: &CpuPool, x: &[f32], w: &[f32], acc: &mut [f32], rows: usize, dim: usize) {
    let acc_ptr = acc.as_mut_ptr() as usize;
    pool.parallel_tasks(rows, |_wid, t| {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = unsafe { std::slice::from_raw_parts_mut((acc_ptr as *mut f32).add(t * dim), dim) };
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + 1e-5).sqrt();
        for d in 0..dim {
            dst[d] += src[d] * inv * w[d];
        }
    });
}

/// Exact 1280-point Inverse Real FFT (`1280 = 5 * 256`, Cooley-Tukey radix-5 + radix-256).
/// Matches `torch.fft.irfft(torch.polar(exp(clamp(log_mag, max=max_lm)), phase), 1280)` to ~1e-6!
fn irfft_1280(log_mag: &[f32], phase: &[f32], max_lm: f32, out: &mut [f32]) {
    // Reconstruct full 1280 Hermitian spectrum X[k] = Re + i*Im
    let mut x_re = [0.0f32; 1280];
    let mut x_im = [0.0f32; 1280];
    for k in 0..=640 {
        let mag = log_mag[k].min(max_lm).exp();
        let (s, c) = phase[k].sin_cos();
        let re = mag * c;
        let im = mag * s;
        x_re[k] = re;
        x_im[k] = im;
        if k > 0 && k < 640 {
            x_re[1280 - k] = re;
            x_im[1280 - k] = -im;
        }
    }

    // Cooley-Tukey decomposition N = 5 * 256:
    // For r in 0..5, compute 256-pt inverse DFT of sub-sequence X[5*m + r] (m = 0..255)
    let mut sub_re = [[0.0f32; 256]; 5];
    let mut sub_im = [[0.0f32; 256]; 5];
    for r in 0..5 {
        for m in 0..256 {
            sub_re[r][m] = x_re[5 * m + r];
            sub_im[r][m] = x_im[5 * m + r];
        }
        ifft_256_inplace(&mut sub_re[r], &mut sub_im[r]);
    }

    // Combine with twiddles W_{1280}^{+r * n} = exp(+i * 2*pi*r*n / 1280), divide by 1280
    let scale = 1.0f32 / 1280.0f32;
    let two_pi_over_1280 = 2.0 * std::f64::consts::PI / 1280.0;
    for q in 0..5 {
        for n0 in 0..256 {
            let n = q * 256 + n0;
            let mut acc = sub_re[0][n0];
            for r in 1..5 {
                let ang = two_pi_over_1280 * (r * n) as f64;
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                // Re((sub_re + i sub_im) * (c + i s)) = sub_re * c - sub_im * s
                acc += sub_re[r][n0] * c - sub_im[r][n0] * s;
            }
            out[n] = acc * scale;
        }
    }
}

/// Unnormalized 256-point radix-2 inverse complex FFT (`exp(+i * 2*pi*k*n / 256)`).
fn ifft_256_inplace(re: &mut [f32; 256], im: &mut [f32; 256]) {
    let mut j = 0usize;
    for i in 1..256 {
        let mut bit = 128usize;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= 256 {
        let half = len / 2;
        let ang_step = 2.0 * std::f64::consts::PI / (len as f64);
        let wlen_re = ang_step.cos() as f32;
        let wlen_im = ang_step.sin() as f32;
        for start in (0..256).step_by(len) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let vr = re[start + k + half];
                let vi = im[start + k + half];
                let t_re = vr * wr - vi * wi;
                let t_im = vr * wi + vi * wr;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
                let nwr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = nwr;
            }
        }
        len <<= 1;
    }
}
