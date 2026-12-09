use crate::gguf::dot_f32;
use rayon::prelude::*;

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    // Exact erf-based GELU matching PyTorch nn.GELU(approximate='none')
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
pub fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { x.exp() - 1.0 }
}

#[inline]
pub fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * w[i];
    }
}

#[inline]
pub fn layer_norm_into(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Apply 1D NEOX (half-split) RoPE in-place on `head[0..head_dim]` at position `pos`.
#[inline]
pub fn rope_neox_1d_inplace(head: &mut [f32], pos: usize, theta: f32) {
    let hd = head.len();
    let half = hd / 2;
    let p = pos as f64;
    let log_theta = (theta as f64).ln();
    for i in 0..half {
        let freq = (-2.0 * (i as f64) / (hd as f64) * log_theta).exp();
        let angle = p * freq;
        let (sin_v, cos_v) = angle.sin_cos();
        let c = cos_v as f32;
        let s = sin_v as f32;
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

/// SnakeBeta activation on `[C, T]` layout (channel-major: `x[c * t_len + t]`).
/// `y = x + sin²(exp(alpha[c]) * x) / (exp(beta[c]) + 1e-9)`
pub fn snake_beta_ct(x: &mut [f32], alpha: &[f32], beta: &[f32], _c_len: usize, t_len: usize) {
    x.par_chunks_mut(t_len).enumerate().for_each(|(c, row)| {
        let a = alpha[c].exp();
        let inv_b = 1.0 / (beta[c].exp() + 1e-9);
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += s * s * inv_b;
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    ConstantZero,
    Replicate,
}

/// Causal Conv1d on channel-major `[IC, T]` -> `[OC, T_out]`.
/// Weight is stored in GGUF/PyTorch `[OC, IC_per_group, K]` row-major (`ne[0]=K, ne[1]=IC/groups, ne[2]=OC`).
pub fn causal_conv1d_ct(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    ic: usize,
    oc: usize,
    t_in: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
    pad_mode: PadMode,
) -> (Vec<f32>, usize) {
    let k_eff = (k - 1) * dilation + 1;
    let pad_left = k_eff - stride;
    let n_frames = (t_in + pad_left - k_eff + stride - 1) / stride + 1;
    let ideal_len = (n_frames - 1) * stride + k_eff - pad_left;
    let extra_right = ideal_len.saturating_sub(t_in);
    let t_out = n_frames;
    let ic_per_g = ic / groups;
    let oc_per_g = oc / groups;

    let mut out = vec![0.0f32; oc * t_out];

    // Fast path for k=1, stride=1, groups=1 (pointwise 1x1 conv)
    if k == 1 && stride == 1 && dilation == 1 && groups == 1 {
        out.par_chunks_mut(t_out).enumerate().for_each(|(o, y_row)| {
            let bias = b.map(|bb| bb[o]).unwrap_or(0.0);
            y_row.fill(bias);
            let w_row = &w[o * ic..(o + 1) * ic];
            for i in 0..ic {
                let wi = w_row[i];
                let x_row = &x[i * t_in..(i + 1) * t_in];
                for t in 0..t_out {
                    y_row[t] += wi * x_row[t];
                }
            }
        });
        return (out, t_out);
    }

    // Build padded input [IC, T_pad]
    let t_pad = pad_left + t_in + extra_right;
    let mut x_pad = vec![0.0f32; ic * t_pad];
    for c in 0..ic {
        let src = &x[c * t_in..(c + 1) * t_in];
        let dst = &mut x_pad[c * t_pad..(c + 1) * t_pad];
        if pad_mode == PadMode::Replicate && t_in > 0 {
            let first = src[0];
            let last = src[t_in - 1];
            dst[..pad_left].fill(first);
            dst[pad_left..pad_left + t_in].copy_from_slice(src);
            dst[pad_left + t_in..].fill(last);
        } else {
            dst[pad_left..pad_left + t_in].copy_from_slice(src);
        }
    }

    out.par_chunks_mut(t_out).enumerate().for_each(|(o, y_row)| {
        let g = o / oc_per_g;
        let ic_start = g * ic_per_g;
        let bias = b.map(|bb| bb[o]).unwrap_or(0.0);
        y_row.fill(bias);
        let w_o = &w[o * ic_per_g * k..(o + 1) * ic_per_g * k];
        for i_rel in 0..ic_per_g {
            let x_row = &x_pad[(ic_start + i_rel) * t_pad..(ic_start + i_rel + 1) * t_pad];
            let w_ik = &w_o[i_rel * k..(i_rel + 1) * k];
            for kk in 0..k {
                let wval = w_ik[kk];
                let off = kk * dilation;
                if stride == 1 {
                    let x_sl = &x_row[off..off + t_out];
                    for t in 0..t_out {
                        y_row[t] += wval * x_sl[t];
                    }
                } else {
                    for t in 0..t_out {
                        y_row[t] += wval * x_row[t * stride + off];
                    }
                }
            }
        }
    });

    (out, t_out)
}

/// Causal ConvTranspose1d on channel-major `[IC, T_in]` -> `[OC, T_in * stride]`.
/// Weight is stored in GGUF/PyTorch `[IC, OC, K]` row-major (`ne[0]=K, ne[1]=OC, ne[2]=IC`).
pub fn causal_trans_conv1d_ct(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    ic: usize,
    oc: usize,
    t_in: usize,
    k: usize,
    stride: usize,
) -> (Vec<f32>, usize) {
    let t_raw = (t_in - 1) * stride + k;
    let trim = k.saturating_sub(stride);
    let t_out = t_raw - trim; // == t_in * stride
    let mut out = vec![0.0f32; oc * t_out];

    out.par_chunks_mut(t_out).enumerate().for_each(|(o, y_row)| {
        let bias = b.map(|bb| bb[o]).unwrap_or(0.0);
        y_row.fill(bias);
        for i in 0..ic {
            let x_row = &x[i * t_in..(i + 1) * t_in];
            let w_io = &w[(i * oc + o) * k..(i * oc + o + 1) * k];
            for t in 0..t_in {
                let xv = x_row[t];
                let base = t * stride;
                let k_end = k.min(t_out.saturating_sub(base));
                for kk in 0..k_end {
                    y_row[base + kk] += xv * w_io[kk];
                }
            }
        }
    });

    (out, t_out)
}

/// Conv1d with `padding="same"`, `mode="reflect"` on channel-major `[IC, T]` -> `[OC, T]`.
/// Weight is `[OC, IC, K]` row-major.
pub fn conv1d_same_reflect_ct(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    ic: usize,
    oc: usize,
    t_len: usize,
    k: usize,
    dilation: usize,
) -> Vec<f32> {
    let pad = ((k - 1) * dilation) / 2;
    let t_pad = t_len + 2 * pad;
    let mut x_pad = vec![0.0f32; ic * t_pad];

    for c in 0..ic {
        let src = &x[c * t_len..(c + 1) * t_len];
        let dst = &mut x_pad[c * t_pad..(c + 1) * t_pad];
        for i in 0..pad {
            let idx = (pad - i).min(t_len.saturating_sub(1));
            dst[i] = src[idx];
        }
        dst[pad..pad + t_len].copy_from_slice(src);
        for i in 0..pad {
            let idx = t_len.saturating_sub(2 + i);
            dst[pad + t_len + i] = src[idx];
        }
    }

    let mut out = vec![0.0f32; oc * t_len];
    out.par_chunks_mut(t_len).enumerate().for_each(|(o, y_row)| {
        y_row.fill(b[o]);
        let w_o = &w[o * ic * k..(o + 1) * ic * k];
        for i in 0..ic {
            let x_row = &x_pad[i * t_pad..(i + 1) * t_pad];
            let w_ik = &w_o[i * k..(i + 1) * k];
            for kk in 0..k {
                let wv = w_ik[kk];
                let off = kk * dilation;
                let x_sl = &x_row[off..off + t_len];
                for t in 0..t_len {
                    y_row[t] += wv * x_sl[t];
                }
            }
        }
    });
    out
}

/// Multi-head / GQA causal attention for a single query position `q_pos` against cached K/V `[0..=q_pos]`.
/// `q`: `[n_q_heads * hd]`
/// `k_cache`, `v_cache`: `[max_seq, n_kv_heads * hd]`
/// `out`: `[n_q_heads * hd]`
pub fn gqa_attn_single(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    q_pos: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    hd: usize,
    sliding_window: Option<usize>,
    out: &mut [f32],
) {
    let kv_stride = n_kv_heads * hd;
    let group = n_q_heads / n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let k_start = match sliding_window {
        Some(w) if q_pos + 1 > w => q_pos + 1 - w,
        _ => 0,
    };
    let k_len = q_pos + 1 - k_start;

    out.par_chunks_mut(hd).enumerate().for_each(|(qh, o_head)| {
        let kvh = qh / group;
        let q_head = &q[qh * hd..(qh + 1) * hd];
        let mut scores = vec![0.0f32; k_len];
        let mut max_s = f32::NEG_INFINITY;
        for (idx, pos) in (k_start..=q_pos).enumerate() {
            let k_head = &k_cache[pos * kv_stride + kvh * hd..pos * kv_stride + (kvh + 1) * hd];
            let s = dot_f32(q_head, k_head) * scale;
            scores[idx] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv = 1.0 / sum_e;
        o_head.fill(0.0);
        for (idx, pos) in (k_start..=q_pos).enumerate() {
            let p = scores[idx] * inv;
            let v_head = &v_cache[pos * kv_stride + kvh * hd..pos * kv_stride + (kvh + 1) * hd];
            for d in 0..hd {
                o_head[d] += p * v_head[d];
            }
        }
    });
}
