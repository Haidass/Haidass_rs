use crate::gguf::GgufFile;
use crate::nn::conv1d_same_reflect_ct;
use anyhow::Result;
use rayon::prelude::*;

struct Tdnn {
    w: Vec<f32>, // [OC, IC, K]
    b: Vec<f32>, // [OC]
    k: usize,
    ic: usize,
    oc: usize,
}

impl Tdnn {
    fn load(gguf: &GgufFile, prefix: &str) -> Result<Self> {
        let info = gguf.tensor_info(&format!("{}.weight", prefix))?;
        let k = info.dims[0];
        let ic = info.dims[1];
        let oc = info.dims[2];
        let w = gguf.load_f32(&format!("{}.weight", prefix))?;
        let b = gguf.load_f32(&format!("{}.bias", prefix))?;
        Ok(Self { w, b, k, ic, oc })
    }

    fn forward_relu(&self, x: &[f32], t_len: usize, dilation: usize) -> Vec<f32> {
        let mut y = conv1d_same_reflect_ct(x, &self.w, &self.b, self.ic, self.oc, t_len, self.k, dilation);
        for v in y.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        y
    }
}

struct SeBlock {
    conv1: Tdnn,
    conv2: Tdnn,
}

struct Res2NetBlock {
    tdnn1: Tdnn,
    branches: Vec<Tdnn>, // 7 branches
    tdnn2: Tdnn,
    se: SeBlock,
    dilation: usize,
}

pub struct SpeakerEncoder {
    pub enc_dim: usize,
    pub sample_rate: usize,
    conv0: Tdnn,
    blocks: [Res2NetBlock; 3],
    mfa: Tdnn,
    asp_tdnn: Tdnn,
    asp_conv: Tdnn,
    fc: Tdnn,
}

impl SpeakerEncoder {
    pub fn load_opt(gguf: &GgufFile) -> Result<Option<Self>> {
        if !gguf.has_tensor("spk_enc.conv0.weight") {
            return Ok(None);
        }
        let enc_dim = gguf.get_u32("qwen3-tts.spk_enc.embedding_length")? as usize;
        let sample_rate = gguf.get_u32_opt("qwen3-tts.spk_enc.sample_rate").unwrap_or(24000) as usize;
        let conv0 = Tdnn::load(gguf, "spk_enc.conv0")?;

        let load_block = |idx: usize, dilation: usize| -> Result<Res2NetBlock> {
            let p = format!("spk_enc.blk.{}", idx);
            let tdnn1 = Tdnn::load(gguf, &format!("{}.tdnn1", p))?;
            let mut branches = Vec::with_capacity(7);
            for i in 0..7 {
                branches.push(Tdnn::load(gguf, &format!("{}.res2net.{}", p, i))?);
            }
            let tdnn2 = Tdnn::load(gguf, &format!("{}.tdnn2", p))?;
            let se = SeBlock {
                conv1: Tdnn::load(gguf, &format!("{}.se.conv1", p))?,
                conv2: Tdnn::load(gguf, &format!("{}.se.conv2", p))?,
            };
            Ok(Res2NetBlock {
                tdnn1,
                branches,
                tdnn2,
                se,
                dilation,
            })
        };

        let blocks = [
            load_block(1, 2)?,
            load_block(2, 3)?,
            load_block(3, 4)?,
        ];
        let mfa = Tdnn::load(gguf, "spk_enc.mfa")?;
        let asp_tdnn = Tdnn::load(gguf, "spk_enc.asp.tdnn")?;
        let asp_conv = Tdnn::load(gguf, "spk_enc.asp.conv")?;
        let fc = Tdnn::load(gguf, "spk_enc.fc")?;

        Ok(Some(Self {
            enc_dim,
            sample_rate,
            conv0,
            blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            fc,
        }))
    }

    /// Extract L2-unnormalized speaker embedding `[enc_dim]` from 24 kHz mono audio.
    pub fn extract(&self, audio_24k: &[f32]) -> Vec<f32> {
        let (mel, t_frames) = compute_log_mel_128(audio_24k, self.sample_rate);
        let h0 = self.conv0.forward_relu(&mel, t_frames, 1); // [512, T]
        let h1 = run_res2net_block(&self.blocks[0], &h0, t_frames);
        let h2 = run_res2net_block(&self.blocks[1], &h1, t_frames);
        let h3 = run_res2net_block(&self.blocks[2], &h2, t_frames);

        // Concat [h1, h2, h3] along channel -> [1536, T]
        let mut cat = Vec::with_capacity(h1.len() + h2.len() + h3.len());
        cat.extend_from_slice(&h1);
        cat.extend_from_slice(&h2);
        cat.extend_from_slice(&h3);

        let mfa_out = self.mfa.forward_relu(&cat, t_frames, 1); // [1536, T]
        let stats = run_asp(&self.asp_tdnn, &self.asp_conv, &mfa_out, 1536, t_frames); // [3072, 1]
        conv1d_same_reflect_ct(&stats, &self.fc.w, &self.fc.b, self.fc.ic, self.fc.oc, 1, self.fc.k, 1)
    }
}

fn run_res2net_block(blk: &Res2NetBlock, x: &[f32], t_len: usize) -> Vec<f32> {
    let h = blk.tdnn1.forward_relu(x, t_len, 1); // [512, T]
    let c = blk.tdnn1.oc;
    let scale = 8usize;
    let cs = c / scale;

    // Res2Net 8-chunk split
    let mut chunks_out: Vec<Vec<f32>> = Vec::with_capacity(scale);
    chunks_out.push(h[0..cs * t_len].to_vec());
    for i in 1..scale {
        let cur = &h[i * cs * t_len..(i + 1) * cs * t_len];
        let inp: Vec<f32> = if i >= 2 {
            let prev = &chunks_out[i - 1];
            cur.iter().zip(prev.iter()).map(|(&a, &b)| a + b).collect()
        } else {
            cur.to_vec()
        };
        chunks_out.push(blk.branches[i - 1].forward_relu(&inp, t_len, blk.dilation));
    }
    let mut rn_out = Vec::with_capacity(c * t_len);
    for ch in &chunks_out {
        rn_out.extend_from_slice(ch);
    }

    let mut h2 = blk.tdnn2.forward_relu(&rn_out, t_len, 1);

    // Squeeze-and-Excitation
    let mut mean = vec![0.0f32; c];
    for ch in 0..c {
        let row = &h2[ch * t_len..(ch + 1) * t_len];
        mean[ch] = row.iter().sum::<f32>() / t_len as f32;
    }
    let se1 = blk.se.conv1.forward_relu(&mean, 1, 1);
    let mut se2 = conv1d_same_reflect_ct(
        &se1,
        &blk.se.conv2.w,
        &blk.se.conv2.b,
        blk.se.conv2.ic,
        blk.se.conv2.oc,
        1,
        blk.se.conv2.k,
        1,
    );
    for v in se2.iter_mut() {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
    for ch in 0..c {
        let g = se2[ch];
        let row = &mut h2[ch * t_len..(ch + 1) * t_len];
        let res = &x[ch * t_len..(ch + 1) * t_len];
        for t in 0..t_len {
            row[t] = row[t] * g + res[t];
        }
    }
    h2
}

fn run_asp(tdnn: &Tdnn, conv: &Tdnn, x: &[f32], c: usize, t_len: usize) -> Vec<f32> {
    let mut mean = vec![0.0f32; c];
    let mut std = vec![0.0f32; c];
    for ch in 0..c {
        let row = &x[ch * t_len..(ch + 1) * t_len];
        let m = row.iter().sum::<f32>() / t_len as f32;
        let var = row.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / t_len as f32;
        mean[ch] = m;
        std[ch] = (var + 1e-12).sqrt();
    }

    // Build [3*C, T] = [x, mean_rep, std_rep]
    let mut cat = vec![0.0f32; 3 * c * t_len];
    cat[0..c * t_len].copy_from_slice(x);
    for ch in 0..c {
        cat[(c + ch) * t_len..(c + ch + 1) * t_len].fill(mean[ch]);
        cat[(2 * c + ch) * t_len..(2 * c + ch + 1) * t_len].fill(std[ch]);
    }

    let mut a = tdnn.forward_relu(&cat, t_len, 1);
    for v in a.iter_mut() {
        *v = v.tanh();
    }
    let mut logits = conv1d_same_reflect_ct(&a, &conv.w, &conv.b, conv.ic, conv.oc, t_len, conv.k, 1);

    // Softmax along T per channel, then weighted mean & std
    let mut stats = vec![0.0f32; 2 * c];
    for ch in 0..c {
        let w_row = &mut logits[ch * t_len..(ch + 1) * t_len];
        let max_v = w_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f32;
        for v in w_row.iter_mut() {
            *v = (*v - max_v).exp();
            sum_e += *v;
        }
        let inv = 1.0 / sum_e;
        let x_row = &x[ch * t_len..(ch + 1) * t_len];
        let mut wm = 0.0f32;
        for t in 0..t_len {
            let p = w_row[t] * inv;
            w_row[t] = p;
            wm += p * x_row[t];
        }
        let mut wv = 0.0f32;
        for t in 0..t_len {
            let d = x_row[t] - wm;
            wv += w_row[t] * d * d;
        }
        stats[ch] = wm;
        stats[c + ch] = (wv + 1e-12).sqrt();
    }
    stats
}

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f32.ln() / 27.0;
    if hz < min_log_hz {
        hz / f_sp
    } else {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f32.ln() / 27.0;
    if mel < min_log_mel {
        f_sp * mel
    } else {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    }
}

/// 128-bin Slaney log-mel spectrogram matching Qwen3-TTS `mel_spectrogram()`.
/// Returns `([128, T_frames] channel-major, T_frames)`.
pub fn compute_log_mel_128(audio: &[f32], sr: usize) -> (Vec<f32>, usize) {
    let n_fft = 1024usize;
    let hop = 256usize;
    let n_mels = 128usize;
    let n_freq = n_fft / 2 + 1;
    let pad = (n_fft - hop) / 2;

    // Reflect pad audio
    let n = audio.len();
    let mut padded = vec![0.0f32; n + 2 * pad];
    for i in 0..pad {
        let idx = (pad - i).min(n.saturating_sub(1));
        padded[i] = audio[idx];
    }
    padded[pad..pad + n].copy_from_slice(audio);
    for i in 0..pad {
        let idx = n.saturating_sub(2 + i);
        padded[pad + n + i] = audio[idx];
    }

    let t_frames = (padded.len().saturating_sub(n_fft)) / hop + 1;

    // Periodic Hann window
    let hann: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos() as f32))
        .collect();

    // Slaney mel filterbank [n_mels, n_freq]
    let fmin = 0.0f32;
    let fmax = (sr as f32) * 0.5;
    let mmin = hz_to_mel_slaney(fmin);
    let mmax = hz_to_mel_slaney(fmax);
    let hz_pts: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hz_slaney(mmin + (mmax - mmin) * i as f32 / (n_mels + 1) as f32))
        .collect();
    let fft_freqs: Vec<f32> = (0..n_freq)
        .map(|k| k as f32 * sr as f32 / n_fft as f32)
        .collect();
    let mut mel_basis = vec![0.0f32; n_mels * n_freq];
    for m in 0..n_mels {
        let lo = hz_pts[m];
        let md = hz_pts[m + 1];
        let hi = hz_pts[m + 2];
        let enorm = 2.0 / (hi - lo);
        for k in 0..n_freq {
            let f = fft_freqs[k];
            let w = ((f - lo) / (md - lo)).min((hi - f) / (hi - md)).max(0.0);
            mel_basis[m * n_freq + k] = w * enorm;
        }
    }

    // Radix-2 FFT (N=1024) per frame in parallel -> [T_frames, n_mels]
    let frame_mels: Vec<Vec<f32>> = (0..t_frames)
        .into_par_iter()
        .map(|t| {
            let start = t * hop;
            let mut re = [0.0f32; 1024];
            let mut im = [0.0f32; 1024];
            for i in 0..n_fft {
                re[i] = padded[start + i] * hann[i];
            }
            fft_1024(&mut re, &mut im);
            let mut mag = [0.0f32; 513];
            for k in 0..n_freq {
                mag[k] = (re[k] * re[k] + im[k] * im[k] + 1e-9).sqrt();
            }
            let mut row = vec![0.0f32; n_mels];
            for m in 0..n_mels {
                let mut acc = 0.0f32;
                let mb = &mel_basis[m * n_freq..(m + 1) * n_freq];
                for k in 0..n_freq {
                    acc += mb[k] * mag[k];
                }
                row[m] = acc.max(1e-5).ln();
            }
            row
        })
        .collect();

    // Transpose to channel-major [n_mels, T_frames]
    let mut out = vec![0.0f32; n_mels * t_frames];
    for t in 0..t_frames {
        for m in 0..n_mels {
            out[m * t_frames + t] = frame_mels[t][m];
        }
    }
    (out, t_frames)
}

/// In-place radix-2 Cooley-Tukey FFT for N=1024.
fn fft_1024(re: &mut [f32; 1024], im: &mut [f32; 1024]) {
    let n = 1024usize;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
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
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * std::f64::consts::PI / (len as f64);
        let wlen_re = ang.cos() as f32;
        let wlen_im = ang.sin() as f32;
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}
