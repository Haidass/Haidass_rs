//! WAV I/O, resampling, ITU-R BS.1770-4 LUFS normalization, tail trimming,
//! portable `.irospk` speaker latent packs, acoustic Auto-QC guard, dialogue stitching,
//! and precomputed reference latent loading (`.irospk` / `.f32` / `.npy` / `.pt`).

use crate::config::SAMPLE_RATE;
use crate::pth::PtArchive;
use anyhow::{anyhow, bail, ensure, Context, Result};
use half::{bf16, f16};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Magic header for portable Irodori-RS speaker latent packs (`.irospk`).
pub const IROSPK_MAGIC: &[u8; 8] = b"IROSPK01";
const IROSPK_FLAG_FP16: u16 = 1 << 0;

/// Optional descriptive metadata embedded inside an `.irospk` speaker latent pack.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IroSpeakerMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub source_seconds: f64,
    #[serde(default)]
    pub source_clips: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_normalize_db: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_line: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_cfg_speaker: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_style_caption: Option<String>,
}

/// Fast check for whether a path is a portable `.irospk` speaker pack (by extension or file magic).
pub fn is_irospk_path(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("irospk"))
    {
        return true;
    }
    if let Ok(mut f) = std::fs::File::open(path) {
        use std::io::Read;
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_ok() && &magic == IROSPK_MAGIC {
            return true;
        }
    }
    false
}

/// Write a pre-encoded `[frames, latent_dim]` speaker latent into a portable `.irospk` binary pack.
///
/// With `fp16 = true` (recommended default), a 30s (750-frame × 32-dim) reference packs to ~48 KiB
/// with cosine similarity > 0.999999 vs FP32, and loads in <0.5 ms without running DACVAE Encoder.
pub fn write_irospk(
    path: &Path,
    latent: &[f32],
    frames: usize,
    latent_dim: usize,
    fp16: bool,
    meta: &IroSpeakerMeta,
) -> Result<()> {
    ensure!(
        frames > 0 && latent_dim > 0 && latent.len() == frames * latent_dim,
        "invalid latent shape ({frames}x{latent_dim}) for len {}",
        latent.len()
    );
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let meta_bytes = serde_json::to_vec(meta)?;
    let flags: u16 = if fp16 { IROSPK_FLAG_FP16 } else { 0 };
    let data_bytes_len = latent.len() * if fp16 { 2 } else { 4 };
    let mut out = Vec::with_capacity(24 + meta_bytes.len() + data_bytes_len);
    out.extend_from_slice(IROSPK_MAGIC);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(latent_dim as u16).to_le_bytes());
    out.extend_from_slice(&(frames as u32).to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta_bytes);
    if fp16 {
        for &v in latent {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
    } else {
        for &v in latent {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, &out).with_context(|| format!("write irospk {}", path.display()))?;
    Ok(())
}

/// Read a portable `.irospk` speaker latent pack into contiguous `(frames, Vec<f32>, IroSpeakerMeta)`.
pub fn read_irospk(path: &Path, expected_latent_dim: usize) -> Result<(usize, Vec<f32>, IroSpeakerMeta)> {
    let raw = std::fs::read(path).with_context(|| format!("read irospk {}", path.display()))?;
    ensure!(
        raw.len() >= 24 && &raw[0..8] == IROSPK_MAGIC,
        "invalid .irospk header in {}",
        path.display()
    );
    let flags = u16::from_le_bytes([raw[8], raw[9]]);
    let latent_dim = u16::from_le_bytes([raw[10], raw[11]]) as usize;
    let frames = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let _sr = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    let meta_len = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;
    ensure!(
        latent_dim == expected_latent_dim,
        ".irospk latent_dim={latent_dim} != expected {expected_latent_dim}"
    );
    let meta_end = 24usize
        .checked_add(meta_len)
        .ok_or_else(|| anyhow!(".irospk metadata length overflow"))?;
    ensure!(meta_end <= raw.len(), ".irospk metadata truncated");
    let meta: IroSpeakerMeta = if meta_len > 0 {
        serde_json::from_slice(&raw[24..meta_end]).unwrap_or_default()
    } else {
        IroSpeakerMeta::default()
    };
    let body = &raw[meta_end..];
    let elem_count = frames
        .checked_mul(latent_dim)
        .ok_or_else(|| anyhow!(".irospk element count overflow"))?;
    let is_fp16 = (flags & IROSPK_FLAG_FP16) != 0;
    let expected_bytes = elem_count * if is_fp16 { 2 } else { 4 };
    ensure!(
        body.len() == expected_bytes,
        ".irospk payload byte len {} != expected {expected_bytes}",
        body.len()
    );
    let data: Vec<f32> = if is_fp16 {
        body.chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    } else {
        body.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    Ok((frames, data, meta))
}

/// Read a WAV file and return mono `Vec<f32>` normalized to `[-1, 1]` along with its sample rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("open wav {}", path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader.samples::<f32>().collect::<std::result::Result<_, _>>()?,
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<std::result::Result<_, _>>()?,
        (SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 8_388_608.0))
            .collect::<std::result::Result<_, _>>()?,
        (SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2_147_483_648.0))
            .collect::<std::result::Result<_, _>>()?,
        (fmt, bits) => bail!("unsupported wav format {fmt:?} {bits}-bit"),
    };

    if ch == 1 {
        return Ok((interleaved, spec.sample_rate));
    }
    let frames = interleaved.len() / ch;
    let mut mono = Vec::with_capacity(frames);
    let inv = 1.0 / (ch as f32);
    for f in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            sum += interleaved[f * ch + c];
        }
        mono.push(sum * inv);
    }
    Ok((mono, spec.sample_rate))
}

/// Write mono 48 kHz 16-bit PCM WAV (with peak safety clamping to [-1, 1]).
pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer =
        WavWriter::create(path, spec).with_context(|| format!("create wav {}", path.display()))?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        writer.write_sample(q)?;
    }
    writer.finalize()?;
    Ok(())
}

/// High-quality Hann-windowed sinc resampler (half-width 16 taps) to target sample rate.
pub fn resample_mono(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || input.is_empty() {
        return input.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps = 16isize;
    let pi = std::f64::consts::PI;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let base = center.floor() as isize;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (base - half_taps + 1)..=(base + half_taps) {
            if k < 0 || (k as usize) >= input.len() {
                continue;
            }
            let x = center - (k as f64);
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                (pi * cutoff * x).sin() / (pi * x)
            };
            let win = 0.5 * (1.0 + (pi * x / (half_taps as f64)).cos());
            let w = sinc * win;
            sum += (input[k as usize] as f64) * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 { (sum / wsum) as f32 } else { 0.0 });
    }
    out
}

/// ITU-R BS.1770-4 K-weighted integrated loudness (LUFS) for 48 kHz mono,
/// matching `audiotools.AudioSignal.normalize(target_db)` + `ensure_max_of_audio()`.
pub fn normalize_loudness_48k(wav: &[f32], target_db: Option<f32>, ensure_max: bool) -> Vec<f32> {
    let mut out = wav.to_vec();
    if out.is_empty() {
        return out;
    }

    if let Some(target) = target_db {
        // Stage 1: pre-filter (high shelf) at 48 kHz (exact pyloudnorm/audiotools K-weighting coefficients)
        let b1 = [1.5351828863637502f64, -2.691804030199196, 1.198426263333146];
        let a1 = [-1.6906995865986896f64, 0.7325047060963897];
        // Stage 2: RLB high-pass filter at 48 kHz (exact pyloudnorm/audiotools coefficients)
        let b2 = [0.9950442970178917f64, -1.9900885940357833, 0.9950442970178917];
        let a2 = [-1.990076284018423f64, 0.9901009040531438];

        let mut y1 = vec![0.0f64; out.len()];
        let (mut x_1, mut x_2, mut y_1, mut y_2) = (0.0, 0.0, 0.0, 0.0);
        for (i, &s) in out.iter().enumerate() {
            let x = s as f64;
            let y = b1[0] * x + b1[1] * x_1 + b1[2] * x_2 - a1[0] * y_1 - a1[1] * y_2;
            y1[i] = y;
            x_2 = x_1;
            x_1 = x;
            y_2 = y_1;
            y_1 = y;
        }
        let mut y2 = vec![0.0f64; out.len()];
        let (mut x_1, mut x_2, mut y_1, mut y_2) = (0.0, 0.0, 0.0, 0.0);
        for (i, &x) in y1.iter().enumerate() {
            let y = b2[0] * x + b2[1] * x_1 + b2[2] * x_2 - a2[0] * y_1 - a2[1] * y_2;
            y2[i] = y;
            x_2 = x_1;
            x_1 = x;
            y_2 = y_1;
            y_1 = y;
        }

        // Gated 400 ms blocks (19200 samples), 75% overlap (step 4800)
        let block = 19_200usize;
        let step = 4_800usize;
        let lufs = if y2.len() >= block {
            let mut energies = Vec::new();
            let mut pos = 0;
            while pos + block <= y2.len() {
                let z = y2[pos..pos + block].iter().map(|v| v * v).sum::<f64>() / (block as f64);
                energies.push(z);
                pos += step;
            }
            let abs_gate = 10.0f64.powf((-70.0 + 0.691) / 10.0);
            let above_abs: Vec<f64> = energies.into_iter().filter(|&z| z > abs_gate).collect();
            if above_abs.is_empty() {
                f64::NEG_INFINITY
            } else {
                let mean_abs = above_abs.iter().sum::<f64>() / (above_abs.len() as f64);
                let rel_thresh = mean_abs * 10.0f64.powf(-10.0 / 10.0);
                let above_rel: Vec<f64> = above_abs.into_iter().filter(|&z| z > rel_thresh).collect();
                if above_rel.is_empty() {
                    -0.691 + 10.0 * mean_abs.log10()
                } else {
                    let mean_rel = above_rel.iter().sum::<f64>() / (above_rel.len() as f64);
                    -0.691 + 10.0 * mean_rel.log10()
                }
            }
        } else {
            let z = y2.iter().map(|v| v * v).sum::<f64>() / (y2.len() as f64);
            if z > 1e-12 {
                -0.691 + 10.0 * z.log10()
            } else {
                f64::NEG_INFINITY
            }
        };

        if lufs.is_finite() {
            let gain = 10.0f64.powf(((target as f64) - lufs) / 20.0) as f32;
            for s in &mut out {
                *s *= gain;
            }
        }
        // audiotools normalize always applies ensure_max_of_audio()
        let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if peak.is_finite() && peak > 1.0 {
            let inv = 1.0 / peak;
            for s in &mut out {
                *s *= inv;
            }
        }
    } else if ensure_max {
        let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if peak.is_finite() && peak > 1.0 {
            let inv = 1.0 / peak;
            for s in &mut out {
                *s *= inv;
            }
        }
    }
    out
}

/// Read, resample to 48 kHz mono, and optionally loudness-normalize a reference WAV.
pub fn load_reference_wav_48k(
    path: &Path,
    normalize_db: Option<f32>,
    ensure_max: bool,
    max_seconds: Option<f64>,
) -> Result<Vec<f32>> {
    let (mut wav, sr) = read_wav_mono(path)?;
    if let Some(max_s) = max_seconds {
        if max_s > 0.0 {
            let cap = ((max_s * (sr as f64)) as usize).max(1);
            if wav.len() > cap {
                wav.truncate(cap);
            }
        }
    }
    let wav48 = resample_mono(&wav, sr, SAMPLE_RATE);
    Ok(normalize_loudness_48k(&wav48, normalize_db, ensure_max))
}

/// Exact port of `irodori_tts/audio_io.py::find_flattening_point`.
/// `latent` is `[frames, latent_dim]` contiguous f32.
pub fn find_flattening_point(
    latent: &[f32],
    latent_dim: usize,
    window_size: usize,
    std_threshold: f32,
    mean_threshold: f32,
) -> usize {
    if latent_dim == 0 || window_size == 0 {
        return latent.len() / latent_dim.max(1);
    }
    let total_frames = latent.len() / latent_dim;
    if total_frames == 0 {
        return 0;
    }
    let width = (window_size * latent_dim) as f64;
    for i in 0..total_frames {
        let end = (i + window_size).min(total_frames);
        let slice = &latent[i * latent_dim..end * latent_dim];
        // Remaining tail frames in window are zero-padded (matches PyTorch pad)
        let mut sum = 0.0f64;
        let mut sq_sum = 0.0f64;
        for &v in slice {
            let f = v as f64;
            sum += f;
            sq_sum += f * f;
        }
        let mean = sum / width;
        let var = (sq_sum / width - mean * mean).max(0.0);
        if var.sqrt() < (std_threshold as f64) && mean.abs() < (mean_threshold as f64) {
            return i;
        }
    }
    total_frames
}

/// Coerce latent tensor layout `(T, D)`, `(D, T)`, `(1, T, D)`, or `(1, D, T)` into contiguous `(T, D)`.
pub fn coerce_latent_layout(shape: &[usize], data: &[f32], latent_dim: usize) -> Result<(usize, Vec<f32>)> {
    let s2: (usize, usize) = match shape {
        &[a, b] => (a, b),
        &[1, a, b] => (a, b),
        other => bail!("unsupported reference latent shape {other:?}"),
    };
    ensure!(s2.0 * s2.1 == data.len(), "latent data len mismatch");
    if s2.1 == latent_dim {
        Ok((s2.0, data.to_vec()))
    } else if s2.0 == latent_dim {
        // Transpose (D, T) -> (T, D)
        let t = s2.1;
        let mut out = vec![0.0f32; t * latent_dim];
        for d in 0..latent_dim {
            for i in 0..t {
                out[i * latent_dim + d] = data[d * t + i];
            }
        }
        Ok((t, out))
    } else {
        bail!("cannot infer latent_dim={latent_dim} from shape {shape:?}")
    }
}

/// Load a precomputed reference latent from `.irospk`, `.f32` (raw LE f32 `[T, 32]`), `.npy`, or `.pt` (PyTorch ZIP).
pub fn load_precomputed_latent(path: &Path, latent_dim: usize) -> Result<(usize, Vec<f32>)> {
    if is_irospk_path(path) {
        let (frames, data, _meta) = read_irospk(path, latent_dim)?;
        return Ok((frames, data));
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "irospk" => {
            let (frames, data, _meta) = read_irospk(path, latent_dim)?;
            Ok((frames, data))
        }
        "f32" | "bin" => {
            let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            ensure!(
                raw.len() % (4 * latent_dim) == 0,
                "raw latent {} byte len {} not divisible by {}",
                path.display(),
                raw.len(),
                4 * latent_dim
            );
            let data: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let frames = data.len() / latent_dim;
            Ok((frames, data))
        }
        "pt" | "pth" => {
            let archive = PtArchive::open(path)?;
            let (shape, data) = archive.read_first_f32()?;
            coerce_latent_layout(&shape, &data, latent_dim)
        }
        "npy" => load_npy_latent(path, latent_dim),
        other => bail!("unsupported ref-latent extension '.{other}' for {}", path.display()),
    }
}

fn load_npy_latent(path: &Path, latent_dim: usize) -> Result<(usize, Vec<f32>)> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(raw.len() >= 10 && &raw[0..6] == b"\x93NUMPY", "invalid .npy magic");
    let major = raw[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10usize),
        2 | 3 => (u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize, 12usize),
        v => bail!("unsupported .npy version {v}"),
    };
    let data_start = hdr_start + hdr_len;
    ensure!(data_start <= raw.len(), ".npy header truncated");
    let hdr = std::str::from_utf8(&raw[hdr_start..data_start])?;
    let descr = extract_npy_field(hdr, "'descr'")
        .ok_or_else(|| anyhow!("missing descr in .npy header"))?;
    let shape_str = extract_npy_tuple(hdr, "'shape'")
        .ok_or_else(|| anyhow!("missing shape in .npy header"))?;
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|e| anyhow!("bad npy dim {s}: {e}")))
        .collect::<Result<Vec<_>>>()?;
    let body = &raw[data_start..];
    let data: Vec<f32> = match descr.as_str() {
        "<f4" | "f4" => body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        "<f2" | "f2" => body
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        "<V2" => body
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        other => bail!("unsupported .npy descr {other}"),
    };
    coerce_latent_layout(&shape, &data, latent_dim)
}

fn extract_npy_field(hdr: &str, key: &str) -> Option<String> {
    let idx = hdr.find(key)?;
    let rest = &hdr[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let q = after.chars().next()?;
    let inner = &after[q.len_utf8()..];
    let end = inner.find(q)?;
    Some(inner[..end].to_string())
}

fn extract_npy_tuple(hdr: &str, key: &str) -> Option<String> {
    let idx = hdr.find(key)?;
    let rest = &hdr[idx + key.len()..];
    let lp = rest.find('(')?;
    let rp = rest[lp + 1..].find(')')?;
    Some(rest[lp + 1..lp + 1 + rp].to_string())
}

/// Zero-dependency pure-Rust acoustic quality guard report (`<1 ms` per utterance).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AudioQcReport {
    pub passed: bool,
    pub score: f32,
    pub peak: f32,
    pub clip_ratio: f32,
    pub rms_dbfs: f32,
    pub active_ratio: f32,
    pub trailing_silence_sec: f32,
    pub has_non_finite: bool,
    pub reason: &'static str,
}

/// Inspect synthesized audio for catastrophic bad-seed artifacts (NaN/Inf, dead silence,
/// severe clipping, collapsed activity, or excessive dead trailing air).
pub fn evaluate_audio_qc(samples: &[f32], sample_rate: u32) -> AudioQcReport {
    if samples.is_empty() || sample_rate == 0 {
        return AudioQcReport {
            passed: false,
            score: 0.0,
            peak: 0.0,
            clip_ratio: 0.0,
            rms_dbfs: -120.0,
            active_ratio: 0.0,
            trailing_silence_sec: 0.0,
            has_non_finite: false,
            reason: "empty",
        };
    }

    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut clipped = 0usize;
    for &s in samples {
        if !s.is_finite() {
            return AudioQcReport {
                passed: false,
                score: 0.0,
                peak: f32::NAN,
                clip_ratio: 1.0,
                rms_dbfs: -120.0,
                active_ratio: 0.0,
                trailing_silence_sec: 0.0,
                has_non_finite: true,
                reason: "non_finite",
            };
        }
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if a >= 0.999 {
            clipped += 1;
        }
        sum_sq += (s as f64) * (s as f64);
    }

    let n = samples.len();
    let total_sec = (n as f64) / (sample_rate as f64);
    let rms = (sum_sq / (n as f64)).sqrt();
    let rms_dbfs = if rms > 1e-10 {
        (20.0 * rms.log10()) as f32
    } else {
        -120.0
    };
    let clip_ratio = (clipped as f32) / (n as f32);

    // 50 ms energy frames for speech activity and trailing dead-air detection
    let win = ((sample_rate as usize) / 20).max(1);
    let active_rms_thresh = 10.0f64.powf(-45.0 / 20.0); // -45 dBFS
    let mut total_frames = 0usize;
    let mut active_frames = 0usize;
    let mut last_active_frame: Option<usize> = None;
    for (fi, chunk) in samples.chunks(win).enumerate() {
        total_frames += 1;
        let fr_rms = (chunk.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (chunk.len() as f64))
            .sqrt();
        if fr_rms > active_rms_thresh {
            active_frames += 1;
            last_active_frame = Some(fi);
        }
    }
    let active_ratio = if total_frames > 0 {
        (active_frames as f32) / (total_frames as f32)
    } else {
        0.0
    };
    let trailing_frames = match last_active_frame {
        Some(idx) => total_frames.saturating_sub(idx + 1),
        None => total_frames,
    };
    let trailing_silence_sec = (trailing_frames as f32) * (win as f32) / (sample_rate as f32);

    let mut score = 100.0f32;
    let mut reason: &'static str = "ok";
    let mut passed = true;

    if rms_dbfs < -42.0 {
        passed = false;
        reason = "too_quiet";
        score -= 60.0;
    } else if rms_dbfs < -34.0 {
        score -= 10.0;
    }

    if clip_ratio > 0.005 {
        passed = false;
        if reason == "ok" {
            reason = "excessive_clipping";
        }
        score -= (clip_ratio * 2000.0).min(50.0);
    } else if clip_ratio > 0.001 {
        score -= clip_ratio * 1500.0;
    }

    if total_sec > 1.5 && active_ratio < 0.12 {
        passed = false;
        if reason == "ok" {
            reason = "low_activity";
        }
        score -= 40.0;
    }

    if total_sec > 3.5 && trailing_silence_sec > 2.5 {
        passed = false;
        if reason == "ok" {
            reason = "trailing_silence";
        }
        score -= ((trailing_silence_sec - 2.0) * 12.0).min(30.0);
    }

    AudioQcReport {
        passed,
        score: score.clamp(0.0, 100.0),
        peak,
        clip_ratio,
        rms_dbfs,
        active_ratio,
        trailing_silence_sec,
        has_non_finite: false,
        reason,
    }
}

/// One dialogue segment ready for multi-speaker timeline stitching and optional SRT export.
#[derive(Debug, Clone)]
pub struct DialogueAudioSegment {
    pub speaker: String,
    pub text: String,
    pub samples: Vec<f32>,
    /// Pause (ms) inserted *after* this segment. Negative values create comic crosstalk overlap!
    pub gap_after_ms: i32,
}

/// One time-aligned subtitle entry emitted by `stitch_dialogue_segments`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueTimingCue {
    pub index: usize,
    pub speaker: String,
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Stitch multi-speaker dialogue segments with 5 ms click-free edge fades, configurable pause or
/// negative overlap (crosstalk mixing with soft peak protection), and frame-accurate timing cues.
pub fn stitch_dialogue_segments(
    segments: &[DialogueAudioSegment],
    sample_rate: u32,
) -> (Vec<f32>, Vec<DialogueTimingCue>) {
    if segments.is_empty() || sample_rate == 0 {
        return (Vec::new(), Vec::new());
    }
    let fade = ((sample_rate as usize) / 200).max(1); // 5 ms edge fade
    let mut cursor: usize = 0;
    let mut starts: Vec<usize> = Vec::with_capacity(segments.len());
    let mut total_len: usize = 0;

    for (i, seg) in segments.iter().enumerate() {
        starts.push(cursor);
        let seg_end = cursor + seg.samples.len();
        if seg_end > total_len {
            total_len = seg_end;
        }
        if i + 1 < segments.len() {
            let delta_samples = ((seg.gap_after_ms as f64) * (sample_rate as f64) / 1000.0).round() as isize;
            if delta_samples >= 0 {
                cursor = seg_end + (delta_samples as usize);
            } else {
                // Clamp overlap to at most 40% of current segment length so voices stay intelligible
                let max_ov = (seg.samples.len() * 2) / 5;
                let ov = ((-delta_samples) as usize).min(max_ov);
                cursor = seg_end.saturating_sub(ov);
            }
        }
    }

    let mut out = vec![0.0f32; total_len];
    let mut cues = Vec::with_capacity(segments.len());
    let inv_sr = 1.0 / (sample_rate as f64);

    for (i, (seg, &start)) in segments.iter().zip(starts.iter()).enumerate() {
        let len = seg.samples.len();
        let f = fade.min(len / 2);
        for (j, &s) in seg.samples.iter().enumerate() {
            let mut gain = 1.0f32;
            if f > 0 && j < f {
                gain = (j as f32) / (f as f32);
            } else if f > 0 && j + f >= len {
                gain = ((len - 1 - j) as f32) / (f as f32);
            }
            out[start + j] += s * gain;
        }
        cues.push(DialogueTimingCue {
            index: i + 1,
            speaker: seg.speaker.clone(),
            text: seg.text.clone(),
            start_sec: (start as f64) * inv_sr,
            end_sec: ((start + len) as f64) * inv_sr,
        });
    }

    // Soft peak protection if overlapping turns exceeded 0 dBFS
    let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if peak.is_finite() && peak > 0.99 {
        let scale = 0.99 / peak;
        for s in &mut out {
            *s *= scale;
        }
    }
    (out, cues)
}

/// Format seconds into standard SubRip (`.srt`) timestamp `HH:MM:SS,mmm`.
pub fn format_srt_timestamp(sec: f64) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

/// Render timing cues as a UTF-8 `.srt` subtitle string.
pub fn render_srt(cues: &[DialogueTimingCue], include_speaker: bool) -> String {
    let mut out = String::new();
    for c in cues {
        out.push_str(&format!(
            "{}\n{} --> {}\n",
            c.index,
            format_srt_timestamp(c.start_sec),
            format_srt_timestamp(c.end_sec),
        ));
        if include_speaker && !c.speaker.is_empty() {
            out.push_str(&format!("[{}] {}\n\n", c.speaker, c.text));
        } else {
            out.push_str(&format!("{}\n\n", c.text));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_irospk_roundtrip_fp16_and_fp32() {
        let frames = 25usize;
        let dim = 32usize;
        let mut lat = Vec::with_capacity(frames * dim);
        for i in 0..(frames * dim) {
            lat.push(((i as f32) * 0.037).sin() * 1.75);
        }
        let meta = IroSpeakerMeta {
            name: Some("Synthetic Test Voice".into()),
            source_seconds: 1.0,
            source_clips: 1,
            ref_normalize_db: Some(-16.0),
            sample_line: Some("こんにちは！".into()),
            default_cfg_speaker: Some(3.5),
            default_style_caption: None,
        };
        let dir = std::env::temp_dir().join("iro_test_irospk");
        let p16 = dir.join("test_fp16.irospk");
        let p32 = dir.join("test_fp32.irospk");
        write_irospk(&p16, &lat, frames, dim, true, &meta).unwrap();
        write_irospk(&p32, &lat, frames, dim, false, &meta).unwrap();

        assert!(is_irospk_path(&p16));
        let (f16_n, d16, m16) = read_irospk(&p16, dim).unwrap();
        assert_eq!(f16_n, frames);
        assert_eq!(m16.name.as_deref(), Some("Synthetic Test Voice"));
        assert_eq!(m16.default_cfg_speaker, Some(3.5));

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (a, b) in lat.iter().zip(d16.iter()) {
            dot += (*a as f64) * (*b as f64);
            na += (*a as f64) * (*a as f64);
            nb += (*b as f64) * (*b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.99999, "fp16 irospk cosine too low: {cos}");

        let (f32_n, d32) = load_precomputed_latent(&p32, dim).unwrap();
        assert_eq!(f32_n, frames);
        assert_eq!(d32, lat);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_audio_qc_guard_detects_bad_and_passes_clean() {
        let sr = 48_000u32;
        // Clean 2s 440 Hz tone at -12 dBFS
        let clean: Vec<f32> = (0..(sr as usize * 2))
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        let ok = evaluate_audio_qc(&clean, sr);
        assert!(ok.passed, "expected clean clip to pass: {ok:?}");
        assert!(ok.score >= 95.0);

        // Silent clip
        let silent = vec![0.0f32; sr as usize * 2];
        let q_sil = evaluate_audio_qc(&silent, sr);
        assert!(!q_sil.passed);
        assert_eq!(q_sil.reason, "too_quiet");

        // Clipped clip
        let clipped = vec![1.0f32; sr as usize];
        let q_clip = evaluate_audio_qc(&clipped, sr);
        assert!(!q_clip.passed);
        assert_eq!(q_clip.reason, "excessive_clipping");

        // NaN clip
        let mut bad = clean.clone();
        bad[100] = f32::NAN;
        let q_nan = evaluate_audio_qc(&bad, sr);
        assert!(!q_nan.passed);
        assert_eq!(q_nan.reason, "non_finite");

        // Excessive trailing silence (1s speech + 3.2s dead air)
        let mut tail = clean[..sr as usize].to_vec();
        tail.extend(std::iter::repeat(0.0f32).take((sr as usize) * 32 / 10));
        let q_tail = evaluate_audio_qc(&tail, sr);
        assert!(!q_tail.passed);
        assert_eq!(q_tail.reason, "trailing_silence");
    }

    #[test]
    fn test_dialogue_stitch_pause_overlap_and_srt() {
        let sr = 1000u32; // easy sample math: 1 sample = 1 ms
        let segs = vec![
            DialogueAudioSegment {
                speaker: "Alice".into(),
                text: "Hello!".into(),
                samples: vec![0.4f32; 1000],
                gap_after_ms: 200,
            },
            DialogueAudioSegment {
                speaker: "Bob".into(),
                text: "Hey!".into(),
                samples: vec![0.5f32; 1000],
                gap_after_ms: -100, // overlap 100 ms!
            },
            DialogueAudioSegment {
                speaker: "Alice".into(),
                text: "Wait!".into(),
                samples: vec![0.6f32; 500],
                gap_after_ms: 0,
            },
        ];
        let (pcm, cues) = stitch_dialogue_segments(&segs, sr);
        // Seg0: 0..1000, gap 200 -> Seg1: 1200..2200, overlap 100 -> Seg2: 2100..2600
        assert_eq!(pcm.len(), 2600);
        assert_eq!(cues.len(), 3);
        assert!((cues[1].start_sec - 1.2).abs() < 1e-6);
        assert!((cues[2].start_sec - 2.1).abs() < 1e-6);
        let srt = render_srt(&cues, true);
        assert!(srt.contains("00:00:01,200 --> 00:00:02,200"));
        assert!(srt.contains("[Bob] Hey!"));
    }
}
