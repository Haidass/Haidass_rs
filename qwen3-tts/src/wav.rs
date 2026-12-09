use anyhow::{Result, bail};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub const SAMPLE_RATE: u32 = 24_000;

/// Write 24 kHz mono 16-bit PCM WAV.
pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let mut file = File::create(path)?;
    let num_samples = samples.len();
    let data_bytes = (num_samples * 2) as u32;
    let riff_size = 36 + data_bytes;
    let byte_rate = sample_rate * 2;

    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVE")?;
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?; // fmt chunk size
    file.write_all(&1u16.to_le_bytes())?; // PCM
    file.write_all(&1u16.to_le_bytes())?; // mono
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?; // block align
    file.write_all(&16u16.to_le_bytes())?; // bits per sample
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;

    let mut pcm = Vec::with_capacity(num_samples * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let v = (clamped * 32767.0).round() as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&pcm)?;
    Ok(())
}

/// Read WAV file (PCM16, PCM24, PCM32, IEEE F32), downmix to mono, and resample to `target_sr`.
pub fn read_wav_mono_resampled(path: &Path, target_sr: u32) -> Result<Vec<f32>> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("Unsupported WAV header in {}", path.display());
    }

    let mut pos = 12usize;
    let mut audio_fmt: u16 = 0;
    let mut channels: u16 = 0;
    let mut src_sr: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?) as usize;
        pos += 8;
        if pos + sz > bytes.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            audio_fmt = u16::from_le_bytes(bytes[pos..pos + 2].try_into()?);
            channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into()?);
            src_sr = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?);
            bits_per_sample = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into()?);
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..pos + sz]);
            break;
        }
        pos += sz + (sz & 1);
    }

    let data = data_slice.ok_or_else(|| anyhow::anyhow!("WAV file has no data chunk"))?;
    if channels == 0 || src_sr == 0 {
        bail!("Invalid WAV fmt chunk");
    }

    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            let n_frames = data.len() / (2 * ch);
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0;
                    acc += s;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (1, 24) => {
            let n_frames = data.len() / (3 * ch);
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 3;
                    let raw = (data[off] as i32)
                        | ((data[off + 1] as i32) << 8)
                        | ((data[off + 2] as i32) << 16);
                    let signed = if raw & 0x800000 != 0 {
                        raw | !0xFFFFFF
                    } else {
                        raw
                    };
                    acc += signed as f32 / 8_388_608.0;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (1, 32) => {
            let n_frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    let s = i32::from_le_bytes(data[off..off + 4].try_into()?) as f32
                        / 2_147_483_648.0;
                    acc += s;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (3, 32) => {
            let n_frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    acc += f32::from_le_bytes(data[off..off + 4].try_into()?);
                }
                out.push(acc / ch as f32);
            }
            out
        }
        _ => bail!(
            "Unsupported WAV format={} bits_per_sample={}",
            audio_fmt,
            bits_per_sample
        ),
    };

    if src_sr == target_sr || mono.is_empty() {
        return Ok(mono);
    }

    // High-quality windowed-sinc resampling to target_sr.
    Ok(resample_sinc(&mono, src_sr, target_sr))
}

fn resample_sinc(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let cutoff = ratio.min(1.0) * 0.95;
    let half_width = 16isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center - half_width)..=(center + half_width) {
            if k < 0 || k >= input.len() as isize {
                continue;
            }
            let x = src_pos - k as f64;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                let px = std::f64::consts::PI * x * cutoff;
                px.sin() / px
            };
            // Hann window over [-half_width, half_width]
            let w = 0.5
                * (1.0
                    + (std::f64::consts::PI * x / (half_width as f64 + 1.0)).cos());
            let coeff = sinc * w * cutoff;
            acc += input[k as usize] as f64 * coeff;
            wsum += coeff;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}
