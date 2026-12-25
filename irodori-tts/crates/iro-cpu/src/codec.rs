//! Pure-Rust CPU DACVAE 48 kHz Audio Codec (Strict FP32 & Compact F16W Decoder + Lazy Encoder).
//!
//! Key architectural highlights:
//! - Streaming PTH loading via `PtArchiveReader` (never holds the full 430 MiB ZIP in RAM).
//! - Exact weight-norm folding along original leading axis (`O` for Conv1d, `I` for ConvTranspose1d).
//! - Zero global `im2col` / `col2im`: uses implicit 7-tap dilated Conv1d + direct polyphase ConvTranspose1d
//!   + fused AVX2 Snake1d (`max_abs < 1e-5` full-waveform verified against scalar `f32::sin`).
//! - Exact receptive-field overlap-save (`±8` latent outer halo, `±9` H2 inner halo) +
//!   **dependency-frontier streaming**: computes Stage 0/1 strictly up to the exact frontier needed
//!   for the first 25-frame (1.0 s) PCM chunk, emits it immediately via `on_chunk`, then resumes
//!   the remaining Stage 0/1 rows without recomputing already-produced rows!

use crate::gemm_kernel::{
    conv1d_k7_implicit_parallel, conv1d_k7_vnni_prequant_parallel,
    conv7_mono_tanh_parallel, conv7_snake_conv1_res_f32_parallel, conv_transpose_polyphase_parallel,
    gemm_packed_parallel, gemm_packed_with_scratch_parallel, snake1d_parallel,
    snake1d_to_vnni_parallel, Epilogue, PackedMatrix, VnniActScratch,
};
use crate::pool::CpuPool;
use anyhow::{anyhow, ensure, Context, Result};
use iro_model::{PtArchiveReader, HOP_LENGTH};
use safetensors::SafeTensors;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuDacPrecision {
    /// Strict FP32 folded weights (~249 MiB orig / ~73 MiB w768) — zero weight quantization error vs PyTorch FP32.
    StrictFp32,
    /// Compact FP16 folded conv weights — F16C hardware decode to FP32 FMA.
    CompactF16W,
    /// Hybrid AVX-VNNI (`s1`/`s2` [and optional `s3`] ResUnit Conv7+Conv1 in block-FWHT W8A8;
    /// `proj`/`stem`/`s0`/`up_taps`/`Snake1d`/`residual`/`mono` strictly FP32).
    HybridVnni,
}

fn dac_vnni_max_stage() -> usize {
    match std::env::var("IRO_DAC_VNNI_MAX_STAGE").ok().as_deref() {
        Some("1") => 1, // s1 only
        Some("2") => 2, // s1 + s2 only (keep s3 strictly FP32 — proven fastest & cleanest 12-24kHz)
        Some("3") => 3, // s1 + s2 + s3
        _ => 2,
    }
}

fn dac_vnni_env_enabled() -> bool {
    std::env::var("IRO_DAC_VNNI").is_ok_and(|v| v != "0" && !v.is_empty())
}

fn dac_scratch_reuse_enabled() -> bool {
    !std::env::var("IRO_DAC_SCRATCH_REUSE").is_ok_and(|v| v == "0")
}

fn dac_slab_override() -> Option<usize> {
    std::env::var("IRO_DAC_SLAB_H2")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

#[derive(Debug, Clone, Default)]
pub struct CodecProfile {
    pub proj_stem_ms: f64,
    pub stage0_ms: f64,
    pub stage1_ms: f64,
    pub stage2_ms: f64,
    pub stage3_ms: f64,
    pub mono_ms: f64,
    pub sub_up_ms: f64,
    pub sub_snake0_ms: f64,
    pub sub_conv7_ms: f64,
    pub sub_conv1_ms: f64,
    pub sub_alloc_ms: f64,
    pub first_chunk_ms: f64,
    pub total_ms: f64,
}

#[derive(Default)]
struct DecoderScratch {
    emb: Vec<f32>,
    h0: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    h3: Vec<f32>,
    h4: Vec<f32>,
    ping: Vec<f32>,
    sa: Vec<f32>,
    sb: Vec<f32>,
    vnni_act: VnniActScratch,
}

struct CpuConvWeights {
    w: PackedMatrix,
    bias: Vec<f32>,
    out_ch: usize,
    _in_ch: usize,
    _k: usize,
}

struct CpuResidualUnit {
    alpha0: Vec<f32>,
    conv7: CpuConvWeights,
    alpha1: Vec<f32>,
    conv1: CpuConvWeights,
    dilation: usize,
}

struct CpuDecoderStage {
    alpha: Vec<f32>,
    /// `2 * stride` packed `[out_ch, in_ch]` matrices for direct polyphase ConvTranspose1d.
    up_taps: Vec<PackedMatrix>,
    up_bias: Vec<f32>,
    in_ch: usize,
    out_ch: usize,
    stride: usize,
    res: [CpuResidualUnit; 3],
}

struct CpuEncoderStage {
    res: [CpuResidualUnit; 3],
    alpha: Vec<f32>,
    down_w: PackedMatrix, // [out_ch, k * in_ch] tap-major
    down_bias: Vec<f32>,
    in_ch: usize,
    out_ch: usize,
    stride: usize,
    k: usize,
}

struct CpuEncoderWeights {
    stem: CpuConvWeights,
    stages: [CpuEncoderStage; 4],
    tail_alpha: Vec<f32>,
    tail_conv: CpuConvWeights,
    quant_in_proj: CpuConvWeights,
}

struct CpuDecoderWeights {
    dec_width: usize,               // 1536 (orig), 768 (DeNA w768-48k), or 384 (DeNA w384-48k)
    quant_out_proj: CpuConvWeights, // 32 -> 1024, k=1 (always FP32)
    dec_stem: CpuConvWeights,       // 1024 -> dec_width, k=7
    dec_stages: [CpuDecoderStage; 4],
    mono_alpha: Vec<f32>,           // [dec_width / 16]
    mono_w: Vec<f32>,               // [7 * (dec_width / 16)] tap-major FP32
    mono_bias: f32,
}

pub struct CpuDacvaeCodec {
    pt_path: PathBuf,
    pub precision: CpuDacPrecision,
    pub fast_snake: bool,
    pub weight_bytes: usize,

    dec: Option<CpuDecoderWeights>,
    enc: RefCell<Option<CpuEncoderWeights>>,
    scratch: RefCell<DecoderScratch>,
}

/// Exact FP32 weight-norm folding for Conv1d `[O, I, K]` -> tap-major row-major `[O, K * I]`.
fn fold_conv1d_rm(
    pt: &mut PtArchiveReader,
    prefix: &str,
) -> Result<(Vec<f32>, Vec<f32>, usize, usize, usize)> {
    let (sh_g, g) = pt.read_f32(&format!("{prefix}.weight_g"))?;
    let (sh_v, v) = pt.read_f32(&format!("{prefix}.weight_v"))?;
    let (_, bias) = pt.read_f32(&format!("{prefix}.bias"))?;
    ensure!(
        sh_v.len() == 3 && sh_g[0] == sh_v[0],
        "bad conv1d shape for {prefix}: g={sh_g:?} v={sh_v:?}"
    );
    let out_ch = sh_v[0];
    let in_ch = sh_v[1];
    let k = sh_v[2];
    let mut w_tap = vec![0.0f32; out_ch * k * in_ch];
    let row_elems = in_ch * k;
    for o in 0..out_ch {
        let base = o * row_elems;
        let mut ss = 0.0f64;
        for j in 0..row_elems {
            let val = v[base + j] as f64;
            ss += val * val;
        }
        let scale = (g[o] as f64) / ss.sqrt();
        let dst_base = o * row_elems;
        for ch in 0..in_ch {
            for tap in 0..k {
                let src_idx = base + ch * k + tap;
                let dst_idx = dst_base + tap * in_ch + ch;
                w_tap[dst_idx] = (v[src_idx] as f64 * scale) as f32;
            }
        }
    }
    Ok((w_tap, bias, out_ch, in_ch, k))
}

fn load_conv1d_packed(
    pt: &mut PtArchiveReader,
    prefix: &str,
    precision: CpuDacPrecision,
) -> Result<CpuConvWeights> {
    let (w_rm, bias, out_ch, in_ch, k) = fold_conv1d_rm(pt, prefix)?;
    let w = match precision {
        CpuDacPrecision::StrictFp32 | CpuDacPrecision::HybridVnni => {
            PackedMatrix::pack_f32(&w_rm, out_ch, k * in_ch)
        }
        CpuDacPrecision::CompactF16W => PackedMatrix::pack_f16_from_f32(&w_rm, out_ch, k * in_ch),
    };
    Ok(CpuConvWeights {
        w,
        bias,
        out_ch,
        _in_ch: in_ch,
        _k: k,
    })
}

/// Exact FP32 weight-norm folding for ConvTranspose1d `[I, O, 2*s]` ->
/// `2*s` separate packed matrices `[O, I]` (one per tap `0..2*s`).
fn load_conv_transpose_taps(
    pt: &mut PtArchiveReader,
    prefix: &str,
    stride: usize,
    precision: CpuDacPrecision,
) -> Result<(Vec<PackedMatrix>, Vec<f32>, usize, usize)> {
    let (sh_g, g) = pt.read_f32(&format!("{prefix}.weight_g"))?;
    let (sh_v, v) = pt.read_f32(&format!("{prefix}.weight_v"))?;
    let (_, bias) = pt.read_f32(&format!("{prefix}.bias"))?;
    let k = 2 * stride;
    ensure!(
        sh_v.len() == 3 && sh_g[0] == sh_v[0] && sh_v[2] == k,
        "bad conv_transpose shape for {prefix}: g={sh_g:?} v={sh_v:?}"
    );
    let in_ch = sh_v[0];
    let out_ch = sh_v[1];
    let row_elems = out_ch * k;

    // Fold along axis 0 (`in_ch`) strictly in FP32/FP64 first
    let mut scales = vec![0.0f64; in_ch];
    for ci in 0..in_ch {
        let base = ci * row_elems;
        let mut ss = 0.0f64;
        for j in 0..row_elems {
            let val = v[base + j] as f64;
            ss += val * val;
        }
        scales[ci] = (g[ci] as f64) / ss.sqrt();
    }

    // Build per-tap `[out_ch, in_ch]` packed matrices directly
    let mut taps = Vec::with_capacity(k);
    let mut tap_rm = vec![0.0f32; out_ch * in_ch];
    for tap in 0..k {
        for co in 0..out_ch {
            let dst_off = co * in_ch;
            for ci in 0..in_ch {
                let src_idx = ci * row_elems + co * k + tap;
                tap_rm[dst_off + ci] = (v[src_idx] as f64 * scales[ci]) as f32;
            }
        }
        let pm = match precision {
            CpuDacPrecision::StrictFp32 | CpuDacPrecision::HybridVnni => {
                PackedMatrix::pack_f32(&tap_rm, out_ch, in_ch)
            }
            CpuDacPrecision::CompactF16W => {
                PackedMatrix::pack_f16_from_f32(&tap_rm, out_ch, in_ch)
            }
        };
        taps.push(pm);
    }

    Ok((taps, bias, in_ch, out_ch))
}

fn load_res_unit(
    pt: &mut PtArchiveReader,
    prefix: &str,
    dilation: usize,
    precision: CpuDacPrecision,
) -> Result<CpuResidualUnit> {
    let (_, alpha0) = pt.read_f32(&format!("{prefix}.block.0.alpha"))?;
    let conv7 = load_conv1d_packed(pt, &format!("{prefix}.block.1"), precision)?;
    let (_, alpha1) = pt.read_f32(&format!("{prefix}.block.2.alpha"))?;
    let conv1 = load_conv1d_packed(pt, &format!("{prefix}.block.3"), precision)?;
    Ok(CpuResidualUnit {
        alpha0,
        conv7,
        alpha1,
        conv1,
        dilation,
    })
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing distilled decoder tensor {name}"))?;
    let shape = view.shape().to_vec();
    let bytes = view.data();
    ensure!(bytes.len() % 4 == 0, "expected f32 tensor for {name}");
    let mut out = vec![0.0f32; bytes.len() / 4];
    for (i, ch) in bytes.chunks_exact(4).enumerate() {
        out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
    }
    Ok((shape, out))
}

fn load_st_conv1d_rm(
    st: &SafeTensors<'_>,
    prefix: &str,
) -> Result<(Vec<f32>, Vec<f32>, usize, usize, usize)> {
    let (sh, raw) = read_st_f32(st, &format!("{prefix}.weight"))?;
    let (_, bias) = read_st_f32(st, &format!("{prefix}.bias"))?;
    ensure!(sh.len() == 3, "bad distilled conv1d shape {prefix}: {sh:?}");
    let (out_ch, in_ch, k) = (sh[0], sh[1], sh[2]);
    let mut w_tap = vec![0.0f32; out_ch * k * in_ch];
    for o in 0..out_ch {
        for ch in 0..in_ch {
            for tap in 0..k {
                w_tap[o * (k * in_ch) + tap * in_ch + ch] = raw[(o * in_ch + ch) * k + tap];
            }
        }
    }
    Ok((w_tap, bias, out_ch, in_ch, k))
}

fn load_st_conv1d_packed(
    st: &SafeTensors<'_>,
    prefix: &str,
    precision: CpuDacPrecision,
) -> Result<CpuConvWeights> {
    let (w_rm, bias, out_ch, in_ch, k) = load_st_conv1d_rm(st, prefix)?;
    let w = match precision {
        CpuDacPrecision::StrictFp32 | CpuDacPrecision::HybridVnni => {
            PackedMatrix::pack_f32(&w_rm, out_ch, k * in_ch)
        }
        CpuDacPrecision::CompactF16W => PackedMatrix::pack_f16_from_f32(&w_rm, out_ch, k * in_ch),
    };
    Ok(CpuConvWeights {
        w,
        bias,
        out_ch,
        _in_ch: in_ch,
        _k: k,
    })
}

fn load_st_conv_transpose_taps(
    st: &SafeTensors<'_>,
    prefix: &str,
    stride: usize,
    precision: CpuDacPrecision,
) -> Result<(Vec<PackedMatrix>, Vec<f32>, usize, usize)> {
    let (sh, raw) = read_st_f32(st, &format!("{prefix}.weight"))?;
    let (_, bias) = read_st_f32(st, &format!("{prefix}.bias"))?;
    let k = 2 * stride;
    ensure!(
        sh.len() == 3 && sh[2] == k,
        "bad distilled conv_transpose shape {prefix}: {sh:?}"
    );
    let (in_ch, out_ch) = (sh[0], sh[1]);
    let row_elems = out_ch * k;
    let mut taps = Vec::with_capacity(k);
    let mut tap_rm = vec![0.0f32; out_ch * in_ch];
    for tap in 0..k {
        for co in 0..out_ch {
            let dst_off = co * in_ch;
            for ci in 0..in_ch {
                tap_rm[dst_off + ci] = raw[ci * row_elems + co * k + tap];
            }
        }
        let pm = match precision {
            CpuDacPrecision::StrictFp32 | CpuDacPrecision::HybridVnni => {
                PackedMatrix::pack_f32(&tap_rm, out_ch, in_ch)
            }
            CpuDacPrecision::CompactF16W => PackedMatrix::pack_f16_from_f32(&tap_rm, out_ch, in_ch),
        };
        taps.push(pm);
    }
    Ok((taps, bias, in_ch, out_ch))
}

fn load_st_res_unit(
    st: &SafeTensors<'_>,
    prefix: &str,
    dilation: usize,
    precision: CpuDacPrecision,
    stage_idx: usize,
    vnni_pool: Option<&CpuPool>,
) -> Result<CpuResidualUnit> {
    let (_, alpha0) = read_st_f32(st, &format!("{prefix}.layers.0.alpha"))?;
    let (_, alpha1) = read_st_f32(st, &format!("{prefix}.layers.2.alpha"))?;
    let use_vnni_here = precision == CpuDacPrecision::HybridVnni
        && stage_idx >= 1
        && stage_idx <= dac_vnni_max_stage()
        && vnni_pool.is_some_and(|p| p.topology.has_avxvnni);

    let conv7 = if use_vnni_here {
        let (w_rm, bias, out_ch, in_ch, k) = load_st_conv1d_rm(st, &format!("{prefix}.layers.1"))?;
        let rot_len = if in_ch % 64 == 0 {
            64
        } else if in_ch % 32 == 0 {
            32
        } else if in_ch % 16 == 0 {
            16
        } else {
            0
        };
        let single_grp = std::env::var("IRO_CONV7_SINGLE_GROUP")
            .ok()
            .is_some_and(|v| v == "1");
        let g_len = if single_grp && (in_ch == 96 || in_ch == 192) {
            in_ch
        } else {
            rot_len
        };
        let w = if k == 7 && rot_len > 0 {
            PackedMatrix::pack_conv7_vnni_from_f32(
                vnni_pool.unwrap(),
                &w_rm,
                out_ch,
                in_ch,
                rot_len,
                g_len,
            )
        } else {
            PackedMatrix::pack_f32(&w_rm, out_ch, k * in_ch)
        };
        CpuConvWeights {
            w,
            bias,
            out_ch,
            _in_ch: in_ch,
            _k: k,
        }
    } else {
        load_st_conv1d_packed(st, &format!("{prefix}.layers.1"), precision)?
    };

    let conv1 = if use_vnni_here {
        let (w_rm, bias, out_ch, in_ch, k) = load_st_conv1d_rm(st, &format!("{prefix}.layers.3"))?;
        let w = if k == 1 && in_ch >= 96 && in_ch % 32 == 0 {
            PackedMatrix::pack_vnni_g64_from_f32(vnni_pool.unwrap(), &w_rm, out_ch, in_ch)
        } else {
            PackedMatrix::pack_f32(&w_rm, out_ch, k * in_ch)
        };
        CpuConvWeights {
            w,
            bias,
            out_ch,
            _in_ch: in_ch,
            _k: k,
        }
    } else {
        load_st_conv1d_packed(st, &format!("{prefix}.layers.3"), precision)?
    };

    Ok(CpuResidualUnit {
        alpha0,
        conv7,
        alpha1,
        conv1,
        dilation,
    })
}

fn decoder_weight_bytes(dec: &CpuDecoderWeights) -> usize {
    let mut bytes = dec.quant_out_proj.w.byte_size()
        + dec.quant_out_proj.bias.len() * 4
        + dec.dec_stem.w.byte_size()
        + dec.dec_stem.bias.len() * 4
        + dec.mono_alpha.len() * 4
        + dec.mono_w.len() * 4
        + 4;
    for st in &dec.dec_stages {
        bytes += st.alpha.len() * 4 + st.up_bias.len() * 4;
        for t in &st.up_taps {
            bytes += t.byte_size();
        }
        for r in &st.res {
            bytes += r.alpha0.len() * 4
                + r.alpha1.len() * 4
                + r.conv7.w.byte_size()
                + r.conv7.bias.len() * 4
                + r.conv1.w.byte_size()
                + r.conv1.bias.len() * 4;
        }
    }
    bytes
}

impl CpuDacvaeCodec {
    pub fn load(
        weights_pth: &Path,
        precision: CpuDacPrecision,
        fast_snake: bool,
    ) -> Result<Self> {
        Self::load_with_distilled(weights_pth, None, precision, fast_snake)
    }

    /// Open codec with lazy reference-WAV encoder only (0 bytes of 48 kHz decoder weights in RAM).
    pub fn load_encoder_only(weights_pth: &Path, fast_snake: bool) -> Result<Self> {
        ensure!(
            weights_pth.is_file(),
            "DACVAE weights file not found: {}",
            weights_pth.display()
        );
        Ok(Self {
            pt_path: weights_pth.to_path_buf(),
            precision: CpuDacPrecision::StrictFp32,
            fast_snake,
            weight_bytes: 0,
            dec: None,
            enc: RefCell::new(None),
            scratch: RefCell::new(DecoderScratch::default()),
        })
    }

    /// Load either the original 1536-ch 48 kHz DACVAE decoder or a DeNA distilled 48 kHz decoder
    /// (`w768-48k` / `w384-48k` from `model.safetensors` or its directory).
    pub fn load_with_distilled(
        weights_pth: &Path,
        distilled_path: Option<&Path>,
        precision: CpuDacPrecision,
        fast_snake: bool,
    ) -> Result<Self> {
        let eff_precision = if precision == CpuDacPrecision::StrictFp32 && dac_vnni_env_enabled() {
            CpuDacPrecision::HybridVnni
        } else {
            precision
        };
        let pack_pool = if eff_precision == CpuDacPrecision::HybridVnni {
            CpuPool::new(None).ok()
        } else {
            None
        };
        let dec = if let Some(dpath) = distilled_path {
            let st_path = if dpath.is_dir() {
                dpath.join("model.safetensors")
            } else {
                dpath.to_path_buf()
            };
            let raw = std::fs::read(&st_path)
                .with_context(|| format!("failed to read distilled decoder {}", st_path.display()))?;
            let st = SafeTensors::deserialize(&raw).map_err(|e| anyhow!("safetensors: {e}"))?;

            let quant_out_proj =
                load_st_conv1d_packed(&st, "projection", CpuDacPrecision::StrictFp32)?;
            let dec_stem = load_st_conv1d_packed(&st, "intro", eff_precision)?;
            let dec_width = dec_stem.out_ch;
            ensure!(
                dec_width % 16 == 0 && dec_width / 16 <= 96,
                "unsupported distilled decoder width {dec_width}"
            );

            let rates = [12usize, 10, 8, 2];
            let mut stages_vec = Vec::with_capacity(4);
            for (idx, &stride) in rates.iter().enumerate() {
                let sp = format!("blocks.{idx}");
                let (_, alpha) = read_st_f32(&st, &format!("{sp}.0.alpha"))?;
                let (up_taps, up_bias, in_ch, out_ch) =
                    load_st_conv_transpose_taps(&st, &format!("{sp}.1"), stride, eff_precision)?;
                let r0 = load_st_res_unit(&st, &format!("{sp}.2"), 1, eff_precision, idx, pack_pool.as_ref())?;
                let r1 = load_st_res_unit(&st, &format!("{sp}.3"), 3, eff_precision, idx, pack_pool.as_ref())?;
                let r2 = load_st_res_unit(&st, &format!("{sp}.4"), 9, eff_precision, idx, pack_pool.as_ref())?;
                stages_vec.push(CpuDecoderStage {
                    alpha,
                    up_taps,
                    up_bias,
                    in_ch,
                    out_ch,
                    stride,
                    res: [r0, r1, r2],
                });
            }

            let (_, mono_alpha) = read_st_f32(&st, "post.0.alpha")?;
            let (mono_w, mono_b_vec, mo, mi, mk) = load_st_conv1d_rm(&st, "post.1")?;
            let w4 = dec_width / 16;
            ensure!(
                mo == 1 && mi == w4 && mk == 7 && mono_alpha.len() == w4,
                "unexpected distilled mono conv shape {mo}x{mi}x{mk} (expected 1x{w4}x7)"
            );
            CpuDecoderWeights {
                dec_width,
                quant_out_proj,
                dec_stem,
                dec_stages: stages_vec.try_into().ok().unwrap(),
                mono_alpha,
                mono_w,
                mono_bias: mono_b_vec[0],
            }
        } else {
            let mut pt = PtArchiveReader::open(weights_pth)?;
            // quantizer.out_proj is always strict FP32
            let quant_out_proj =
                load_conv1d_packed(&mut pt, "quantizer.out_proj", CpuDacPrecision::StrictFp32)?;
            let dec_stem = load_conv1d_packed(&mut pt, "decoder.model.0", eff_precision)?;
            let dec_width = dec_stem.out_ch;

            let rates = [12usize, 10, 8, 2];
            let mut stages_vec = Vec::with_capacity(4);
            for (idx, &stride) in rates.iter().enumerate() {
                let sp = format!("decoder.model.{}", idx + 1);
                let (_, alpha) = pt.read_f32(&format!("{sp}.block.0.alpha"))?;
                let (up_taps, up_bias, in_ch, out_ch) =
                    load_conv_transpose_taps(&mut pt, &format!("{sp}.block.1"), stride, eff_precision)?;
                let r0 = load_res_unit(&mut pt, &format!("{sp}.block.4"), 1, eff_precision)?;
                let r1 = load_res_unit(&mut pt, &format!("{sp}.block.5"), 3, eff_precision)?;
                let r2 = load_res_unit(&mut pt, &format!("{sp}.block.8"), 9, eff_precision)?;
                stages_vec.push(CpuDecoderStage {
                    alpha,
                    up_taps,
                    up_bias,
                    in_ch,
                    out_ch,
                    stride,
                    res: [r0, r1, r2],
                });
            }

            let (_, mono_alpha) = pt.read_f32("decoder.wm_model.encoder_block.pre.0.alpha")?;
            let (mono_w, mono_b_vec, mo, mi, mk) =
                fold_conv1d_rm(&mut pt, "decoder.wm_model.encoder_block.pre.1")?;
            ensure!(
                mo == 1 && mi == dec_width / 16 && mk == 7,
                "unexpected mono conv shape {mo}x{mi}x{mk}"
            );
            CpuDecoderWeights {
                dec_width,
                quant_out_proj,
                dec_stem,
                dec_stages: stages_vec.try_into().ok().unwrap(),
                mono_alpha,
                mono_w,
                mono_bias: mono_b_vec[0],
            }
        };

        let weight_bytes = decoder_weight_bytes(&dec);
        Ok(Self {
            pt_path: weights_pth.to_path_buf(),
            precision: eff_precision,
            fast_snake,
            weight_bytes,
            dec: Some(dec),
            enc: RefCell::new(None),
            scratch: RefCell::new(DecoderScratch::default()),
        })
    }

    pub fn decoder_width(&self) -> Option<usize> {
        self.dec.as_ref().map(|d| d.dec_width)
    }

    pub fn unload_encoder(&self) {
        *self.enc.borrow_mut() = None;
    }

    fn ensure_encoder_loaded(&self) -> Result<()> {
        if self.enc.borrow().is_some() {
            return Ok(());
        }
        let mut pt = PtArchiveReader::open(&self.pt_path)?;
        let stem = load_conv1d_packed(&mut pt, "encoder.block.0", CpuDacPrecision::StrictFp32)?;
        let strides = [2usize, 8, 10, 12];
        let mut stages = Vec::with_capacity(4);
        for (i, &s) in strides.iter().enumerate() {
            let sp = format!("encoder.block.{}", i + 1);
            let r0 = load_res_unit(&mut pt, &format!("{sp}.block.0"), 1, CpuDacPrecision::StrictFp32)?;
            let r1 = load_res_unit(&mut pt, &format!("{sp}.block.1"), 3, CpuDacPrecision::StrictFp32)?;
            let r2 = load_res_unit(&mut pt, &format!("{sp}.block.2"), 9, CpuDacPrecision::StrictFp32)?;
            let (_, alpha) = pt.read_f32(&format!("{sp}.block.3.alpha"))?;
            let (down_rm, down_bias, out_ch, in_ch, k) =
                fold_conv1d_rm(&mut pt, &format!("{sp}.block.4"))?;
            let down_w = PackedMatrix::pack_f32(&down_rm, out_ch, k * in_ch);
            stages.push(CpuEncoderStage {
                res: [r0, r1, r2],
                alpha,
                down_w,
                down_bias,
                in_ch,
                out_ch,
                stride: s,
                k,
            });
        }
        let (_, tail_alpha) = pt.read_f32("encoder.block.5.alpha")?;
        let tail_conv = load_conv1d_packed(&mut pt, "encoder.block.6", CpuDacPrecision::StrictFp32)?;
        let quant_in_proj = load_conv1d_packed(&mut pt, "quantizer.in_proj", CpuDacPrecision::StrictFp32)?;

        *self.enc.borrow_mut() = Some(CpuEncoderWeights {
            stem,
            stages: stages.try_into().ok().unwrap(),
            tail_alpha,
            tail_conv,
            quant_in_proj,
        });
        Ok(())
    }

    /// Run one ResidualUnit: `out = x + conv1(Snake1(conv7(Snake0(x)) + b7)) + b1`.
    /// Uses `scratch_a` and `scratch_b` (each length `len * c`) without allocating.
    fn run_res_unit(
        &self,
        pool: &CpuPool,
        x: &[f32],
        out: &mut [f32],
        len: usize,
        ru: &CpuResidualUnit,
        scratch_a: &mut Vec<f32>,
        scratch_b: &mut Vec<f32>,
        vnni_act: &mut VnniActScratch,
        mut prof: Option<&mut CodecProfile>,
    ) {
        let c = ru.conv7.out_ch;
        let elems = len * c;
        let t_alloc = Instant::now();
        if let PackedMatrix::VnniConv7 { rot_len, g_len, .. } = ru.conv7.w {
            if scratch_b.len() < elems {
                scratch_b.resize(elems, 0.0);
            }
            if let Some(p) = prof.as_deref_mut() {
                p.sub_alloc_ms += t_alloc.elapsed().as_secs_f64() * 1000.0;
            }
            let t0 = Instant::now();
            snake1d_to_vnni_parallel(
                pool,
                x,
                &ru.alpha0,
                len,
                rot_len,
                g_len,
                self.fast_snake,
                vnni_act,
            );
            let t1 = Instant::now();
            conv1d_k7_vnni_prequant_parallel(
                pool,
                vnni_act,
                len,
                c,
                ru.dilation,
                &ru.conv7.w,
                &mut scratch_b[..elems],
                Epilogue::BiasSnake {
                    bias: &ru.conv7.bias,
                    alpha: &ru.alpha1,
                    fast_avx2: self.fast_snake,
                },
            );
            let t2 = Instant::now();
            gemm_packed_with_scratch_parallel(
                pool,
                &scratch_b[..elems],
                &ru.conv1.w,
                out,
                len,
                Epilogue::BiasResidual {
                    bias: &ru.conv1.bias,
                    residual: x,
                    res_stride: c,
                },
                vnni_act,
            );
            if let Some(p) = prof.as_deref_mut() {
                p.sub_snake0_ms += (t1 - t0).as_secs_f64() * 1000.0;
                p.sub_conv7_ms += (t2 - t1).as_secs_f64() * 1000.0;
                p.sub_conv1_ms += t2.elapsed().as_secs_f64() * 1000.0;
            }
            return;
        }
        if scratch_a.len() < elems {
            scratch_a.resize(elems, 0.0);
        }
        if c <= 64
            && matches!(
                (&ru.conv7.w, &ru.conv1.w),
                (PackedMatrix::F32 { .. }, PackedMatrix::F32 { .. })
            )
        {
            if let Some(p) = prof.as_deref_mut() {
                p.sub_alloc_ms += t_alloc.elapsed().as_secs_f64() * 1000.0;
            }
            let t0 = Instant::now();
            snake1d_parallel(pool, x, &ru.alpha0, &mut scratch_a[..elems], len, self.fast_snake);
            let t1 = Instant::now();
            conv7_snake_conv1_res_f32_parallel(
                pool,
                &scratch_a[..elems],
                x,
                len,
                c,
                ru.dilation,
                &ru.conv7.w,
                &ru.conv7.bias,
                &ru.alpha1,
                &ru.conv1.w,
                &ru.conv1.bias,
                out,
                self.fast_snake,
            );
            if let Some(p) = prof.as_deref_mut() {
                p.sub_snake0_ms += (t1 - t0).as_secs_f64() * 1000.0;
                p.sub_conv7_ms += t1.elapsed().as_secs_f64() * 1000.0;
            }
            return;
        }
        if scratch_b.len() < elems {
            scratch_b.resize(elems, 0.0);
        }
        if let Some(p) = prof.as_deref_mut() {
            p.sub_alloc_ms += t_alloc.elapsed().as_secs_f64() * 1000.0;
        }
        let t0 = Instant::now();
        snake1d_parallel(pool, x, &ru.alpha0, &mut scratch_a[..elems], len, self.fast_snake);
        let t1 = Instant::now();
        conv1d_k7_implicit_parallel(
            pool,
            &scratch_a[..elems],
            len,
            c,
            ru.dilation,
            &ru.conv7.w,
            &mut scratch_b[..elems],
            Epilogue::BiasSnake {
                bias: &ru.conv7.bias,
                alpha: &ru.alpha1,
                fast_avx2: self.fast_snake,
            },
        );
        let t2 = Instant::now();
        gemm_packed_parallel(
            pool,
            &scratch_b[..elems],
            &ru.conv1.w,
            out,
            len,
            Epilogue::BiasResidual {
                bias: &ru.conv1.bias,
                residual: x,
                res_stride: c,
            },
        );
        if let Some(p) = prof.as_deref_mut() {
            p.sub_snake0_ms += (t1 - t0).as_secs_f64() * 1000.0;
            p.sub_conv7_ms += (t2 - t1).as_secs_f64() * 1000.0;
            p.sub_conv1_ms += t2.elapsed().as_secs_f64() * 1000.0;
        }
    }

    /// Run a complete DecoderStage: `Snake(x)` -> `ConvTranspose1d` -> `3 × ResidualUnit`.
    #[allow(clippy::too_many_arguments)]
    fn run_decoder_stage(
        &self,
        pool: &CpuPool,
        x: &[f32],
        in_len: usize,
        st: &CpuDecoderStage,
        out_buf: &mut Vec<f32>,
        ping: &mut Vec<f32>,
        sa: &mut Vec<f32>,
        sb: &mut Vec<f32>,
        vnni_act: &mut VnniActScratch,
        mut prof: Option<&mut CodecProfile>,
    ) -> usize {
        let in_elems = in_len * st.in_ch;
        let out_len = in_len * st.stride;
        let out_elems = out_len * st.out_ch;

        let t_alloc = Instant::now();
        if sa.len() < in_elems {
            sa.resize(in_elems, 0.0);
        }
        if ping.len() < out_elems {
            ping.resize(out_elems, 0.0);
        }
        if out_buf.len() < out_elems {
            out_buf.resize(out_elems, 0.0);
        }
        if let Some(p) = prof.as_deref_mut() {
            p.sub_alloc_ms += t_alloc.elapsed().as_secs_f64() * 1000.0;
        }

        let t_up = Instant::now();
        snake1d_parallel(pool, &x[..in_elems], &st.alpha, &mut sa[..in_elems], in_len, self.fast_snake);
        conv_transpose_polyphase_parallel(
            pool,
            &sa[..in_elems],
            in_len,
            st.in_ch,
            st.stride,
            &st.up_taps,
            &st.up_bias,
            &mut ping[..out_elems],
        );
        if let Some(p) = prof.as_deref_mut() {
            p.sub_up_ms += t_up.elapsed().as_secs_f64() * 1000.0;
        }

        self.run_res_unit(pool, &ping[..out_elems], &mut out_buf[..out_elems], out_len, &st.res[0], sa, sb, vnni_act, prof.as_deref_mut());
        self.run_res_unit(pool, &out_buf[..out_elems], &mut ping[..out_elems], out_len, &st.res[1], sa, sb, vnni_act, prof.as_deref_mut());
        self.run_res_unit(pool, &ping[..out_elems], &mut out_buf[..out_elems], out_len, &st.res[2], sa, sb, vnni_act, prof);
        out_len
    }

    /// Run Stage 0..1 on an input latent slice `[in_frames, 32]` -> fills `sc.h2` (`[in_frames * 120, dec_width / 4]`).
    fn run_upstream_h0_to_h2(
        &self,
        dec: &CpuDecoderWeights,
        pool: &CpuPool,
        lat_slice: &[f32],
        in_frames: usize,
        sc: &mut DecoderScratch,
        prof: &mut CodecProfile,
    ) {
        let t0 = Instant::now();
        let emb_len = in_frames * 1024;
        if sc.emb.len() < emb_len {
            sc.emb.resize(emb_len, 0.0);
        }
        gemm_packed_parallel(
            pool,
            lat_slice,
            &dec.quant_out_proj.w,
            &mut sc.emb[..emb_len],
            in_frames,
            Epilogue::Bias(&dec.quant_out_proj.bias),
        );
        let h0_len = in_frames * dec.dec_width;
        if sc.h0.len() < h0_len {
            sc.h0.resize(h0_len, 0.0);
        }
        conv1d_k7_implicit_parallel(
            pool,
            &sc.emb[..emb_len],
            in_frames,
            1024,
            1,
            &dec.dec_stem.w,
            &mut sc.h0[..h0_len],
            Epilogue::Bias(&dec.dec_stem.bias),
        );
        prof.proj_stem_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let len1 = self.run_decoder_stage(
            pool,
            &sc.h0[..h0_len],
            in_frames,
            &dec.dec_stages[0],
            &mut sc.h1,
            &mut sc.ping,
            &mut sc.sa,
            &mut sc.sb,
            &mut sc.vnni_act,
            Some(prof),
        );
        prof.stage0_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let h1_elems = len1 * dec.dec_stages[0].out_ch;
        let _len2 = self.run_decoder_stage(
            pool,
            &sc.h1[..h1_elems],
            len1,
            &dec.dec_stages[1],
            &mut sc.h2,
            &mut sc.ping,
            &mut sc.sa,
            &mut sc.sb,
            &mut sc.vnni_act,
            Some(prof),
        );
        prof.stage1_ms += t2.elapsed().as_secs_f64() * 1000.0;
    }

    /// Run Stage 2 -> Stage 3 -> mono7+tanh on an H2 slab `[p0..p1)` with exact halo `h2_halo` (`9` or `16`).
    #[allow(clippy::too_many_arguments)]
    fn run_downstream_h2_slab(
        &self,
        dec: &CpuDecoderWeights,
        pool: &CpuPool,
        h2: &[f32],
        total_h2: usize,
        p0: usize,
        p1: usize,
        h2_halo: usize,
        out_pcm: &mut [f32],
        h3: &mut Vec<f32>,
        h4: &mut Vec<f32>,
        ping: &mut Vec<f32>,
        sa: &mut Vec<f32>,
        sb: &mut Vec<f32>,
        vnni_act: &mut VnniActScratch,
        prof: &mut CodecProfile,
    ) {
        let w2 = dec.dec_width / 4;
        let w3 = dec.dec_width / 8;
        let w4 = dec.dec_width / 16;

        let sub0 = p0.saturating_sub(h2_halo);
        let sub1 = (p1 + h2_halo).min(total_h2);
        let sub_len = sub1 - sub0;
        let sub_skip_samples = (p0 - sub0) * 16;
        let sub_keep_samples = (p1 - p0) * 16;

        let t_s2 = Instant::now();
        let len3 = self.run_decoder_stage(
            pool,
            &h2[sub0 * w2..sub1 * w2],
            sub_len,
            &dec.dec_stages[2],
            h3,
            ping,
            sa,
            sb,
            vnni_act,
            Some(prof),
        );
        prof.stage2_ms += t_s2.elapsed().as_secs_f64() * 1000.0;

        let t_s3 = Instant::now();
        let len4 = self.run_decoder_stage(
            pool,
            &h3[..len3 * w3],
            len3,
            &dec.dec_stages[3],
            h4,
            ping,
            sa,
            sb,
            vnni_act,
            Some(prof),
        );
        prof.stage3_ms += t_s3.elapsed().as_secs_f64() * 1000.0;

        let t_m = Instant::now();
        conv7_mono_tanh_parallel(
            pool,
            &h4[..len4 * w4],
            len4,
            &dec.mono_alpha,
            &dec.mono_w,
            dec.mono_bias,
            sub_skip_samples,
            sub_keep_samples,
            out_pcm,
            self.fast_snake,
        );
        prof.mono_ms += t_m.elapsed().as_secs_f64() * 1000.0;
    }

    /// Decode `[total_frames, 32]` FP32 latent into 48 kHz mono FP32 PCM with exact overlap-save tiling
    /// and optional dependency-frontier streaming (`first_chunk_frames` e.g. `Some(25)`).
    ///
    /// - `outer_tile`: latent frames per outer window (default `125` or `100`, `0` = full).
    /// - `inner_slab_h2`: H2 rows per downstream S2->S3->mono slab (default `3000` = 25 frames = 1.0 s).
    /// - `h2_halo`: exact H2 inner halo (`9` exact tight bound per §4.2, or `16` legacy CUDA margin).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_latent(
        &self,
        pool: &CpuPool,
        latent_f32: &[f32],
        total_frames: usize,
        outer_tile: usize,
        inner_slab_h2: usize,
        h2_halo: usize,
        first_chunk_frames: Option<usize>,
        mut on_chunk: Option<&mut dyn FnMut(&[f32])>,
    ) -> Result<(Vec<f32>, CodecProfile)> {
        ensure!(total_frames > 0 && latent_f32.len() == total_frames * 32, "latent shape mismatch");
        let dec = self
            .dec
            .as_ref()
            .context("CPU DACVAE decoder not loaded (encoder-only mode)")?;
        let t_all = Instant::now();
        let mut prof = CodecProfile::default();
        let mut pcm = Vec::with_capacity(total_frames * HOP_LENGTH);

        // Reusable scratch buffers (eliminates ~23 ms/call Windows VirtualAlloc + demand-zero page faults!).
        let reuse_scratch = dac_scratch_reuse_enabled();
        let mut scratch_guard = self.scratch.borrow_mut();
        if !reuse_scratch {
            *scratch_guard = DecoderScratch::default();
        }
        let sc: &mut DecoderScratch = &mut *scratch_guard;

        // Streaming-frontier fast path when `first_chunk_frames` is active and smaller than total_frames:
        // Step 1: Decode exact minimal upstream window `[0 .. min(fc + 8, total_frames))` for chunk 0 and emit immediately!
        // Step 2: Process remaining frames `[fc .. total_frames)` in clean `outer_tile` windows with exact `±8` halo.
        // Note: For <= 150 frames (6 s) when streaming 25f first chunk, exact frontier avoids computing
        // frames 33..125 of S0/S1 before emitting chunk 0 (~195 ms TTFA!).
        let effective_outer = if outer_tile == 0 {
            total_frames
        } else {
            outer_tile.max(1)
        };
        let slab_req = dac_slab_override().unwrap_or(inner_slab_h2);
        let eff_slab = if slab_req == 0 {
            usize::MAX / 2
        } else {
            slab_req.max(120)
        };

        let mut f0 = 0usize;
        let mut chunk_idx = 0usize;
        while f0 < total_frames {
            let chunk_frames = if chunk_idx == 0 {
                first_chunk_frames
                    .map(|c| c.max(1).min(total_frames))
                    .unwrap_or(effective_outer)
            } else if total_frames - f0 <= effective_outer + 16 {
                // Absorb short remainder (e.g., 125 - 13 = 112 when outer=100) in one window
                // instead of spawning a tiny 3rd window with extra ±8 halo compute.
                total_frames - f0
            } else {
                effective_outer
            };
            let f1 = (f0 + chunk_frames).min(total_frames);
            let in0 = f0.saturating_sub(8);
            let in1 = (f1 + 8).min(total_frames);
            let in_frames = in1 - in0;
            let skip_frames = f0 - in0;
            let keep_frames = f1 - f0;

            self.run_upstream_h0_to_h2(
                dec,
                pool,
                &latent_f32[in0 * 32..in1 * 32],
                in_frames,
                sc,
                &mut prof,
            );
            let total_h2 = in_frames * 120;
            let valid_start = skip_frames * 120;
            let valid_end = (skip_frames + keep_frames) * 120;

            let mut p0 = valid_start;
            while p0 < valid_end {
                let p1 = (p0 + eff_slab).min(valid_end);
                let slab_samples = (p1 - p0) * 16;
                let base_len = pcm.len();
                pcm.resize(base_len + slab_samples, 0.0);
                let DecoderScratch {
                    h2,
                    h3,
                    h4,
                    ping,
                    sa,
                    sb,
                    vnni_act,
                    ..
                } = sc;
                self.run_downstream_h2_slab(
                    dec,
                    pool,
                    h2,
                    total_h2,
                    p0,
                    p1,
                    h2_halo,
                    &mut pcm[base_len..base_len + slab_samples],
                    h3,
                    h4,
                    ping,
                    sa,
                    sb,
                    vnni_act,
                    &mut prof,
                );
                if chunk_idx == 0 && p0 == valid_start {
                    prof.first_chunk_ms = t_all.elapsed().as_secs_f64() * 1000.0;
                }
                if let Some(cb) = on_chunk.as_deref_mut() {
                    cb(&pcm[base_len..base_len + slab_samples]);
                }
                p0 = p1;
            }
            f0 = f1;
            chunk_idx += 1;
        }
        if !reuse_scratch {
            *sc = DecoderScratch::default();
        }

        prof.total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        if prof.first_chunk_ms == 0.0 {
            prof.first_chunk_ms = prof.total_ms;
        }
        if std::env::var("IRO_CPU_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty()) {
            eprintln!(
                "[IRO_CPU_PROFILE Codec(w={})] frames={} total={:.2} ms | proj_stem={:.1} s0={:.1}({:.0}%) s1={:.1}({:.0}%) s2={:.1}({:.0}%) s3={:.1}({:.0}%) mono={:.1}({:.0}%) || sub: up={:.1} snake0={:.1} conv7+sn1={:.1} conv1+res={:.1} alloc={:.1}",
                dec.dec_width,
                total_frames,
                prof.total_ms,
                prof.proj_stem_ms,
                prof.stage0_ms, 100.0 * prof.stage0_ms / prof.total_ms.max(1e-6),
                prof.stage1_ms, 100.0 * prof.stage1_ms / prof.total_ms.max(1e-6),
                prof.stage2_ms, 100.0 * prof.stage2_ms / prof.total_ms.max(1e-6),
                prof.stage3_ms, 100.0 * prof.stage3_ms / prof.total_ms.max(1e-6),
                prof.mono_ms, 100.0 * prof.mono_ms / prof.total_ms.max(1e-6),
                prof.sub_up_ms,
                prof.sub_snake0_ms,
                prof.sub_conv7_ms,
                prof.sub_conv1_ms,
                prof.sub_alloc_ms,
            );
        }
        Ok((pcm, prof))
    }

    /// Encode 48 kHz mono FP32 waveform into deterministic DACVAE latents `[frames, 32]` FP32.
    /// Matches `crates/iro-engine/src/codec.rs:988-1077` verbatim (right-only reflect pad, 64f + ±16 halo).
    pub fn encode_wav_48k(&self, pool: &CpuPool, wav_48k: &[f32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!wav_48k.is_empty(), "empty reference waveform");
        self.ensure_encoder_loaded()?;
        let enc_guard = self.enc.borrow();
        let enc = enc_guard.as_ref().unwrap();

        let in_len = wav_48k.len();
        let padded_samples = in_len.div_ceil(HOP_LENGTH) * HOP_LENGTH;
        let total_frames = padded_samples / HOP_LENGTH;

        let mut padded = Vec::with_capacity(padded_samples);
        padded.extend_from_slice(wav_48k);
        for i in in_len..padded_samples {
            let excess = (i - in_len + 1) as isize;
            let mut idx = (in_len as isize - 1) - excess;
            if idx < 0 {
                idx = -idx;
            }
            if idx >= in_len as isize {
                idx = in_len as isize - 1;
            }
            padded.push(wav_48k[idx as usize]);
        }

        let mut out_lat = vec![0.0f32; total_frames * 32];
        let tile_frames = 64usize;
        let halo_frames = 16usize;
        let mut sa = Vec::new();
        let mut sb = Vec::new();
        let mut vnni_act = VnniActScratch::default();
        let mut h = Vec::new();
        let mut tmp = Vec::new();
        let mut act = Vec::new();
        let mut col = Vec::new();
        let mut next_h = Vec::new();

        let mut f0 = 0usize;
        while f0 < total_frames {
            let f1 = (f0 + tile_frames).min(total_frames);
            let in0 = f0.saturating_sub(halo_frames);
            let in1 = (f1 + halo_frames).min(total_frames);
            let s0 = in0 * HOP_LENGTH;
            let s_len = (in1 - in0) * HOP_LENGTH;

            // Stem: 1 -> 64, k=7, pad=3
            let stem_elems = s_len * 64;
            if h.len() < stem_elems {
                h.resize(stem_elems, 0.0);
            }
            conv1d_k7_implicit_parallel(
                pool,
                &padded[s0..s0 + s_len],
                s_len,
                1,
                1,
                &enc.stem.w,
                &mut h[..stem_elems],
                Epilogue::Bias(&enc.stem.bias),
            );
            let mut cur_len = s_len;

            for st in &enc.stages {
                let cur_elems = cur_len * st.in_ch;
                if tmp.len() < cur_elems {
                    tmp.resize(cur_elems, 0.0);
                }
                for ru in &st.res {
                    self.run_res_unit(
                        pool,
                        &h[..cur_elems],
                        &mut tmp[..cur_elems],
                        cur_len,
                        ru,
                        &mut sa,
                        &mut sb,
                        &mut vnni_act,
                        None,
                    );
                    std::mem::swap(&mut h, &mut tmp);
                }

                if act.len() < cur_elems {
                    act.resize(cur_elems, 0.0);
                }
                snake1d_parallel(pool, &h[..cur_elems], &st.alpha, &mut act[..cur_elems], cur_len, self.fast_snake);

                // Downsample Conv1d: k = 2*stride, stride = s, pad = s/2 (parallel im2col + reused buf!)
                let next_len = (cur_len + 2 * (st.stride / 2) - st.k) / st.stride + 1;
                let col_elems = next_len * st.k * st.in_ch;
                if col.len() < col_elems {
                    col.resize(col_elems, 0.0);
                }
                let pad = st.stride / 2;
                let act_ptr = act.as_ptr() as usize;
                let col_ptr = col.as_mut_ptr() as usize;
                let (stride, k_len, in_ch) = (st.stride, st.k, st.in_ch);
                let chunk_t = (next_len / (pool.num_threads * 2)).clamp(16, 256);
                let tasks = next_len.div_ceil(chunk_t);
                pool.parallel_tasks(tasks, |_wid, ti| {
                    let t0 = ti * chunk_t;
                    let t1 = (t0 + chunk_t).min(next_len);
                    for t in t0..t1 {
                        for tap in 0..k_len {
                            let src_t = (t * stride + tap) as isize - pad as isize;
                            let d_off = (t * k_len + tap) * in_ch;
                            unsafe {
                                let dst = (col_ptr as *mut f32).add(d_off);
                                if src_t >= 0 && (src_t as usize) < cur_len {
                                    let s_off = src_t as usize * in_ch;
                                    std::ptr::copy_nonoverlapping(
                                        (act_ptr as *const f32).add(s_off),
                                        dst,
                                        in_ch,
                                    );
                                } else {
                                    std::ptr::write_bytes(dst, 0, in_ch);
                                }
                            }
                        }
                    }
                });

                let next_elems = next_len * st.out_ch;
                if next_h.len() < next_elems {
                    next_h.resize(next_elems, 0.0);
                }
                gemm_packed_parallel(
                    pool,
                    &col[..col_elems],
                    &st.down_w,
                    &mut next_h[..next_elems],
                    next_len,
                    Epilogue::Bias(&st.down_bias),
                );
                std::mem::swap(&mut h, &mut next_h);
                cur_len = next_len;
            }

            // Tail Snake + Conv1d(1024->1024, k=3, pad=1) + quant_in_proj(1024->64, k=1)
            let tail_elems = cur_len * 1024;
            if act.len() < tail_elems {
                act.resize(tail_elems, 0.0);
            }
            snake1d_parallel(pool, &h[..tail_elems], &enc.tail_alpha, &mut act[..tail_elems], cur_len, self.fast_snake);
            let col_elems = cur_len * 3 * 1024;
            if col.len() < col_elems {
                col.resize(col_elems, 0.0);
            }
            col[..col_elems].fill(0.0);
            for t in 0..cur_len {
                for tap in 0..3usize {
                    let src_t = t as isize + tap as isize - 1;
                    if src_t >= 0 && (src_t as usize) < cur_len {
                        let s_off = src_t as usize * 1024;
                        let d_off = (t * 3 + tap) * 1024;
                        col[d_off..d_off + 1024].copy_from_slice(&act[s_off..s_off + 1024]);
                    }
                }
            }
            if next_h.len() < tail_elems {
                next_h.resize(tail_elems, 0.0);
            }
            gemm_packed_parallel(
                pool,
                &col[..col_elems],
                &enc.tail_conv.w,
                &mut next_h[..tail_elems],
                cur_len,
                Epilogue::Bias(&enc.tail_conv.bias),
            );
            let mut proj = vec![0.0f32; cur_len * 64];
            gemm_packed_parallel(
                pool,
                &next_h[..tail_elems],
                &enc.quant_in_proj.w,
                &mut proj,
                cur_len,
                Epilogue::Bias(&enc.quant_in_proj.bias),
            );

            let skip = f0 - in0;
            let keep = f1 - f0;
            for t in 0..keep {
                let src = (skip + t) * 64;
                let dst = (f0 + t) * 32;
                out_lat[dst..dst + 32].copy_from_slice(&proj[src..src + 32]);
            }
            f0 = f1;
        }
        Ok((out_lat, total_frames))
    }
}
