//! High-level Pure-Rust `CpuIrodoriEngine` orchestration (Zero CUDA, Zero Python).
//!
//! Mirrors `iro-engine`'s `IrodoriEngine` semantics on pure zero-CUDA CPU:
//! - Resident memory strictly bounded (~1.63 GiB BF16 / ~1.12 GiB native INT8-WO + strict FP32 DACVAE)
//! - Cold modules (`speaker_encoder`, `DACVAE encoder`, `caption_backbone`, `DurationPredictor`)
//!   loaded on demand and unloaded immediately after producing compact KV / state.
//! - Real-time streaming via `first_chunk_frames` (e.g. 25f = 1.0s audio pushed in ~120 ms after DiT!).

use crate::codec::{CpuDacPrecision, CpuDacvaeCodec};
use crate::dit::{
    project_condition_kv_cpu, sample_meanflow_cpu, sample_pdd4_cpu, sample_rf_cpu,
    CpuCachedSpeaker, CpuEncodedContextKv, CpuModTableCache, CpuRfOptions, CpuSpeakerLruCache,
    CpuSourceKv,
};
use crate::encoders::{
    encode_latent_sequence_cpu, encode_latent_sequence_streaming_cpu, encode_modernbert_cpu,
    encode_modernbert_streaming_cpu, predict_duration_frames_cpu,
};
use crate::fast_decoder::LfmFastDecoder;
use crate::math::philox_normal_f32;
use crate::pool::{sample_host_mem, CpuPool};
use crate::weights::CpuModelWeights;
use anyhow::{ensure, Context, Result};
use half::bf16;
use iro_model::{
    find_flattening_point, load_precomputed_latent, load_reference_wav_48k, normalize_text,
    prepare_transcript_text, tag_dropout_text, FlowMode, IrodoriTokenizer, SafeTensorsCheckpoint,
    SamplingRequest, FRAMES_PER_SECOND,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CpuEngineOptions {
    /// Number of worker threads (`None` = auto physical cores, e.g. 16 on 8P+8E i7-13700KF).
    pub threads: Option<usize>,
    pub dac_precision: CpuDacPrecision,
    pub fast_snake: bool,
    /// Enable AVX-VNNI (`vpdpbusd`) per-group dynamic W8A8 DiT linear projections (opt-in).
    pub use_vnni: bool,
    /// Low-RAM streaming mode: keep ModernBERT 25L out of resident RAM (`-225 MiB` -> Sub-500 MiB init!)
    /// and stream layer-by-layer in strict BF16 on `text_cache` miss.
    pub low_ram: bool,
    pub speaker_cache_mib: usize,
    pub mod_cache_mib: usize,
    pub outer_tile: usize,
    pub inner_slab_h2: usize,
    pub h2_halo: usize,
    pub first_chunk_frames: Option<usize>,
    /// Optional DeNA distilled 48 kHz DACVAE decoder (`w768-48k` or `w384-48k` dir / `model.safetensors`).
    pub distilled_decoder: Option<PathBuf>,
    /// Optional Aratako Fast-Decoder (9.2M LFM iSTFT, 24 kHz) directory containing `fast_decoder.safetensors` & `fast_decoder_config.json`.
    pub fast_decoder: Option<PathBuf>,
    /// Use F16 weights in `LfmFastDecoder` (`true` = 2× faster, >60 dB SNR; `false` = strict FP32, >110 dB SNR).
    pub fast_decoder_f16: bool,
}

impl Default for CpuEngineOptions {
    fn default() -> Self {
        Self {
            threads: None,
            dac_precision: CpuDacPrecision::StrictFp32,
            fast_snake: true,
            use_vnni: false,
            low_ram: false,
            speaker_cache_mib: 48,
            mod_cache_mib: 12,
            outer_tile: 125,
            inner_slab_h2: 1500,
            h2_halo: 9,
            first_chunk_frames: None,
            distilled_decoder: None,
            fast_decoder: None,
            fast_decoder_f16: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CpuSynthTimings {
    pub speaker_ms: f64,
    pub speaker_cache_hit: bool,
    pub prepare_ms: f64,
    pub duration_ms: f64,
    pub dit_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub ttfa_ms: f64,
    pub frames: usize,
    pub trimmed_frames: usize,
    pub audio_samples: usize,
    pub sample_rate: u32,
    pub rtf: f64,
    pub host_ram_ws_mib: f64,
    pub host_ram_private_mib: f64,
}

pub struct CpuSynthCandidate {
    pub audio: Vec<f32>,
    pub latent: Vec<f32>,
    pub frames: usize,
    pub trimmed_frames: usize,
    pub seed: u64,
}

pub struct CpuSynthOutput {
    pub candidates: Vec<CpuSynthCandidate>,
    pub timings: CpuSynthTimings,
    pub predicted_frames: Option<f64>,
}

/// Intermediate tensors captured during `check` verification against `golden/`.
#[derive(Default)]
pub struct CpuCheckTrace {
    pub text_state: Vec<f32>,
    pub speaker_state: Vec<f32>,
    pub l0_k_spk: Vec<f32>,
    pub l0_v_spk: Vec<f32>,
    pub v0: Vec<f32>,
}

/// Byte-budgeted LRU cache for ModernBERT text encodings + 12-layer text KV (default 8 MiB).
#[derive(Clone)]
struct CachedTextEntry {
    state: Arc<Vec<f32>>,
    kv: CpuSourceKv,
}

impl CachedTextEntry {
    fn byte_size(&self) -> usize {
        self.state.len() * 4 + self.kv.byte_size()
    }
}

pub struct CpuTextLruCache {
    max_bytes: usize,
    cur_bytes: usize,
    order: std::collections::VecDeque<Vec<u32>>,
    entries: std::collections::HashMap<Vec<u32>, CachedTextEntry>,
}

impl CpuTextLruCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cur_bytes: 0,
            order: std::collections::VecDeque::new(),
            entries: std::collections::HashMap::new(),
        }
    }

    fn get(&mut self, key: &[u32]) -> Option<CachedTextEntry> {
        if let Some(val) = self.entries.get(key).cloned() {
            if let Some(pos) = self.order.iter().position(|k| k.as_slice() == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key.to_vec());
            Some(val)
        } else {
            None
        }
    }

    fn insert(&mut self, key: Vec<u32>, val: CachedTextEntry) {
        let bytes = val.byte_size();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_size());
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        }
        while self.cur_bytes + bytes > self.max_bytes && !self.order.is_empty() {
            if let Some(ev) = self.order.pop_front() {
                if let Some(old) = self.entries.remove(&ev) {
                    self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_size());
                }
            }
        }
        self.cur_bytes += bytes;
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.cur_bytes = 0;
    }
}

pub struct CpuIrodoriEngine {
    pub pool: CpuPool,
    pub weights: CpuModelWeights,
    pub codec: CpuDacvaeCodec,
    pub fast_decoder: Option<LfmFastDecoder>,
    pub tokenizer: IrodoriTokenizer,
    pub speaker_cache: CpuSpeakerLruCache,
    pub text_cache: CpuTextLruCache,
    pub mod_cache: CpuModTableCache,
    pub opts: CpuEngineOptions,
}

impl CpuIrodoriEngine {
    pub fn open(
        checkpoint: &Path,
        codec_pth: &Path,
        tokenizer_dir: &Path,
        opts: CpuEngineOptions,
    ) -> Result<(Self, f64)> {
        ensure!(
            !(opts.fast_decoder.is_some() && opts.distilled_decoder.is_some()),
            "--fast-decoder and --distilled-decoder are mutually exclusive"
        );
        let t0 = Instant::now();
        let pool = CpuPool::new(opts.threads)?;
        // Load decoder first (drops PtArchiveReader immediately) to keep open peak RAM low!
        let (codec, fast_decoder) = if let Some(ref fd_dir) = opts.fast_decoder {
            let fd = LfmFastDecoder::load(fd_dir, opts.fast_decoder_f16)
                .with_context(|| format!("failed to open Fast-Decoder {}", fd_dir.display()))?;
            let codec = CpuDacvaeCodec::load_encoder_only(codec_pth, opts.fast_snake)
                .with_context(|| format!("failed to open DACVAE encoder path {}", codec_pth.display()))?;
            (codec, Some(fd))
        } else {
            let codec = CpuDacvaeCodec::load_with_distilled(
                codec_pth,
                opts.distilled_decoder.as_deref(),
                opts.dac_precision,
                opts.fast_snake,
            )
            .with_context(|| format!("failed to open DACVAE codec {}", codec_pth.display()))?;
            (codec, None)
        };
        let ckpt = SafeTensorsCheckpoint::open_header_only(checkpoint)
            .with_context(|| format!("failed to open checkpoint {}", checkpoint.display()))?;
        let tokenizer = IrodoriTokenizer::from_dir(tokenizer_dir, ckpt.model_config.text_add_bos)
            .with_context(|| format!("failed to open tokenizer {}", tokenizer_dir.display()))?;
        let weights = CpuModelWeights::load_with_opts(&pool, ckpt, opts.use_vnni, opts.low_ram)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let speaker_cache = CpuSpeakerLruCache::new(opts.speaker_cache_mib * 1024 * 1024);
        let text_cache = CpuTextLruCache::new(8 * 1024 * 1024);
        let mod_cache = CpuModTableCache::new(opts.mod_cache_mib * 1024 * 1024);

        Ok((
            Self {
                pool,
                weights,
                codec,
                fast_decoder,
                tokenizer,
                speaker_cache,
                text_cache,
                mod_cache,
                opts,
            },
            load_ms,
        ))
    }

    pub fn flow_mode(&self) -> FlowMode {
        self.weights.flow_mode
    }

    pub fn sample_rate(&self) -> u32 {
        self.fast_decoder
            .as_ref()
            .map_or(48_000, |fd| fd.cfg.sample_rate)
    }

    pub fn decoder_label(&self) -> &'static str {
        if self.fast_decoder.is_some() {
            "Fast-Decoder 24kHz (LFM)"
        } else {
            match self.codec.decoder_width() {
                Some(768) => "DeNA Distilled w768-48k",
                Some(384) => "DeNA Distilled w384-48k",
                _ => "DACVAE 48kHz (Original)",
            }
        }
    }

    pub fn resident_weight_bytes(&self) -> usize {
        self.weights.resident_weight_bytes + self.codec.weight_bytes
    }

    fn speaker_cache_key(
        ref_wavs: &[PathBuf],
        ref_latents: &[PathBuf],
        normalize_db: Option<f32>,
        ensure_max: bool,
        max_frames: usize,
    ) -> String {
        let mut parts = Vec::new();
        for p in ref_latents {
            let meta = std::fs::metadata(p).ok();
            let sz = meta.as_ref().map_or(0, |m| m.len());
            let mt = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            parts.push(format!("lat:{}:{sz}:{mt}", p.display()));
        }
        for p in ref_wavs {
            let meta = std::fs::metadata(p).ok();
            let sz = meta.as_ref().map_or(0, |m| m.len());
            let mt = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            parts.push(format!("wav:{}:{sz}:{mt}", p.display()));
        }
        format!(
            "{}|db={:?}|emax={ensure_max}|maxf={max_frames}",
            parts.join(";"),
            normalize_db
        )
    }

    fn resolve_speaker(
        &mut self,
        req: &SamplingRequest,
    ) -> Result<(Option<CpuCachedSpeaker>, bool, f64)> {
        if req.ref_wavs.is_empty() && req.ref_latents.is_empty() {
            return Ok((None, false, 0.0));
        }
        let max_frames =
            ((req.max_ref_seconds * FRAMES_PER_SECOND as f64).round() as usize).max(1);
        let key = Self::speaker_cache_key(
            &req.ref_wavs,
            &req.ref_latents,
            req.ref_normalize_db,
            req.ref_ensure_max,
            max_frames,
        );
        if let Some(hit) = self.speaker_cache.get(&key) {
            return Ok((Some(hit), true, 0.0));
        }

        let t0 = Instant::now();
        let mut concat_lat: Vec<f32> = Vec::new();
        let mut total_frames = 0usize;

        for lp in &req.ref_latents {
            let (f, lat) = load_precomputed_latent(lp, self.weights.cfg.latent_dim)?;
            let take = f.min(max_frames.saturating_sub(total_frames));
            if take == 0 {
                break;
            }
            concat_lat.extend_from_slice(&lat[..take * 32]);
            total_frames += take;
        }

        let single_wav_cap = (req.ref_wavs.len() == 1 && req.max_ref_seconds > 0.0)
            .then_some(req.max_ref_seconds);
        let mut used_wav_enc = false;
        for wp in &req.ref_wavs {
            if total_frames >= max_frames {
                break;
            }
            let wav = load_reference_wav_48k(
                wp,
                req.ref_normalize_db,
                req.ref_ensure_max,
                single_wav_cap,
            )?;
            let (lat, f) = self.codec.encode_wav_48k(&self.pool, &wav)?;
            used_wav_enc = true;
            let take = f.min(max_frames.saturating_sub(total_frames));
            concat_lat.extend_from_slice(&lat[..take * 32]);
            total_frames += take;
        }
        if used_wav_enc {
            // Immediately free 109 MiB DACVAE WAV encoder before loading speaker encoder!
            self.codec.unload_encoder();
        }
        ensure!(total_frames > 0, "reference speaker produced 0 latent frames");

        let t_wav_done = Instant::now();
        // Zero-pack streaming speaker_encoder on short/medium refs (<=256 frames / ~10s):
        // eliminates 121 MiB weight allocation AND single-threaded packing!
        // On long 10-120s refs (>256 frames), load packed encoder once for higher GEMM throughput.
        let (state_f32, num_tokens) = if total_frames <= 256 {
            encode_latent_sequence_streaming_cpu(
                &self.pool,
                &self.weights,
                "speaker_encoder",
                "speaker_norm",
                self.weights.cfg.speaker_layers,
                &concat_lat,
                total_frames,
                self.weights.cfg.speaker_patch_size,
                self.weights.cfg.norm_eps,
                true,
            )?
        } else {
            let spk_enc = self.weights.load_speaker_encoder_transient()?;
            encode_latent_sequence_cpu(
                &self.pool,
                &spk_enc,
                &concat_lat,
                total_frames,
                self.weights.cfg.speaker_patch_size,
                self.weights.cfg.norm_eps,
                true,
            )?
        };
        let t_enc_done = Instant::now();

        let kv = project_condition_kv_cpu(
            &self.pool,
            &self.weights,
            &state_f32,
            num_tokens,
            "speaker",
        )?;
        let t_kv_done = Instant::now();
        if std::env::var("IRO_CPU_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty()) {
            eprintln!(
                "[IRO_CPU_PROFILE Speaker] frames={total_frames} tokens={num_tokens} total={:.1} ms | wav_enc={:.1} spk_enc={:.1} kv_proj={:.1}",
                t0.elapsed().as_secs_f64() * 1000.0,
                (t_wav_done - t0).as_secs_f64() * 1000.0,
                (t_enc_done - t_wav_done).as_secs_f64() * 1000.0,
                (t_kv_done - t_enc_done).as_secs_f64() * 1000.0,
            );
        }
        let state_bf16: Vec<u16> = state_f32
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        let cached = CpuCachedSpeaker {
            state_bf16: Arc::new(state_bf16),
            num_tokens,
            kv,
        };
        self.speaker_cache.insert(key, cached.clone());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((Some(cached), false, ms))
    }

    pub fn encode_reference_wav_to_latent(
        &self,
        wav_path: &Path,
        normalize_db: Option<f32>,
        ensure_max: bool,
        max_seconds: Option<f64>,
    ) -> Result<(Vec<f32>, usize)> {
        let wav = load_reference_wav_48k(wav_path, normalize_db, ensure_max, max_seconds)?;
        let out = self.codec.encode_wav_48k(&self.pool, &wav)?;
        self.codec.unload_encoder();
        Ok(out)
    }

    pub fn decode_raw_latent(
        &self,
        latent_f32: &[f32],
        frames: usize,
        outer_tile: usize,
        inner_slab_h2: usize,
    ) -> Result<Vec<f32>> {
        if let Some(ref fd) = self.fast_decoder {
            ensure!(latent_f32.len() == frames * 32, "latent length mismatch");
            return Ok(fd.decode(&self.pool, latent_f32, frames));
        }
        let (pcm, _) = self.codec.decode_latent(
            &self.pool,
            latent_f32,
            frames,
            outer_tile,
            inner_slab_h2,
            self.opts.h2_halo,
            None,
            None,
        )?;
        Ok(pcm)
    }

    fn encode_captions(
        &self,
        req: &SamplingRequest,
    ) -> Result<(Option<(Vec<f32>, usize)>, Option<(Vec<f32>, usize)>)> {
        let has_v = req
            .voice_caption
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let has_s = req
            .style_caption
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        if !has_v && !has_s {
            return Ok((None, None));
        }
        // Stream caption backbone 1 tensor at a time (0 MiB resident, <10 MiB transient vs 225 MiB spike!)
        let (vp, sp) = self.weights.load_caption_projectors_transient()?;
        let cap_prefix = "pretrained_caption_backbone.backbone";
        let emb_key = "pretrained_caption_backbone.backbone.embeddings.tok_embeddings.weight";
        let voice = if let Some(vt) = req
            .voice_caption
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let ids = self.tokenizer.encode_caption("Voice", vt, 320)?;
            let st = encode_modernbert_streaming_cpu(
                &self.pool,
                &self.weights,
                cap_prefix,
                &vp,
                emb_key,
                &ids,
                &self.weights.text_cfg,
            )?;
            Some((st, ids.len()))
        } else {
            None
        };
        let style = if let Some(st_txt) = req
            .style_caption
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let ids = self.tokenizer.encode_caption("Style", st_txt, 320)?;
            let st = encode_modernbert_streaming_cpu(
                &self.pool,
                &self.weights,
                cap_prefix,
                &sp,
                emb_key,
                &ids,
                &self.weights.text_cfg,
            )?;
            Some((st, ids.len()))
        } else {
            None
        };
        drop((vp, sp));
        Ok((voice, style))
    }

    fn encode_text_ids(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let emb_key = "pretrained_text_backbone.backbone.embeddings.tok_embeddings.weight";
        if let Some(ref bb) = self.weights.text_backbone {
            encode_modernbert_cpu(
                &self.pool,
                &self.weights,
                bb,
                &self.weights.text_proj,
                emb_key,
                ids,
                &self.weights.text_cfg,
            )
        } else {
            encode_modernbert_streaming_cpu(
                &self.pool,
                &self.weights,
                "pretrained_text_backbone.backbone",
                &self.weights.text_proj,
                emb_key,
                ids,
                &self.weights.text_cfg,
            )
        }
    }

    pub fn predict_duration(&mut self, req: &SamplingRequest) -> Result<f64> {
        let (spk, _, _) = self.resolve_speaker(req)?;
        let (_, text_ids) = self.tokenizer.encode_transcript(&req.text, 320)?;
        let text_state = self.encode_text_ids(&text_ids)?;
        let (voice_state, style_state) = self.encode_captions(req)?;
        let spk_f32 = spk.as_ref().map(|s| s.state_f32());
        predict_duration_frames_cpu(
            &self.pool,
            &self.weights,
            &text_state,
            &text_ids,
            spk_f32.as_deref(),
            voice_state.as_ref().map(|(v, l)| (v.as_slice(), *l)),
            style_state.as_ref().map(|(v, l)| (v.as_slice(), *l)),
        )
    }

    pub fn synthesize(
        &mut self,
        req: &SamplingRequest,
        external_noise: Option<&[f32]>,
        on_chunk: Option<&mut dyn FnMut(&[f32])>,
    ) -> Result<CpuSynthOutput> {
        self.synthesize_with_trace(req, external_noise, on_chunk, None)
    }

    pub fn synthesize_with_trace(
        &mut self,
        req: &SamplingRequest,
        external_noise: Option<&[f32]>,
        mut on_chunk: Option<&mut dyn FnMut(&[f32])>,
        mut trace: Option<&mut CpuCheckTrace>,
    ) -> Result<CpuSynthOutput> {
        let wall_start = Instant::now();

        // 1. Speaker condition (LRU cache hit = 0.00 ms)
        let (cached_speaker, speaker_cache_hit, speaker_ms) = self.resolve_speaker(req)?;

        // 2. Text / continuation / caption encoding + context KV projection
        let t_prep = Instant::now();
        let prepared_text = prepare_transcript_text(&req.text, req.text_lang);
        let new_text = normalize_text(&prepared_text, true);
        let mut full_text = new_text.clone();
        let mut prefix_kv: Option<CpuSourceKv> = None;
        let mut target_start = 0usize;

        if req.continuation_wav.is_some() || req.continuation_latent.is_some() {
            if let Some(orig) = &req.original_text {
                let prepared_orig = prepare_transcript_text(orig, req.text_lang);
                let norm_orig = normalize_text(&prepared_orig, true);
                if !norm_orig.is_empty() {
                    full_text = format!("{norm_orig}{full_text}");
                }
            }
            let (pref_lat, pref_frames) = if let Some(lp) = &req.continuation_latent {
                let (f, lat) = load_precomputed_latent(lp, self.weights.cfg.latent_dim)?;
                (lat, f)
            } else {
                let wp = req.continuation_wav.as_ref().unwrap();
                let wav =
                    load_reference_wav_48k(wp, req.ref_normalize_db, req.ref_ensure_max, None)?;
                let res = self.codec.encode_wav_48k(&self.pool, &wav)?;
                self.codec.unload_encoder();
                res
            };
            let (pref_state, pref_patches) = if pref_frames <= 256 {
                encode_latent_sequence_streaming_cpu(
                    &self.pool,
                    &self.weights,
                    "prefix_encoder",
                    "prefix_norm",
                    self.weights.cfg.prefix_layers,
                    &pref_lat,
                    pref_frames,
                    self.weights.cfg.prefix_patch_size,
                    self.weights.cfg.norm_eps,
                    false,
                )?
            } else {
                let pref_enc = self.weights.load_prefix_encoder_transient()?;
                encode_latent_sequence_cpu(
                    &self.pool,
                    &pref_enc,
                    &pref_lat,
                    pref_frames,
                    self.weights.cfg.prefix_patch_size,
                    self.weights.cfg.norm_eps,
                    false,
                )?
            };
            prefix_kv = Some(project_condition_kv_cpu(
                &self.pool,
                &self.weights,
                &pref_state,
                pref_patches,
                "latent",
            )?);
            target_start = pref_frames;
        }

        let text_ids = self.tokenizer.encode_strict(&full_text, 320, "text")?;
        let (text_state_arc, text_kv) = if let Some(hit) = self.text_cache.get(&text_ids) {
            (hit.state, hit.kv)
        } else {
            let st = self.encode_text_ids(&text_ids)?;
            let kv = project_condition_kv_cpu(
                &self.pool,
                &self.weights,
                &st,
                text_ids.len(),
                "text",
            )?;
            let entry = CachedTextEntry {
                state: Arc::new(st),
                kv,
            };
            self.text_cache.insert(text_ids.clone(), entry.clone());
            (entry.state, entry.kv)
        };
        let text_state: &[f32] = &text_state_arc;

        let (voice_state, style_state) = self.encode_captions(req)?;
        let voice_kv = if let Some((vs, vl)) = &voice_state {
            Some(project_condition_kv_cpu(
                &self.pool,
                &self.weights,
                vs,
                *vl,
                "voice",
            )?)
        } else {
            None
        };
        let style_kv = if let Some((ss, sl)) = &style_state {
            Some(project_condition_kv_cpu(
                &self.pool,
                &self.weights,
                ss,
                *sl,
                "style",
            )?)
        } else {
            None
        };

        let plain_text_kv = if self.weights.flow_mode == FlowMode::RfVelocity
            && req.guidance.needs_tag_branch()
        {
            if let Some(dropped) = tag_dropout_text(&full_text) {
                let pids = self.tokenizer.encode_strict(&dropped, 320, "plain_text")?;
                let pkv = if let Some(hit) = self.text_cache.get(&pids) {
                    hit.kv
                } else {
                    let pst = self.encode_text_ids(&pids)?;
                    let kv = project_condition_kv_cpu(
                        &self.pool,
                        &self.weights,
                        &pst,
                        pids.len(),
                        "text",
                    )?;
                    let entry = CachedTextEntry {
                        state: Arc::new(pst),
                        kv: kv.clone(),
                    };
                    self.text_cache.insert(pids, entry);
                    kv
                };
                Some(pkv)
            } else {
                None
            }
        } else {
            None
        };
        let prepare_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

        if let Some(tr) = trace.as_deref_mut() {
            tr.text_state = text_state.to_vec();
            if let Some(spk) = &cached_speaker {
                tr.speaker_state = spk.state_f32();
                // Export layer-0 K and V in [S, H, D] layout matching `main.rs:831-844`!
                let slen = spk.kv.len;
                let (ref k0, ref v0) = spk.kv.layers[0];
                tr.l0_k_spk = vec![0.0f32; slen * 20 * 64];
                tr.l0_v_spk = vec![0.0f32; slen * 20 * 64];
                for s_i in 0..slen {
                    for h in 0..20 {
                        for d in 0..64 {
                            let src = (h * slen + s_i) * 64 + d;
                            let dst = (s_i * 20 + h) * 64 + d;
                            tr.l0_k_spk[dst] = bf16::from_bits(k0[src]).to_f32();
                            tr.l0_v_spk[dst] = bf16::from_bits(v0[src]).to_f32();
                        }
                    }
                }
            }
        }

        // 3. Target duration
        let t_dur = Instant::now();
        let (frames, predicted_frames) = if let Some(sec) = req.seconds {
            let f = (sec * FRAMES_PER_SECOND as f64).round() as usize;
            ensure!(f > 0, "seconds must produce at least 1 frame");
            (f, None)
        } else {
            // Continuation uses `full_text` for DiT conditioning, but DurationPredictor
            // MUST receive ONLY `new_text` (upstream `inference_runtime.py:766`).
            let (dur_ids, dur_state_arc) = if full_text != new_text {
                let nids = self.tokenizer.encode_strict(&new_text, 320, "new_text")?;
                let st = if let Some(hit) = self.text_cache.get(&nids) {
                    hit.state
                } else {
                    Arc::new(self.encode_text_ids(&nids)?)
                };
                (nids, st)
            } else {
                (text_ids.clone(), Arc::clone(&text_state_arc))
            };
            let spk_f32 = cached_speaker.as_ref().map(|s| s.state_f32());
            let pred = predict_duration_frames_cpu(
                &self.pool,
                &self.weights,
                &dur_state_arc,
                &dur_ids,
                spk_f32.as_deref(),
                voice_state.as_ref().map(|(v, l)| (v.as_slice(), *l)),
                style_state.as_ref().map(|(v, l)| (v.as_slice(), *l)),
            )?;
            let scaled = pred * (req.duration_scale as f64);
            let min_f = (req.min_seconds * FRAMES_PER_SECOND as f64).round() as usize;
            let max_f = (req.max_seconds * FRAMES_PER_SECOND as f64).round() as usize;
            let f = (scaled.round() as usize).clamp(min_f.max(1), max_f.max(1));
            (f, Some(pred))
        };
        let duration_ms = t_dur.elapsed().as_secs_f64() * 1000.0;

        let ctx = CpuEncodedContextKv {
            text: text_kv,
            speaker: cached_speaker.as_ref().map(|s| s.kv.clone()),
            voice: voice_kv,
            style: style_kv,
            prefix: prefix_kv,
            plain_text: plain_text_kv,
            target_start,
        };

        // 4. Diffusion sampling + DACVAE decoding
        let num_cand = req.num_candidates.max(1);
        let mut candidates = Vec::with_capacity(num_cand);
        let mut dit_ms_total = 0.0f64;
        let mut decode_ms_total = 0.0f64;
        let mut ttfa_ms = 0.0f64;
        let mut ttfa_recorded = false;

        for c in 0..num_cand {
            let seed = req.seed.wrapping_add(c as u64);
            let n_elems = frames * 32;
            let mut init_noise = if c == 0 {
                if let Some(ext) = external_noise {
                    ensure!(ext.len() == n_elems, "external_noise length mismatch");
                    ext.to_vec()
                } else {
                    philox_normal_f32(n_elems, seed, 0)
                }
            } else {
                philox_normal_f32(n_elems, seed, 0)
            };
            if external_noise.is_none() || c > 0 {
                if let Some(tf) = req.truncation_factor {
                    if (tf - 1.0).abs() > 1e-6 {
                        for x in &mut init_noise {
                            *x *= tf;
                        }
                    }
                }
            }

            let t_dit = Instant::now();
            let latent = match self.weights.flow_mode {
                FlowMode::Pdd4Step | FlowMode::Pdd2Step => {
                    let v0_slot = if c == 0 {
                        trace.as_deref_mut().map(|tr| &mut tr.v0)
                    } else {
                        None
                    };
                    sample_pdd4_cpu(
                        &self.pool,
                        &self.weights,
                        &mut self.mod_cache,
                        &ctx,
                        &init_noise,
                        frames,
                        if self.weights.flow_mode == FlowMode::Pdd2Step { 2 } else { 4 },
                        v0_slot,
                    )?
                }
                FlowMode::RfVelocity => {
                    let steps = req.num_steps.unwrap_or(40);
                    let interleaved_cache_warmup = match req.cfg_guidance_mode.as_str() {
                        "interleaved" | "interleaved3" => Some(3),
                        "interleaved2" => Some(2),
                        "interleaved4" => Some(4),
                        _ => None,
                    };
                    let rf_opts = CpuRfOptions {
                        num_steps: steps,
                        guidance: req.guidance.clone(),
                        alternating: req.cfg_guidance_mode == "alternating",
                        interleaved_cache_warmup,
                        schedule_mode: req.t_schedule_mode.clone(),
                        sway_coeff: req.sway_coeff,
                        rf_solver: req.rf_solver.clone(),
                        cfg_zero_star: req.cfg_zero_star,
                        cfg_zero_init: req.cfg_zero_init,
                        apg_eta: req.apg_eta,
                        apg_norm_threshold: req.apg_norm_threshold,
                        cfg_cache_stride: req.cfg_cache_stride,
                        cfg_cache_taylor: req.cfg_cache_taylor,
                        rescale_k: req.rescale_k,
                        rescale_sigma: req.rescale_sigma,
                        speaker_kv_scale: req.speaker_kv_scale,
                        speaker_kv_min_t: req.speaker_kv_min_t,
                        speaker_kv_max_layers: req.speaker_kv_max_layers,
                    };
                    sample_rf_cpu(
                        &self.pool,
                        &self.weights,
                        &mut self.mod_cache,
                        &ctx,
                        &init_noise,
                        frames,
                        &rf_opts,
                    )?
                }
                FlowMode::MeanFlow => {
                    ensure!(
                        req.voice_caption.as_deref().map_or(true, |s| s.trim().is_empty()),
                        "MeanFlow checkpoint does not support voice_caption (distilled without voice captions)"
                    );
                    let steps = req.num_steps.unwrap_or(4);
                    sample_meanflow_cpu(
                        &self.pool,
                        &self.weights,
                        &mut self.mod_cache,
                        &ctx,
                        &init_noise,
                        frames,
                        steps,
                        &req.mf_schedule,
                    )?
                }
            };
            dit_ms_total += t_dit.elapsed().as_secs_f64() * 1000.0;

            let trimmed_frames = if req.trim_tail {
                find_flattening_point(
                    &latent,
                    self.weights.cfg.latent_dim,
                    req.tail_window_size,
                    req.tail_std_threshold,
                    req.tail_mean_threshold,
                )
                .clamp(1, frames)
            } else {
                frames
            };

            let t_dec = Instant::now();
            let mut chunk_hook = |chunk: &[f32]| {
                if !ttfa_recorded {
                    ttfa_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
                    ttfa_recorded = true;
                }
                if let Some(cb) = on_chunk.as_deref_mut() {
                    cb(chunk);
                }
            };
            let audio = if let Some(ref fd) = self.fast_decoder {
                let mut raw = fd.decode(&self.pool, &latent[..trimmed_frames * 32], trimmed_frames);
                // Gentle -1.0 dB headroom guard when raw peak exceeds 0.98 (LFM iSTFT has no built-in tanh limiter).
                let peak = raw.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                if peak > 0.98 {
                    let g = 0.891 / peak;
                    for s in &mut raw {
                        *s *= g;
                    }
                }
                chunk_hook(&raw);
                raw
            } else {
                let (pcm, _) = self.codec.decode_latent(
                    &self.pool,
                    &latent[..trimmed_frames * 32],
                    trimmed_frames,
                    self.opts.outer_tile,
                    self.opts.inner_slab_h2,
                    self.opts.h2_halo,
                    self.opts.first_chunk_frames,
                    Some(&mut chunk_hook),
                )?;
                pcm
            };
            decode_ms_total += t_dec.elapsed().as_secs_f64() * 1000.0;

            candidates.push(CpuSynthCandidate {
                audio,
                latent,
                frames,
                trimmed_frames,
                seed,
            });
        }

        let total_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        if !ttfa_recorded {
            ttfa_ms = total_ms;
        }
        let sample_rate = self.sample_rate();
        let audio_samples = candidates.first().map_or(0, |c| c.audio.len());
        let trimmed_frames = candidates.first().map_or(frames, |c| c.trimmed_frames);
        let audio_sec = (audio_samples as f64) / (sample_rate as f64);
        let rtf = if audio_sec > 0.0 {
            (total_ms / 1000.0) / audio_sec
        } else {
            0.0
        };
        let mem = sample_host_mem();

        Ok(CpuSynthOutput {
            candidates,
            timings: CpuSynthTimings {
                speaker_ms,
                speaker_cache_hit,
                prepare_ms,
                duration_ms,
                dit_ms: dit_ms_total,
                decode_ms: decode_ms_total,
                total_ms,
                ttfa_ms,
                frames,
                trimmed_frames,
                audio_samples,
                sample_rate,
                rtf,
                host_ram_ws_mib: mem.ws_mib(),
                host_ram_private_mib: mem.private_mib(),
            },
            predicted_frames,
        })
    }
}
