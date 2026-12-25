use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const FRAMES_PER_SECOND: usize = 25;
pub const SAMPLE_RATE: u32 = 48_000;
pub const HOP_LENGTH: usize = 1920; // 48000 / 25

pub const V5_SPECIAL_TOKENS: [&str; 14] = [
    "<whisper>",
    "</whisper>",
    "<emphasis>",
    "</emphasis>",
    "<soft>",
    "</soft>",
    "<fast>",
    "</fast>",
    "<slow>",
    "</slow>",
    "<stress>",
    "</stress>",
    "<forceful>",
    "</forceful>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlowMode {
    /// Standard 40-step Rectified Flow with CFG (`out_proj` has 32 output channels).
    RfVelocity,
    /// DeNA Parallel Decoding Distillation 4-step (`out_proj` has 128 = 4*32 output channels, cosine schedule, no CFG).
    Pdd4Step,
    /// DeNA Parallel Decoding Distillation 2-step (`out_proj` has 64 = 2*32 output channels, cosine schedule, no CFG).
    Pdd2Step,
    /// Aratako MeanFlow distilled few-step (`delta_cond_module` present, no CFG).
    MeanFlow,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelConfig {
    pub flow_parameterization: String,
    pub latent_dim: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub text_dim: usize,
    pub caption_dim: usize,
    pub speaker_dim: usize,
    pub speaker_layers: usize,
    pub speaker_heads: usize,
    pub speaker_mlp_ratio: f64,
    pub speaker_patch_size: usize,
    pub prefix_dim: usize,
    pub prefix_layers: usize,
    pub prefix_heads: usize,
    pub prefix_mlp_ratio: f64,
    pub prefix_patch_size: usize,
    pub timestep_embed_dim: usize,
    pub adaln_rank: usize,
    pub norm_eps: f32,
    pub text_vocab_size: usize,
    pub text_add_bos: bool,
    pub text_special_tokens: Vec<String>,
    pub pretrained_projector_hidden_ratio: f64,
    pub use_duration_predictor: bool,
    pub duration_hidden_dim: usize,
    pub duration_layers: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            flow_parameterization: "rf_velocity".into(),
            latent_dim: 32,
            model_dim: 1280,
            num_layers: 12,
            num_heads: 20,
            mlp_ratio: 2.875,
            text_dim: 512,
            caption_dim: 512,
            speaker_dim: 768,
            speaker_layers: 8,
            speaker_heads: 12,
            speaker_mlp_ratio: 2.6,
            speaker_patch_size: 4,
            prefix_dim: 768,
            prefix_layers: 8,
            prefix_heads: 12,
            prefix_mlp_ratio: 2.6,
            prefix_patch_size: 4,
            timestep_embed_dim: 512,
            adaln_rank: 192,
            norm_eps: 1e-5,
            text_vocab_size: 102_400,
            text_add_bos: true,
            text_special_tokens: V5_SPECIAL_TOKENS.iter().map(|s| (*s).to_string()).collect(),
            pretrained_projector_hidden_ratio: 2.0,
            use_duration_predictor: true,
            duration_hidden_dim: 1024,
            duration_layers: 3,
        }
    }
}

impl ModelConfig {
    pub fn mlp_hidden_dim(&self) -> usize {
        (self.model_dim as f64 * self.mlp_ratio) as usize
    }
    pub fn speaker_mlp_hidden_dim(&self) -> usize {
        (self.speaker_dim as f64 * self.speaker_mlp_ratio) as usize
    }
    pub fn prefix_mlp_hidden_dim(&self) -> usize {
        (self.prefix_dim as f64 * self.prefix_mlp_ratio) as usize
    }
    pub fn head_dim(&self) -> usize {
        self.model_dim / self.num_heads
    }
    pub fn vocab_size_resolved(&self) -> usize {
        self.text_vocab_size + self.text_special_tokens.len()
    }
    pub fn scope_token_pairs(&self) -> Vec<(u32, u32)> {
        let mut pairs = Vec::new();
        let base = self.text_vocab_size as u32;
        for (i, tok) in self.text_special_tokens.iter().enumerate() {
            if tok.starts_with('<') && !tok.starts_with("</") && tok.ends_with('>') {
                let close = format!("</{}", &tok[1..]);
                if let Some(j) = self.text_special_tokens.iter().position(|t| t == &close) {
                    pairs.push((base + i as u32, base + j as u32));
                }
            }
        }
        pairs
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct TextBackboneConfig {
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub local_attention: usize,
    pub global_attn_every_n_layers: usize,
    pub norm_eps: f32,
    pub global_rope_theta: f32,
    pub local_rope_theta: f32,
}

impl Default for TextBackboneConfig {
    fn default() -> Self {
        Self {
            model_type: "modernbert".into(),
            num_hidden_layers: 25,
            hidden_size: 768,
            intermediate_size: 3072,
            num_attention_heads: 12,
            local_attention: 128,
            global_attn_every_n_layers: 3,
            norm_eps: 1e-5,
            global_rope_theta: 160_000.0,
            local_rope_theta: 10_000.0,
        }
    }
}

impl TextBackboneConfig {
    pub fn from_hf_json(v: &serde_json::Value) -> Self {
        let mut cfg = Self::default();
        if let Some(s) = v.get("model_type").and_then(|x| x.as_str()) {
            cfg.model_type = s.to_string();
        }
        if let Some(n) = v.get("num_hidden_layers").and_then(|x| x.as_u64()) {
            cfg.num_hidden_layers = n as usize;
        }
        if let Some(n) = v.get("hidden_size").and_then(|x| x.as_u64()) {
            cfg.hidden_size = n as usize;
        }
        if let Some(n) = v.get("intermediate_size").and_then(|x| x.as_u64()) {
            cfg.intermediate_size = n as usize;
        }
        if let Some(n) = v.get("num_attention_heads").and_then(|x| x.as_u64()) {
            cfg.num_attention_heads = n as usize;
        }
        if let Some(n) = v.get("local_attention").and_then(|x| x.as_u64()) {
            cfg.local_attention = n as usize;
        }
        if let Some(n) = v.get("global_attn_every_n_layers").and_then(|x| x.as_u64()) {
            cfg.global_attn_every_n_layers = n as usize;
        }
        if let Some(e) = v.get("norm_eps").and_then(|x| x.as_f64()) {
            cfg.norm_eps = e as f32;
        }
        if let Some(t) = v.get("global_rope_theta").and_then(|x| x.as_f64()) {
            cfg.global_rope_theta = t as f32;
        }
        if let Some(t) = v.get("local_rope_theta").and_then(|x| x.as_f64()) {
            cfg.local_rope_theta = t as f32;
        }
        if let Some(rp) = v.get("rope_parameters") {
            if let Some(t) = rp
                .get("full_attention")
                .and_then(|x| x.get("rope_theta"))
                .and_then(|x| x.as_f64())
            {
                cfg.global_rope_theta = t as f32;
            }
            if let Some(t) = rp
                .get("sliding_attention")
                .and_then(|x| x.get("rope_theta"))
                .and_then(|x| x.as_f64())
            {
                cfg.local_rope_theta = t as f32;
            }
        }
        cfg
    }

    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        self.global_attn_every_n_layers == 0 || layer_idx % self.global_attn_every_n_layers == 0
    }

    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.is_global_layer(layer_idx) {
            self.global_rope_theta
        } else {
            self.local_rope_theta
        }
    }

    /// Half-width for symmetric local sliding window: `|i - j| <= window`.
    /// ModernBERT `local_attention = 128` corresponds to `|i - j| <= 64`.
    pub fn layer_window_half(&self, layer_idx: usize) -> usize {
        if self.is_global_layer(layer_idx) {
            0
        } else {
            self.local_attention / 2
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct CfgGuidance {
    pub scale_text: f32,
    pub scale_speaker: f32,
    pub scale_voice: f32,
    pub scale_style: f32,
    pub scale_tag: f32,
    pub min_t: f32,
    pub max_t: f32,
    pub min_t_voice: f32,
    pub min_t_style: f32,
    pub min_t_tag: f32,
}

impl Default for CfgGuidance {
    fn default() -> Self {
        Self {
            scale_text: 3.0,
            scale_speaker: 5.0,
            scale_voice: 3.0,
            scale_style: 5.0,
            scale_tag: 5.0,
            min_t: 0.5,
            max_t: 1.0,
            min_t_voice: 0.7,
            min_t_style: 0.7,
            min_t_tag: 0.7,
        }
    }
}

impl CfgGuidance {
    pub fn needs_tag_branch(&self) -> bool {
        let text = self.scale_text.max(0.0);
        (self.scale_tag - text).abs() > 1e-7 || (text > 0.0 && self.min_t_tag > self.min_t)
    }

    pub fn tag_start(&self) -> f32 {
        self.min_t_tag.max(self.min_t)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct SamplingRequest {
    pub text: String,
    #[serde(default)]
    pub text_lang: crate::zh_g2p::TextLang,
    pub voice_caption: Option<String>,
    pub style_caption: Option<String>,
    pub ref_wavs: Vec<PathBuf>,
    pub ref_latents: Vec<PathBuf>,
    pub ref_normalize_db: Option<f32>,
    pub ref_ensure_max: bool,
    pub max_ref_seconds: f64,
    pub original_text: Option<String>,
    pub continuation_wav: Option<PathBuf>,
    pub continuation_latent: Option<PathBuf>,
    pub seconds: Option<f64>,
    pub duration_scale: f32,
    pub min_seconds: f64,
    pub max_seconds: f64,
    pub num_steps: Option<usize>,
    pub seed: u64,
    pub num_candidates: usize,
    pub guidance: CfgGuidance,
    pub cfg_guidance_mode: String,
    pub t_schedule_mode: String,
    pub sway_coeff: f32,
    /// RF ODE solver: `"euler"` (default) or `"ab2"` (zero-NFE 2nd-order Adams-Bashforth with boundary reset).
    pub rf_solver: String,
    /// Enable CFG-Zero* optimal unconditional velocity projection scaling (zero extra NFE).
    pub cfg_zero_star: bool,
    /// Enable CFG-Zero* Zero-Init (Fan et al. arXiv:2503.18886): set `v_0 = 0` at `t ~ 1.0`, skipping step-0 DiT eval.
    pub cfg_zero_init: bool,
    /// Optional APG (Adaptive Projected Guidance) parallel weight `eta` (e.g. `0.0` or `0.25`; zero extra NFE).
    pub apg_eta: Option<f32>,
    /// Optional APG guidance norm clamp threshold (e.g. `2.5`).
    pub apg_norm_threshold: Option<f32>,
    /// CFG branch cache stride (`1` = disabled/default; `2` = recompute uncond drop branches every 2nd step).
    pub cfg_cache_stride: usize,
    /// When `cfg_cache_stride > 1`, use 1st-order Taylor linear extrapolation for skipped CFG deltas.
    pub cfg_cache_taylor: bool,
    /// MeanFlow time grid (`"linear"`, `"cosine"`, `"power:<p>"`, or `"custom:1.0,...,0.0"`).
    pub mf_schedule: String,
    pub truncation_factor: Option<f32>,
    pub rescale_k: Option<f32>,
    pub rescale_sigma: Option<f32>,
    pub speaker_kv_scale: Option<f32>,
    pub speaker_kv_min_t: Option<f32>,
    pub speaker_kv_max_layers: Option<usize>,
    pub trim_tail: bool,
    pub tail_window_size: usize,
    pub tail_std_threshold: f32,
    pub tail_mean_threshold: f32,
}

impl Default for SamplingRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            text_lang: crate::zh_g2p::TextLang::Auto,
            voice_caption: None,
            style_caption: None,
            ref_wavs: Vec::new(),
            ref_latents: Vec::new(),
            ref_normalize_db: Some(-16.0),
            ref_ensure_max: true,
            max_ref_seconds: 120.0,
            original_text: None,
            continuation_wav: None,
            continuation_latent: None,
            seconds: None,
            duration_scale: 1.0,
            min_seconds: 0.5,
            max_seconds: 60.0,
            num_steps: None,
            seed: 42,
            num_candidates: 1,
            guidance: CfgGuidance::default(),
            cfg_guidance_mode: "independent".into(),
            t_schedule_mode: "linear".into(),
            sway_coeff: -1.0,
            rf_solver: "euler".into(),
            cfg_zero_star: false,
            cfg_zero_init: false,
            apg_eta: None,
            apg_norm_threshold: None,
            cfg_cache_stride: 1,
            cfg_cache_taylor: false,
            mf_schedule: "linear".into(),
            truncation_factor: None,
            rescale_k: None,
            rescale_sigma: None,
            speaker_kv_scale: None,
            speaker_kv_min_t: None,
            speaker_kv_max_layers: None,
            trim_tail: true,
            tail_window_size: 20,
            tail_std_threshold: 0.05,
            tail_mean_threshold: 0.1,
        }
    }
}

/// Build flow time schedule of length `steps + 1`, strictly decreasing to 0.
pub fn build_rf_schedule(steps: usize, mode: &str, sway_coeff: f32) -> Result<Vec<f32>> {
    ensure!((1..=1000).contains(&steps), "num_steps must be in 1..=1000");
    if mode == "nonuniform20" {
        ensure!(steps == 20, "t_schedule_mode='nonuniform20' requires num_steps=20");
        // 12 CFG-zone intervals (0..20/40) + 8 uncond-zone intervals (20..40/40), lands on CFG boundary 20/40.
        let grid = [
            0u32, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 29, 32, 35, 38, 39, 40,
        ];
        return Ok(grid
            .into_iter()
            .map(|i| ((1.0 - (i as f64) / 40.0) * 0.999) as f32)
            .collect());
    }
    if mode == "nonuniform18" {
        ensure!(steps == 18, "t_schedule_mode='nonuniform18' requires num_steps=18");
        // 10 CFG-zone intervals (0..20/40) + 8 uncond-zone intervals (20..40/40), lands on CFG boundary 20/40.
        let grid = [
            0u32, 1, 2, 4, 6, 8, 10, 12, 14, 17, 20, 23, 26, 29, 32, 35, 38, 39, 40,
        ];
        return Ok(grid
            .into_iter()
            .map(|i| ((1.0 - (i as f64) / 40.0) * 0.999) as f32)
            .collect());
    }
    if mode == "nonuniform16" {
        ensure!(steps == 16, "t_schedule_mode='nonuniform16' requires num_steps=16");
        // 9 CFG-zone intervals (0..20/40) + 7 uncond-zone intervals (20..40/40), lands on CFG boundary 20/40.
        let grid = [
            0u32, 1, 2, 4, 6, 9, 12, 15, 18, 20, 24, 28, 32, 35, 38, 39, 40,
        ];
        return Ok(grid
            .into_iter()
            .map(|i| ((1.0 - (i as f64) / 40.0) * 0.999) as f32)
            .collect());
    }
    if mode == "nonuniform14" {
        ensure!(steps == 14, "t_schedule_mode='nonuniform14' requires num_steps=14");
        // 8 CFG-zone intervals (0..20/40) + 6 uncond-zone intervals (20..40/40), lands on CFG boundary 20/40.
        let grid = [
            0u32, 1, 2, 5, 8, 11, 14, 17, 20, 25, 30, 34, 38, 39, 40,
        ];
        return Ok(grid
            .into_iter()
            .map(|i| ((1.0 - (i as f64) / 40.0) * 0.999) as f32)
            .collect());
    }
    if mode == "nonuniform12" {
        ensure!(steps == 12, "t_schedule_mode='nonuniform12' requires num_steps=12");
        // 7 CFG-zone intervals (0..20/40) + 5 uncond-zone intervals (20..40/40), lands on CFG boundary 20/40.
        let grid = [
            0u32, 1, 3, 6, 10, 14, 17, 20, 26, 32, 36, 39, 40,
        ];
        return Ok(grid
            .into_iter()
            .map(|i| ((1.0 - (i as f64) / 40.0) * 0.999) as f32)
            .collect());
    }
    if mode == "nonuniform" {
        ensure!(steps == 24, "t_schedule_mode='nonuniform' requires num_steps=24");
        // Official Aratako/Irodori-TTS PR #74 schedule: keep first 14 and last 2 intervals
        // of the 40-step grid, combining the middle 24 into 8 triple-intervals (lands on CFG boundary idx=20).
        let mut u_list = Vec::with_capacity(25);
        for i in 0..14 {
            u_list.push(i as f64 / 40.0);
        }
        for i in (14..38).step_by(3) {
            u_list.push(i as f64 / 40.0);
        }
        for i in 38..=40 {
            u_list.push(i as f64 / 40.0);
        }
        return Ok(u_list.into_iter().map(|u| ((1.0 - u) * 0.999) as f32).collect());
    }
    let mut times = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let mut u = (i as f64) / (steps as f64);
        match mode {
            "linear" => {}
            "sway" => {
                let c = sway_coeff as f64;
                u = (u + c * ((0.5 * std::f64::consts::PI * u).cos() + u - 1.0)).clamp(0.0, 1.0);
            }
            other => bail!("unsupported t_schedule_mode: {other}"),
        }
        times.push(((1.0 - u) * 0.999) as f32);
    }
    ensure!(
        times.windows(2).all(|w| w[0] > w[1]),
        "RF schedule is not strictly decreasing"
    );
    Ok(times)
}

/// Exact cosine schedule used by DeNA PDD-4step (matches `dena-pdd/4step/README.md`).
pub fn build_pdd_schedule(steps: usize) -> Result<Vec<f32>> {
    ensure!(steps > 0 && 128 % steps == 0, "PDD steps must divide 128");
    let mut grid = [0.0f64; 129];
    for (j, slot) in grid.iter_mut().enumerate() {
        *slot = ((j as f64) * std::f64::consts::PI / 256.0).cos();
    }
    grid[0] = 1.0;
    grid[128] = 0.0;
    let stride = 128 / steps;
    Ok((0..=steps).map(|i| grid[i * stride] as f32).collect())
}

/// Build decreasing MeanFlow time grid `1.0 -> 0.0` (length `steps + 1`).
/// Supports `"linear"`, `"cosine"`, `"power:<p>"`, `"gentle"` (`1.0,0.80,0.60,0.40,0.23,0.10,0.0` for 6-step),
/// and `"custom:1.0,0.65,...,0.0"`.
pub fn build_meanflow_schedule(steps: usize, spec: &str) -> Result<Vec<f32>> {
    ensure!(steps > 0, "MeanFlow steps must be positive");
    let s = spec.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("linear") {
        let mut times = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            times.push((1.0 - (i as f64) / (steps as f64)) as f32);
        }
        return Ok(times);
    }
    if s.eq_ignore_ascii_case("gentle") {
        if steps == 6 {
            return Ok(vec![1.0, 0.80, 0.60, 0.40, 0.23, 0.10, 0.0]);
        }
        if steps == 8 {
            return Ok(vec![1.0, 0.85, 0.70, 0.55, 0.40, 0.27, 0.16, 0.07, 0.0]);
        }
        // Fallback for non-6 steps: gentle power:1.25
        let mut times = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let rem = (1.0 - (i as f64) / (steps as f64)).max(0.0);
            times.push(rem.powf(1.25) as f32);
        }
        times[0] = 1.0;
        *times.last_mut().unwrap() = 0.0;
        return Ok(times);
    }
    if s.eq_ignore_ascii_case("cosine") {
        let mut times = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let u = (i as f64) / (steps as f64);
            times.push((0.5 * (1.0 + (std::f64::consts::PI * u).cos())) as f32);
        }
        times[0] = 1.0;
        *times.last_mut().unwrap() = 0.0;
        return Ok(times);
    }
    if let Some(rest) = s.strip_prefix("power:") {
        let p: f64 = rest
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid power schedule '{spec}'"))?;
        ensure!(p > 0.05 && p < 10.0, "power must be in (0.05, 10.0), got {p}");
        let mut times = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let rem = (1.0 - (i as f64) / (steps as f64)).max(0.0);
            times.push(rem.powf(p) as f32);
        }
        times[0] = 1.0;
        *times.last_mut().unwrap() = 0.0;
        return Ok(times);
    }
    if let Some(rest) = s.strip_prefix("custom:") {
        let times: Vec<f32> = rest
            .split(',')
            .map(|x| x.trim().parse::<f32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| anyhow::anyhow!("invalid custom schedule '{spec}'"))?;
        ensure!(
            times.len() >= 2 && times.windows(2).all(|w| w[0] > w[1]),
            "custom MeanFlow schedule must have >=2 strictly decreasing values"
        );
        return Ok(times);
    }
    bail!("unsupported mf_schedule '{spec}' (use linear | gentle | cosine | power:<p> | custom:<csv>)");
}
