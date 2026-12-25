//! Pure-Rust CPU Diffusion Transformer (DiT) execution:
//! - Compact BF16 Context KV cache (`CpuSpeakerLruCache`, default 48 MiB)
//! - Precomputed LowRankAdaLN modulation table cache (`CpuModTableCache`, default 12 MiB)
//! - DeNA 4-step Parallel Decoding Distillation (`sample_pdd4_cpu`)
//! - Full RF 24/40-step Sampler (`sample_rf_cpu`) with linear/sway, independent/alternating CFG,
//!   tag dropout, voice/style/prefix conditioning, rescale, and speaker KV scaling.

use crate::gemm_kernel::{
    gemm_packed_parallel, gemm_packed_with_scratch_parallel, gemm_vnni_g64_prequant_parallel,
    lowrank_adaln_to_vnni_g64_parallel, swiglu_to_vnni_g64_parallel, Epilogue, PackedMatrix,
    VnniActScratch,
};
use crate::math::{
    add_bf16_inplace, attention_multi_span_parallel, build_dit_rope_table, context_kv_pack_bf16_bits,
    dit_qk_norm_half_rope_bf16_parallel, lowrank_adaln_rows_bf16_parallel, rmsnorm_rows_bf16_parallel, round_bf16, round_bf16_slice,
    silu_bf16_inplace, swiglu_merged_bf16_parallel, timestep_embedding_bf16, CpuKvSpan,
};
use crate::pool::CpuPool;
use crate::weights::{CpuLowRankAdaLn, CpuModelWeights};
use anyhow::Result;
use half::bf16;
use iro_model::{build_pdd_schedule, build_rf_schedule, CfgGuidance};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn cpu_profile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("IRO_CPU_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty()))
}

#[derive(Default)]
struct DitStepProfile {
    steps: usize,
    total_rows: usize,
    in_proj_ms: f64,
    adaln_ms: f64,
    wqkvg_ms: f64,
    qk_rope_ms: f64,
    attn_ms: f64,
    wo_ms: f64,
    res_ms: f64,
    w13_ms: f64,
    swiglu_ms: f64,
    w2_ms: f64,
    out_proj_ms: f64,
}

impl DitStepProfile {
    fn print_report(&self, label: &str) {
        let sum = self.in_proj_ms
            + self.adaln_ms
            + self.wqkvg_ms
            + self.qk_rope_ms
            + self.attn_ms
            + self.wo_ms
            + self.res_ms
            + self.w13_ms
            + self.swiglu_ms
            + self.w2_ms
            + self.out_proj_ms;
        eprintln!(
            "[IRO_CPU_PROFILE DiT:{label}] steps={} total_branch_rows={} sum={:.2} ms | in={:.1} adaln={:.1}({:.0}%) wqkvg={:.1}({:.0}%) qk_rope={:.1}({:.0}%) attn={:.1}({:.0}%) wo={:.1}({:.0}%) w13={:.1}({:.0}%) swiglu={:.1}({:.0}%) w2={:.1}({:.0}%) res={:.1}({:.0}%) out={:.1}",
            self.steps,
            self.total_rows,
            sum,
            self.in_proj_ms,
            self.adaln_ms, 100.0 * self.adaln_ms / sum.max(1e-6),
            self.wqkvg_ms, 100.0 * self.wqkvg_ms / sum.max(1e-6),
            self.qk_rope_ms, 100.0 * self.qk_rope_ms / sum.max(1e-6),
            self.attn_ms, 100.0 * self.attn_ms / sum.max(1e-6),
            self.wo_ms, 100.0 * self.wo_ms / sum.max(1e-6),
            self.w13_ms, 100.0 * self.w13_ms / sum.max(1e-6),
            self.swiglu_ms, 100.0 * self.swiglu_ms / sum.max(1e-6),
            self.w2_ms, 100.0 * self.w2_ms / sum.max(1e-6),
            self.res_ms, 100.0 * self.res_ms / sum.max(1e-6),
            self.out_proj_ms,
        );
    }
}

/// Projected head-major `[20, len, 64]` compact BF16 bits `(K, V)` across all 12 DiT layers.
/// Only 61,440 bytes per condition token!
#[derive(Clone)]
pub struct CpuSourceKv {
    pub len: usize,
    pub layers: Arc<Vec<(Vec<u16>, Vec<u16>)>>,
}

impl CpuSourceKv {
    pub fn byte_size(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| (k.len() + v.len()) * 2)
            .sum()
    }
}

/// Cached speaker state (`[S, 768]` compact BF16 bits) + 12-layer pre-projected speaker KV.
#[derive(Clone)]
pub struct CpuCachedSpeaker {
    pub state_bf16: Arc<Vec<u16>>,
    pub num_tokens: usize,
    pub kv: CpuSourceKv,
}

impl CpuCachedSpeaker {
    pub fn state_f32(&self) -> Vec<f32> {
        self.state_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32())
            .collect()
    }

    pub fn byte_size(&self) -> usize {
        self.state_bf16.len() * 2 + self.kv.byte_size()
    }
}

/// Byte-budgeted multi-speaker LRU cache (default 48 MiB — holds a full 120s reference or 50+ 2s refs).
pub struct CpuSpeakerLruCache {
    max_bytes: usize,
    cur_bytes: usize,
    order: VecDeque<String>,
    entries: HashMap<String, CpuCachedSpeaker>,
}

impl CpuSpeakerLruCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cur_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    pub fn get(&mut self, key: &str) -> Option<CpuCachedSpeaker> {
        if let Some(val) = self.entries.get(key).cloned() {
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key.to_string());
            Some(val)
        } else {
            None
        }
    }

    pub fn insert(&mut self, key: String, val: CpuCachedSpeaker) {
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
            if let Some(evict_key) = self.order.pop_front() {
                if let Some(evicted) = self.entries.remove(&evict_key) {
                    self.cur_bytes = self.cur_bytes.saturating_sub(evicted.byte_size());
                }
            }
        }
        self.cur_bytes += bytes;
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn bytes(&self) -> usize {
        self.cur_bytes
    }
    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.cur_bytes = 0;
    }
}

pub struct CpuEncodedContextKv {
    pub text: CpuSourceKv,
    pub speaker: Option<CpuSourceKv>,
    pub voice: Option<CpuSourceKv>,
    pub style: Option<CpuSourceKv>,
    pub prefix: Option<CpuSourceKv>,
    pub plain_text: Option<CpuSourceKv>,
    pub target_start: usize,
}

/// Project one condition state `[len, in_dim]` across all 12 DiT blocks into compact `[20, len, 64]` BF16 K/V.
/// For transient sources (`speaker`/`voice`/`style`/`latent`), streams one weight tensor at a time directly via
/// zero-pack row-major AVX2 GEMM — eliminates 45 MiB transient RAM spike AND single-threaded packing overhead!
pub fn project_condition_kv_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    state: &[f32],
    len: usize,
    source_kind: &str,
) -> Result<CpuSourceKv> {
    let is_prefix = source_kind == "latent";
    let eps = weights.cfg.norm_eps;
    let mut tmp_k = vec![0.0f32; len * 1280];
    let mut tmp_v = vec![0.0f32; len * 1280];
    let mut io_buf: Vec<u32> = Vec::new();
    let mut scale_buf: Vec<u32> = Vec::new();
    let mut layers = Vec::with_capacity(weights.blocks.len());

    for (li, block) in weights.blocks.iter().enumerate() {
        match source_kind {
            "text" => {
                gemm_packed_parallel(pool, state, &block.wk_text, &mut tmp_k, len, Epilogue::RoundBf16);
                gemm_packed_parallel(pool, state, &block.wv_text, &mut tmp_v, len, Epilogue::RoundBf16);
            }
            "speaker" | "voice" | "style" | "latent" => {
                let bp = format!("blocks.{li}.attention");
                weights.run_linear_streaming_buf(
                    pool,
                    &format!("{bp}.wk_{source_kind}.weight"),
                    state,
                    &mut tmp_k,
                    len,
                    true,
                    &mut io_buf,
                    &mut scale_buf,
                )?;
                weights.run_linear_streaming_buf(
                    pool,
                    &format!("{bp}.wv_{source_kind}.weight"),
                    state,
                    &mut tmp_v,
                    len,
                    true,
                    &mut io_buf,
                    &mut scale_buf,
                )?;
            }
            other => anyhow::bail!("unknown condition source {other}"),
        }
        let (k_hm, v_hm) =
            context_kv_pack_bf16_bits(&tmp_k, &tmp_v, &block.k_norm, len, is_prefix, eps);
        layers.push((k_hm, v_hm));
    }

    Ok(CpuSourceKv {
        len,
        layers: Arc::new(layers),
    })
}

/// Precomputed LowRankAdaLN modulation table (`[steps, 12, 2, 3, 1280]` f32 BF16-rounded),
/// plus precomputed `tanh(res_gate)` (`[steps, 12, 2, 1280]` f32) to avoid hot-loop `tanh()` calls.
#[derive(Clone)]
pub struct CpuModTable {
    /// `[steps * 72 * 1280]` BF16 bits.
    pub data_bf16: Arc<Vec<u16>>,
    /// `[steps * 24 * 1280]` precomputed `tanh(bf16_gate)` f32.
    pub gate_tanh: Arc<Vec<f32>>,
    pub steps: usize,
}

impl CpuModTable {
    pub fn byte_size(&self) -> usize {
        self.data_bf16.len() * 2 + self.gate_tanh.len() * 4
    }

    pub fn unpack_row(&self, step: usize, layer: usize, sublayer: usize, slot: usize, dst: &mut [f32]) {
        let row_idx = (step * 24 + layer * 2 + sublayer) * 3 + slot;
        let off = row_idx * 1280;
        let src = &self.data_bf16[off..off + 1280];
        for i in 0..1280 {
            dst[i] = bf16::from_bits(src[i]).to_f32();
        }
    }

    #[inline]
    pub fn gate_tanh_slice(&self, step: usize, layer: usize, sublayer: usize) -> &[f32] {
        let idx = (step * 24 + layer * 2 + sublayer) * 1280;
        &self.gate_tanh[idx..idx + 1280]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ModKey {
    /// `0 = RF`, `1 = PDD`, `2 = MeanFlow`.
    flow_tag: u8,
    steps: usize,
    schedule_mode: String,
    sway_bits: u32,
}

pub struct CpuModTableCache {
    max_bytes: usize,
    cur_bytes: usize,
    order: VecDeque<ModKey>,
    map: HashMap<ModKey, CpuModTable>,
}

impl CpuModTableCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cur_bytes: 0,
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build(
        &mut self,
        pool: &CpuPool,
        weights: &CpuModelWeights,
        flow_tag: u8,
        steps: usize,
        schedule_mode: &str,
        sway_coeff: f32,
        times: &[f32],
        deltas: Option<&[f32]>,
    ) -> Result<CpuModTable> {
        let key = ModKey {
            flow_tag,
            steps,
            schedule_mode: schedule_mode.to_string(),
            sway_bits: sway_coeff.to_bits(),
        };
        if let Some(hit) = self.map.get(&key).cloned() {
            return Ok(hit);
        }
        let built = precompute_mod_table_cpu(pool, weights, times, deltas)?;
        let bytes = built.byte_size();
        if bytes <= self.max_bytes {
            while self.cur_bytes + bytes > self.max_bytes && !self.order.is_empty() {
                if let Some(old_k) = self.order.pop_front() {
                    if let Some(old_v) = self.map.remove(&old_k) {
                        self.cur_bytes = self.cur_bytes.saturating_sub(old_v.byte_size());
                    }
                }
            }
            self.cur_bytes += bytes;
            self.order.push_back(key.clone());
            self.map.insert(key, built.clone());
        }
        Ok(built)
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.cur_bytes = 0;
    }
}

fn precompute_mod_table_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    times: &[f32],
    deltas: Option<&[f32]>,
) -> Result<CpuModTable> {
    let steps = times.len();
    let t_emb = timestep_embedding_bf16(times);
    let mut h0 = vec![0.0f32; steps * 1280];
    let mut h1 = vec![0.0f32; steps * 1280];
    let mut cond = vec![0.0f32; steps * 3840];

    gemm_packed_parallel(pool, &t_emb, &weights.cond_w0, &mut h0, steps, Epilogue::None);
    round_bf16_slice(&mut h0);
    silu_bf16_inplace(&mut h0);
    gemm_packed_parallel(pool, &h0, &weights.cond_w2, &mut h1, steps, Epilogue::None);
    round_bf16_slice(&mut h1);
    silu_bf16_inplace(&mut h1);
    gemm_packed_parallel(pool, &h1, &weights.cond_w4, &mut cond, steps, Epilogue::None);
    round_bf16_slice(&mut cond);

    if let (Some(dt_slice), Some((dw0, dw2, dw4))) = (deltas, &weights.delta_cond) {
        let d_emb = timestep_embedding_bf16(dt_slice);
        let mut d_cond = vec![0.0f32; steps * 3840];
        gemm_packed_parallel(pool, &d_emb, dw0, &mut h0, steps, Epilogue::None);
        round_bf16_slice(&mut h0);
        silu_bf16_inplace(&mut h0);
        gemm_packed_parallel(pool, &h0, dw2, &mut h1, steps, Epilogue::None);
        round_bf16_slice(&mut h1);
        silu_bf16_inplace(&mut h1);
        gemm_packed_parallel(pool, &h1, dw4, &mut d_cond, steps, Epilogue::None);
        round_bf16_slice(&mut d_cond);
        add_bf16_inplace(&mut cond, &d_cond);
    }

    let mut base_s = vec![0.0f32; steps * 1280];
    let mut base_sc = vec![0.0f32; steps * 1280];
    let mut base_g = vec![0.0f32; steps * 1280];
    for i in 0..steps {
        base_s[i * 1280..(i + 1) * 1280].copy_from_slice(&cond[i * 3840..i * 3840 + 1280]);
        base_sc[i * 1280..(i + 1) * 1280]
            .copy_from_slice(&cond[i * 3840 + 1280..i * 3840 + 2560]);
        base_g[i * 1280..(i + 1) * 1280]
            .copy_from_slice(&cond[i * 3840 + 2560..i * 3840 + 3840]);
    }
    let mut silu_s = base_s.clone();
    let mut silu_sc = base_sc.clone();
    let mut silu_g = base_g.clone();
    silu_bf16_inplace(&mut silu_s);
    silu_bf16_inplace(&mut silu_sc);
    silu_bf16_inplace(&mut silu_g);

    let rank = weights.cfg.adaln_rank; // 192
    let mut low = vec![0.0f32; steps * rank];
    let mut up = vec![0.0f32; steps * 1280];
    let mut table = vec![0u16; steps * 72 * 1280];
    let mut gate_tanh = vec![0.0f32; steps * 24 * 1280];

    let mut compute_one = |adaln: &CpuLowRankAdaLn, layer_idx: usize, sub_idx: usize| {
        let parts = [
            (&base_s, &silu_s, &adaln.shift_down, &adaln.shift_up_w, &adaln.shift_up_b, 0usize),
            (&base_sc, &silu_sc, &adaln.scale_down, &adaln.scale_up_w, &adaln.scale_up_b, 1usize),
            (&base_g, &silu_g, &adaln.gate_down, &adaln.gate_up_w, &adaln.gate_up_b, 2usize),
        ];
        for (base, silu, w_down, w_up, b_up, slot) in parts {
            gemm_packed_parallel(pool, silu, w_down, &mut low, steps, Epilogue::RoundBf16);
            gemm_packed_parallel(pool, &low, w_up, &mut up, steps, Epilogue::BiasRoundBf16(b_up));
            add_bf16_inplace(&mut up, base);
            for st in 0..steps {
                let row_idx = (st * 24 + layer_idx * 2 + sub_idx) * 3 + slot;
                let dst = &mut table[row_idx * 1280..(row_idx + 1) * 1280];
                let src = &up[st * 1280..(st + 1) * 1280];
                for j in 0..1280 {
                    dst[j] = bf16::from_f32(src[j]).to_bits();
                }
                if slot == 2 {
                    let g_off = (st * 24 + layer_idx * 2 + sub_idx) * 1280;
                    let g_dst = &mut gate_tanh[g_off..g_off + 1280];
                    for j in 0..1280 {
                        g_dst[j] = bf16::from_bits(dst[j]).to_f32().tanh();
                    }
                }
            }
        }
    };

    for l in 0..weights.blocks.len() {
        let (attn_adaln, mlp_adaln) = weights.load_block_adaln_transient(l)?;
        compute_one(&attn_adaln, l, 0);
        compute_one(&mlp_adaln, l, 1);
    }

    Ok(CpuModTable {
        data_bf16: Arc::new(table),
        gate_tanh: Arc::new(gate_tanh),
        steps,
    })
}

/// Reusable scratch buffers for DiT velocity steps (zero per-step allocations!).
struct CpuDitScratch {
    x_cur: Vec<f32>,
    h_norm: Vec<f32>,
    qkvg: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    w13_out: Vec<f32>,
    swiglu_out: Vec<f32>,
    v_out: Vec<f32>,
    shift: Vec<f32>,
    scale: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    vnni_act: VnniActScratch,
}

impl CpuDitScratch {
    fn new(max_rows: usize, t_frames: usize, target_start: usize) -> Self {
        let (rope_cos, rope_sin) = build_dit_rope_table(t_frames, target_start);
        Self {
            x_cur: vec![0.0; max_rows * 1280],
            h_norm: vec![0.0; max_rows * 1280],
            qkvg: vec![0.0; max_rows * 5120],
            q: vec![0.0; max_rows * 1280],
            k: vec![0.0; max_rows * 1280],
            v: vec![0.0; max_rows * 1280],
            gate: vec![0.0; max_rows * 1280],
            attn_out: vec![0.0; max_rows * 1280],
            w13_out: vec![0.0; max_rows * 7360],
            swiglu_out: vec![0.0; max_rows * 3680],
            v_out: vec![0.0; max_rows * 32],
            shift: vec![0.0; 1280],
            scale: vec![0.0; 1280],
            rope_cos,
            rope_sin,
            vnni_act: VnniActScratch::default(),
        }
    }
}

fn build_layer_spans<'a>(
    ctx: &'a CpuEncodedContextKv,
    layer: usize,
    uses_plain_text: bool,
) -> [Option<CpuKvSpan<'a>>; 5] {
    let mut spans: [Option<CpuKvSpan<'a>>; 5] = [None; 5];
    spans[0] = Some(CpuKvSpan {
        k_bf16: &ctx.text.layers[layer].0,
        v_bf16: &ctx.text.layers[layer].1,
        len: ctx.text.len,
    });
    if let Some(sp) = &ctx.speaker {
        spans[1] = Some(CpuKvSpan {
            k_bf16: &sp.layers[layer].0,
            v_bf16: &sp.layers[layer].1,
            len: sp.len,
        });
    }
    if let Some(vo) = &ctx.voice {
        spans[2] = Some(CpuKvSpan {
            k_bf16: &vo.layers[layer].0,
            v_bf16: &vo.layers[layer].1,
            len: vo.len,
        });
    }
    if let Some(st) = &ctx.style {
        spans[3] = Some(CpuKvSpan {
            k_bf16: &st.layers[layer].0,
            v_bf16: &st.layers[layer].1,
            len: st.len,
        });
    }
    if let Some(pr) = &ctx.prefix {
        spans[4] = Some(CpuKvSpan {
            k_bf16: &pr.layers[layer].0,
            v_bf16: &pr.layers[layer].1,
            len: pr.len,
        });
    }
    if uses_plain_text {
        if let Some(pt) = &ctx.plain_text {
            let slot = if ctx.prefix.is_none() {
                4
            } else if ctx.voice.is_none() {
                2
            } else if ctx.style.is_none() {
                3
            } else {
                4
            };
            spans[slot] = Some(CpuKvSpan {
                k_bf16: &pt.layers[layer].0,
                v_bf16: &pt.layers[layer].1,
                len: pt.len,
            });
        }
    }
    spans
}

#[allow(clippy::too_many_arguments)]
fn run_dit_velocity_step_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    ws: &mut CpuDitScratch,
    mod_table: &CpuModTable,
    ctx: &CpuEncodedContextKv,
    x_bf16_single: &[f32],
    step_idx: usize,
    t_frames: usize,
    branches: usize,
    branch_masks: &[u32],
    uses_plain_text: bool,
    out_head_idx: usize,
    mut prof: Option<&mut DitStepProfile>,
) {
    let eps = weights.cfg.norm_eps;
    let total_rows = branches * t_frames;
    if let Some(p) = prof.as_deref_mut() {
        p.steps += 1;
        p.total_rows += total_rows;
    }
    macro_rules! timed {
        ($field:ident, $body:expr) => {{
            if let Some(p) = prof.as_deref_mut() {
                let t0 = Instant::now();
                $body;
                p.$field += t0.elapsed().as_secs_f64() * 1000.0;
            } else {
                $body;
            }
        }};
    }

    // 1. Input projection `[t_frames, 32] -> [t_frames, 1280]`, replicated across `branches`
    timed!(in_proj_ms, {
        gemm_packed_parallel(
            pool,
            x_bf16_single,
            &weights.in_proj_w,
            &mut ws.x_cur[..t_frames * 1280],
            t_frames,
            Epilogue::BiasRoundBf16(&weights.in_proj_b),
        );
        for b in 1..branches {
            ws.x_cur.copy_within(0..t_frames * 1280, b * t_frames * 1280);
        }
    });

    // 2. 12 Diffusion Transformer blocks
    for (layer_idx, block) in weights.blocks.iter().enumerate() {
        let spans = build_layer_spans(ctx, layer_idx, uses_plain_text);

        // Attention sublayer
        mod_table.unpack_row(step_idx, layer_idx, 0, 0, &mut ws.shift);
        mod_table.unpack_row(step_idx, layer_idx, 0, 1, &mut ws.scale);
        let attn_gate_tanh = mod_table.gate_tanh_slice(step_idx, layer_idx, 0);

        if layer_idx == 0 && branches > 1 {
            // Layer 0 input `x_cur` is identical across all CFG branches: compute Q/K/V/Gate ONCE!
            let b_elems = t_frames * 1280;
            if matches!(block.wqkvg, PackedMatrix::VnniG64 { .. }) {
                timed!(adaln_ms, {
                    lowrank_adaln_to_vnni_g64_parallel(
                        pool,
                        &ws.x_cur[..b_elems],
                        &ws.shift,
                        &ws.scale,
                        t_frames,
                        1280,
                        eps,
                        &mut ws.vnni_act,
                    );
                });
                timed!(wqkvg_ms, {
                    gemm_vnni_g64_prequant_parallel(
                        pool,
                        &ws.vnni_act,
                        &block.wqkvg,
                        &mut ws.qkvg[..t_frames * 5120],
                        t_frames,
                        Epilogue::RoundBf16,
                    );
                });
            } else {
                timed!(adaln_ms, {
                    lowrank_adaln_rows_bf16_parallel(
                        pool,
                        &ws.x_cur[..b_elems],
                        &ws.shift,
                        &ws.scale,
                        &mut ws.h_norm[..b_elems],
                        t_frames,
                        1280,
                        eps,
                    );
                });
                timed!(wqkvg_ms, {
                    gemm_packed_parallel(
                        pool,
                        &ws.h_norm[..b_elems],
                        &block.wqkvg,
                        &mut ws.qkvg[..t_frames * 5120],
                        t_frames,
                        Epilogue::RoundBf16,
                    );
                });
            }
            timed!(qk_rope_ms, {
                dit_qk_norm_half_rope_bf16_parallel(
                    pool,
                    &ws.qkvg[..t_frames * 5120],
                    &block.q_norm,
                    &block.k_norm,
                    &mut ws.q[..b_elems],
                    &mut ws.k[..b_elems],
                    &mut ws.v[..b_elems],
                    &mut ws.gate[..b_elems],
                    &ws.rope_cos,
                    &ws.rope_sin,
                    1,
                    t_frames,
                    eps,
                );
                for b in 1..branches {
                    ws.q.copy_within(0..b_elems, b * b_elems);
                    ws.k.copy_within(0..b_elems, b * b_elems);
                    ws.v.copy_within(0..b_elems, b * b_elems);
                    ws.gate.copy_within(0..b_elems, b * b_elems);
                }
            });
        } else {
            if matches!(block.wqkvg, PackedMatrix::VnniG64 { .. }) {
                timed!(adaln_ms, {
                    lowrank_adaln_to_vnni_g64_parallel(
                        pool,
                        &ws.x_cur[..total_rows * 1280],
                        &ws.shift,
                        &ws.scale,
                        total_rows,
                        1280,
                        eps,
                        &mut ws.vnni_act,
                    );
                });
                timed!(wqkvg_ms, {
                    gemm_vnni_g64_prequant_parallel(
                        pool,
                        &ws.vnni_act,
                        &block.wqkvg,
                        &mut ws.qkvg[..total_rows * 5120],
                        total_rows,
                        Epilogue::RoundBf16,
                    );
                });
            } else {
                timed!(adaln_ms, {
                    lowrank_adaln_rows_bf16_parallel(
                        pool,
                        &ws.x_cur[..total_rows * 1280],
                        &ws.shift,
                        &ws.scale,
                        &mut ws.h_norm[..total_rows * 1280],
                        total_rows,
                        1280,
                        eps,
                    );
                });
                timed!(wqkvg_ms, {
                    gemm_packed_parallel(
                        pool,
                        &ws.h_norm[..total_rows * 1280],
                        &block.wqkvg,
                        &mut ws.qkvg[..total_rows * 5120],
                        total_rows,
                        Epilogue::RoundBf16,
                    );
                });
            }
            timed!(qk_rope_ms, {
                dit_qk_norm_half_rope_bf16_parallel(
                    pool,
                    &ws.qkvg[..total_rows * 5120],
                    &block.q_norm,
                    &block.k_norm,
                    &mut ws.q[..total_rows * 1280],
                    &mut ws.k[..total_rows * 1280],
                    &mut ws.v[..total_rows * 1280],
                    &mut ws.gate[..total_rows * 1280],
                    &ws.rope_cos,
                    &ws.rope_sin,
                    branches,
                    t_frames,
                    eps,
                );
            });
        }

        timed!(attn_ms, {
            attention_multi_span_parallel(
                pool,
                &ws.q[..total_rows * 1280],
                &ws.k[..total_rows * 1280],
                &ws.v[..total_rows * 1280],
                &spans,
                Some(branch_masks),
                Some(&ws.gate[..total_rows * 1280]),
                &mut ws.attn_out[..total_rows * 1280],
                branches,
                20,
                t_frames,
                0,
            );
        });
        timed!(wo_ms, {
            gemm_packed_with_scratch_parallel(
                pool,
                &ws.attn_out[..total_rows * 1280],
                &block.wo,
                &mut ws.x_cur[..total_rows * 1280],
                total_rows,
                Epilogue::GatedResidualBf16 {
                    gate_tanh: attn_gate_tanh,
                },
                &mut ws.vnni_act,
            );
        });

        // MLP sublayer
        mod_table.unpack_row(step_idx, layer_idx, 1, 0, &mut ws.shift);
        mod_table.unpack_row(step_idx, layer_idx, 1, 1, &mut ws.scale);
        let mlp_gate_tanh = mod_table.gate_tanh_slice(step_idx, layer_idx, 1);

        if matches!(block.w13, PackedMatrix::VnniG64 { .. }) {
            timed!(adaln_ms, {
                lowrank_adaln_to_vnni_g64_parallel(
                    pool,
                    &ws.x_cur[..total_rows * 1280],
                    &ws.shift,
                    &ws.scale,
                    total_rows,
                    1280,
                    eps,
                    &mut ws.vnni_act,
                );
            });
            timed!(w13_ms, {
                gemm_vnni_g64_prequant_parallel(
                    pool,
                    &ws.vnni_act,
                    &block.w13,
                    &mut ws.w13_out[..total_rows * 7360],
                    total_rows,
                    Epilogue::RoundBf16,
                );
            });
        } else {
            timed!(adaln_ms, {
                lowrank_adaln_rows_bf16_parallel(
                    pool,
                    &ws.x_cur[..total_rows * 1280],
                    &ws.shift,
                    &ws.scale,
                    &mut ws.h_norm[..total_rows * 1280],
                    total_rows,
                    1280,
                    eps,
                );
            });
            timed!(w13_ms, {
                gemm_packed_parallel(
                    pool,
                    &ws.h_norm[..total_rows * 1280],
                    &block.w13,
                    &mut ws.w13_out[..total_rows * 7360],
                    total_rows,
                    Epilogue::RoundBf16,
                );
            });
        }
        if matches!(block.w2, PackedMatrix::VnniG64 { .. }) {
            timed!(swiglu_ms, {
                swiglu_to_vnni_g64_parallel(
                    pool,
                    &ws.w13_out[..total_rows * 7360],
                    total_rows,
                    3680,
                    &mut ws.vnni_act,
                );
            });
            timed!(w2_ms, {
                gemm_vnni_g64_prequant_parallel(
                    pool,
                    &ws.vnni_act,
                    &block.w2,
                    &mut ws.x_cur[..total_rows * 1280],
                    total_rows,
                    Epilogue::GatedResidualBf16 {
                        gate_tanh: mlp_gate_tanh,
                    },
                );
            });
        } else {
            timed!(swiglu_ms, {
                swiglu_merged_bf16_parallel(
                    pool,
                    &ws.w13_out[..total_rows * 7360],
                    &mut ws.swiglu_out[..total_rows * 3680],
                    total_rows,
                    3680,
                );
            });
            timed!(w2_ms, {
                gemm_packed_parallel(
                    pool,
                    &ws.swiglu_out[..total_rows * 3680],
                    &block.w2,
                    &mut ws.x_cur[..total_rows * 1280],
                    total_rows,
                    Epilogue::GatedResidualBf16 {
                        gate_tanh: mlp_gate_tanh,
                    },
                );
            });
        }
    }

    // 3. Final out_norm -> single-head out_proj `[total_rows, 32]` FP32 + bias
    timed!(out_proj_ms, {
        rmsnorm_rows_bf16_parallel(
            pool,
            &ws.x_cur[..total_rows * 1280],
            Some(&weights.out_norm),
            &mut ws.h_norm[..total_rows * 1280],
            total_rows,
            1280,
            eps,
        );
        let (out_w, out_b) = &weights.out_proj_heads[out_head_idx];
        gemm_packed_parallel(
            pool,
            &ws.h_norm[..total_rows * 1280],
            out_w,
            &mut ws.v_out[..total_rows * 32],
            total_rows,
            Epilogue::Bias(out_b),
        );
    });
}

/// DeNA 4-step Parallel Decoding Distillation (PDD4) on CPU — 4 steps × 1 branch × single-head slice.
/// Optionally captures step-0 velocity `v0_out` for golden verification.
pub fn sample_pdd4_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    mod_cache: &mut CpuModTableCache,
    ctx: &CpuEncodedContextKv,
    init_noise_f32: &[f32],
    frames: usize,
    steps: usize,
    mut v0_out: Option<&mut Vec<f32>>,
) -> Result<Vec<f32>> {
    let n_elems = frames * 32;
    let times = build_pdd_schedule(steps)?;
    let mod_table =
        mod_cache.get_or_build(pool, weights, 1, steps, "pdd", 0.0, &times[..steps], None)?;

    let mut mask = 1u32;
    if ctx.speaker.is_some() {
        mask |= 1 << 1;
    }
    if ctx.voice.is_some() {
        mask |= 1 << 2;
    }
    if ctx.style.is_some() {
        mask |= 1 << 3;
    }
    if ctx.prefix.is_some() {
        mask |= 1 << 4;
    }
    let masks = [mask];

    let mut ws = CpuDitScratch::new(frames, frames, ctx.target_start);
    let mut x_f32 = init_noise_f32.to_vec();
    let mut x_bf16: Vec<f32> = x_f32.iter().map(|&v| round_bf16(v)).collect();

    let mut prof = cpu_profile_enabled().then(DitStepProfile::default);
    for i in 0..steps {
        run_dit_velocity_step_cpu(
            pool,
            weights,
            &mut ws,
            &mod_table,
            ctx,
            &x_bf16,
            i,
            frames,
            1,
            &masks,
            false,
            i,
            prof.as_mut(),
        );
        if i == 0 {
            if let Some(v0) = v0_out.as_deref_mut() {
                *v0 = ws.v_out[..n_elems].iter().map(|&v| round_bf16(v)).collect();
            }
        }
        let dt = times[i + 1] - times[i];
        for k in 0..n_elems {
            let v_bf = round_bf16(ws.v_out[k]);
            x_f32[k] += dt * v_bf;
            x_bf16[k] = round_bf16(x_f32[k]);
        }
    }
    if let Some(p) = &prof {
        p.print_report("PDD");
    }

    Ok(x_bf16)
}

/// Build decreasing MeanFlow time grid `1.0 -> 0.0` (delegates to shared `iro_model::build_meanflow_schedule`).
pub fn build_meanflow_schedule(steps: usize, spec: &str) -> Result<Vec<f32>> {
    iro_model::build_meanflow_schedule(steps, spec)
}

/// Official Aratako MeanFlow few-step sampler (`sample_euler_meanflow`, default 4 NFE, zero CFG).
/// Supports arbitrary non-uniform schedules `(t_i, delta_t = t_i - t_{i+1})` via `mf_schedule`.
#[allow(clippy::too_many_arguments)]
pub fn sample_meanflow_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    mod_cache: &mut CpuModTableCache,
    ctx: &CpuEncodedContextKv,
    init_noise_f32: &[f32],
    frames: usize,
    steps: usize,
    mf_schedule: &str,
) -> Result<Vec<f32>> {
    anyhow::ensure!(steps > 0, "MeanFlow num_steps must be positive");
    anyhow::ensure!(
        weights.delta_cond.is_some(),
        "MeanFlow sampler requires delta_cond_module weights"
    );
    let n_elems = frames * 32;
    let times = build_meanflow_schedule(steps, mf_schedule)?;
    let eff_steps = times.len() - 1;
    let deltas: Vec<f32> = (0..eff_steps).map(|i| times[i] - times[i + 1]).collect();
    let mod_table = mod_cache.get_or_build(
        pool,
        weights,
        2,
        eff_steps,
        mf_schedule,
        0.0,
        &times[..eff_steps],
        Some(&deltas),
    )?;

    let mut mask = 1u32;
    if ctx.speaker.is_some() {
        mask |= 1 << 1;
    }
    if ctx.style.is_some() {
        mask |= 1 << 3;
    }
    if ctx.prefix.is_some() {
        mask |= 1 << 4;
    }
    let masks = [mask];

    let mut ws = CpuDitScratch::new(frames, frames, ctx.target_start);
    let mut x_f32 = init_noise_f32.to_vec();
    let mut x_bf16: Vec<f32> = x_f32.iter().map(|&v| round_bf16(v)).collect();
    let mut prof = cpu_profile_enabled().then(DitStepProfile::default);

    for i in 0..eff_steps {
        run_dit_velocity_step_cpu(
            pool,
            weights,
            &mut ws,
            &mod_table,
            ctx,
            &x_bf16,
            i,
            frames,
            1,
            &masks,
            false,
            0,
            prof.as_mut(),
        );
        let dt = times[i + 1] - times[i];
        for k in 0..n_elems {
            let v_bf = round_bf16(ws.v_out[k]);
            x_f32[k] += dt * v_bf;
            x_bf16[k] = round_bf16(x_f32[k]);
        }
    }
    if let Some(p) = &prof {
        p.print_report(&format!("MeanFlow({eff_steps},{mf_schedule})"));
    }

    Ok(x_bf16)
}

pub struct CpuRfOptions {
    pub num_steps: usize,
    pub guidance: CfgGuidance,
    pub alternating: bool,
    /// Per-condition interleaved residual CFG cache (`Some(warmup_steps)`, e.g. `Some(3)`):
    /// runs full CFG for the first `warmup_steps`, then refreshes ONE drop branch per step
    /// in round-robin while ALWAYS applying ALL active conditions' residuals (`v_full + Σ s_j d_j`).
    pub interleaved_cache_warmup: Option<usize>,
    pub schedule_mode: String,
    pub sway_coeff: f32,
    pub rf_solver: String,
    pub cfg_zero_star: bool,
    pub cfg_zero_init: bool,
    pub apg_eta: Option<f32>,
    pub apg_norm_threshold: Option<f32>,
    pub cfg_cache_stride: usize,
    pub cfg_cache_taylor: bool,
    pub rescale_k: Option<f32>,
    pub rescale_sigma: Option<f32>,
    pub speaker_kv_scale: Option<f32>,
    pub speaker_kv_min_t: Option<f32>,
    pub speaker_kv_max_layers: Option<usize>,
}

struct StepBranchPlan {
    branch_masks: Vec<u32>,
    branch_coefs: Vec<f32>,
    /// True for the specific drop branch (if any) that uses `plain_text` tag-dropout slot.
    branch_is_plain: Vec<bool>,
    uses_plain_text: bool,
}

fn build_rf_step_plan(
    g: &CfgGuidance,
    t: f32,
    step_idx: usize,
    alternating: bool,
    has_speaker: bool,
    has_voice: bool,
    has_style: bool,
    has_prefix: bool,
    has_plain_text: bool,
) -> StepBranchPlan {
    let mut full_mask = 1u32;
    if has_speaker {
        full_mask |= 1 << 1;
    }
    if has_voice {
        full_mask |= 1 << 2;
    }
    if has_style {
        full_mask |= 1 << 3;
    }
    if has_prefix {
        full_mask |= 1 << 4;
    }
    if t > g.max_t {
        return StepBranchPlan {
            branch_masks: vec![full_mask],
            branch_coefs: vec![1.0],
            branch_is_plain: vec![false],
            uses_plain_text: false,
        };
    }

    let mut drops: Vec<(usize, f32)> = Vec::new();
    let txt_s = if t >= g.min_t { g.scale_text.max(0.0) } else { 0.0 };
    if txt_s > 0.0 {
        drops.push((0, txt_s));
    }
    if has_speaker && g.scale_speaker > 0.0 && t >= g.min_t {
        drops.push((1, g.scale_speaker));
    }
    if has_voice && g.scale_voice > 0.0 && t >= g.min_t_voice {
        drops.push((2, g.scale_voice));
    }
    if has_style && g.scale_style > 0.0 && t >= g.min_t_style {
        drops.push((3, g.scale_style));
    }
    if has_plain_text {
        let tag_s = if t >= g.tag_start() { g.scale_tag } else { 0.0 };
        if (tag_s - txt_s).abs() > 1e-7 {
            drops.push((5, tag_s - txt_s));
        }
    }

    if alternating && !drops.is_empty() {
        let choices: Vec<usize> = (0..4)
            .filter(|&i| drops.iter().any(|&(j, _)| j == i || (i == 0 && j == 5)))
            .collect();
        let pick = choices[step_idx % choices.len()];
        drops.retain(|&(j, _)| j == pick || (pick == 0 && j == 5));
    }
    if drops.is_empty() {
        return StepBranchPlan {
            branch_masks: vec![full_mask],
            branch_coefs: vec![1.0],
            branch_is_plain: vec![false],
            uses_plain_text: false,
        };
    }

    let uses_plain_text = drops.iter().any(|&(k, _)| k == 5);
    let plain_slot: u32 = if !has_prefix {
        4
    } else if !has_voice {
        2
    } else if !has_style {
        3
    } else {
        4
    };

    let mut masks = Vec::with_capacity(1 + drops.len());
    let mut coefs = Vec::with_capacity(1 + drops.len());
    let mut is_plain = Vec::with_capacity(1 + drops.len());
    let mut full_coef = 1.0f32;
    masks.push(full_mask);
    coefs.push(0.0);
    is_plain.push(false);

    for (kind, s) in drops {
        full_coef += s;
        let m = match kind {
            0 => full_mask & !(1 << 0),
            1 => full_mask & !(1 << 1),
            2 => full_mask & !(1 << 2),
            3 => full_mask & !(1 << 3),
            5 => (full_mask & !(1 << 0)) | (1 << plain_slot),
            _ => full_mask,
        };
        masks.push(m);
        coefs.push(-s);
        is_plain.push(kind == 5);
    }
    coefs[0] = full_coef;

    StepBranchPlan {
        branch_masks: masks,
        branch_coefs: coefs,
        branch_is_plain: is_plain,
        uses_plain_text,
    }
}

/// Full Rectified Flow sampler (RF 24 / 40 steps, Linear or Sway schedule) on CPU.
pub fn sample_rf_cpu(
    pool: &CpuPool,
    weights: &CpuModelWeights,
    mod_cache: &mut CpuModTableCache,
    ctx: &CpuEncodedContextKv,
    init_noise_f32: &[f32],
    frames: usize,
    opts: &CpuRfOptions,
) -> Result<Vec<f32>> {
    let steps = opts.num_steps;
    let n_elems = frames * 32;
    anyhow::ensure!(
        !(ctx.plain_text.is_some()
            && ctx.prefix.is_some()
            && ctx.voice.is_some()
            && ctx.style.is_some()),
        "all 5 context KV slots are occupied; tag-dropout plain_text requires a free slot"
    );

    let times = build_rf_schedule(steps, &opts.schedule_mode, opts.sway_coeff)?;
    let mod_table = mod_cache.get_or_build(
        pool,
        weights,
        0,
        steps,
        &opts.schedule_mode,
        opts.sway_coeff,
        &times[..steps],
        None,
    )?;

    let mut plans = Vec::with_capacity(steps);
    let mut max_branches = 1usize;
    for i in 0..steps {
        let plan = build_rf_step_plan(
            &opts.guidance,
            times[i],
            i,
            opts.alternating,
            ctx.speaker.is_some(),
            ctx.voice.is_some(),
            ctx.style.is_some(),
            ctx.prefix.is_some(),
            ctx.plain_text.is_some(),
        );
        max_branches = max_branches.max(plan.branch_masks.len());
        plans.push(plan);
    }

    // Optional speaker KV scaling on a private request copy (never mutates LRU cache!)
    let mut spk_scaled = false;
    let scaled_spk: Option<CpuSourceKv> = if let (Some(scale), Some(spk)) =
        (opts.speaker_kv_scale, &ctx.speaker)
    {
        if (scale - 1.0).abs() > 1e-6 {
            let max_l = opts.speaker_kv_max_layers.unwrap_or(12).min(12);
            let mut new_layers = Vec::with_capacity(12);
            for (l, (k, v)) in spk.layers.iter().enumerate() {
                if l < max_l {
                    let ks: Vec<u16> = k
                        .iter()
                        .map(|&b| bf16::from_f32(bf16::from_bits(b).to_f32() * scale).to_bits())
                        .collect();
                    let vs: Vec<u16> = v
                        .iter()
                        .map(|&b| bf16::from_f32(bf16::from_bits(b).to_f32() * scale).to_bits())
                        .collect();
                    new_layers.push((ks, vs));
                } else {
                    new_layers.push((k.clone(), v.clone()));
                }
            }
            spk_scaled = true;
            Some(CpuSourceKv {
                len: spk.len,
                layers: Arc::new(new_layers),
            })
        } else {
            None
        }
    } else {
        None
    };

    let mut eff_ctx = CpuEncodedContextKv {
        text: ctx.text.clone(),
        speaker: scaled_spk.or_else(|| ctx.speaker.clone()),
        voice: ctx.voice.clone(),
        style: ctx.style.clone(),
        prefix: ctx.prefix.clone(),
        plain_text: ctx.plain_text.clone(),
        target_start: ctx.target_start,
    };

    let rk = opts.rescale_k.unwrap_or(0.0);
    let rs = opts.rescale_sigma.unwrap_or(1.0);
    let use_ab2_mode = opts.rf_solver.eq_ignore_ascii_case("ab2");
    let use_interleaved = opts.interleaved_cache_warmup.is_some();
    let interleaved_warmup = opts.interleaved_cache_warmup.unwrap_or(3);
    let cache_stride = opts.cfg_cache_stride.max(1);
    let use_cfg_cache = cache_stride > 1 && !use_interleaved;
    let use_custom_cfg = opts.cfg_zero_star || opts.apg_eta.is_some() || use_cfg_cache || use_interleaved;
    let mut ws = CpuDitScratch::new(max_branches * frames, frames, ctx.target_start);
    let mut x_f32 = init_noise_f32.to_vec();
    let mut x_bf16: Vec<f32> = x_f32.iter().map(|&v| round_bf16(v)).collect();
    let mut cur_vel = if use_ab2_mode || use_custom_cfg {
        vec![0.0f32; n_elems]
    } else {
        Vec::new()
    };
    let mut prev_vel = if use_ab2_mode {
        vec![0.0f32; n_elems]
    } else {
        Vec::new()
    };
    let mut prev_dt = 0.0f32;
    let mut prev_branches = 0usize;

    // Whole-delta CFG-Cache / TaylorSeer state (protected by warmup_steps = 4 so early alignment never drifts!).
    let mut cache_masks: Vec<u32> = Vec::new();
    let mut cache_delta_cur: Vec<f32> = if use_cfg_cache { vec![0.0f32; n_elems] } else { Vec::new() };
    let mut cache_delta_prev: Vec<f32> = if use_cfg_cache && opts.cfg_cache_taylor {
        vec![0.0f32; n_elems]
    } else {
        Vec::new()
    };
    let mut cache_t_cur = 0.0f32;
    let mut cache_t_prev = 0.0f32;
    let mut cache_has_prev = false;
    let mut cache_age = 0usize;

    // Per-condition Interleaved Residual CFG Cache:
    // caches `d_j = v_full - alpha_j * v_drop_j` independently per `(drop_mask, is_plain)` so every step
    // applies FULL guidance across all active conditions while refreshing only 1 drop branch per step!
    struct CondResidualEntry {
        cur: Vec<f32>,
        prev: Vec<f32>,
        t_cur: f32,
        t_prev: f32,
        has_prev: bool,
    }
    let mut cond_cache: HashMap<(u32, bool), CondResidualEntry> = HashMap::new();
    let cfg_zero_init = opts.cfg_zero_star
        && (opts.cfg_zero_init
            || std::env::var("IRO_CFG_ZERO_INIT").is_ok_and(|v| v != "0" && !v.is_empty()));
    let mut prof = cpu_profile_enabled().then(DitStepProfile::default);

    for i in 0..steps {
        if cfg_zero_init && i == 0 {
            // Fan et al. CFG-Zero* Zero-Init: v_0 = 0 at pure-noise boundary t ~ 1.0 (skips step-0 DiT eval!).
            if use_ab2_mode {
                prev_branches = 0;
            }
            continue;
        }
        let plan = &plans[i];
        let b = plan.branch_masks.len();
        let t = times[i];
        let dt = times[i + 1] - t;
        let u = 1.0 - t;

        // Per-condition Interleaved Residual CFG Cache path (runs 2 branches instead of 3+ after warmup!)
        let can_interleave = use_interleaved
            && i >= interleaved_warmup
            && b >= 3
            && (1..b).all(|br| cond_cache.contains_key(&(plan.branch_masks[br], plan.branch_is_plain[br])));

        // Whole-delta Stride-K CFG Cache path (never skips early alignment steps `i < 4`!)
        let can_reuse_cfg = use_cfg_cache
            && i >= 4
            && b > 1
            && cache_masks == plan.branch_masks
            && cache_age > 0
            && cache_age < cache_stride;

        if can_interleave {
            let num_drops = b - 1;
            let refresh_br = 1 + ((i - interleaved_warmup) % num_drops);
            let pair_masks = [plan.branch_masks[0], plan.branch_masks[refresh_br]];
            let pair_plain = plan.branch_is_plain[refresh_br];
            run_dit_velocity_step_cpu(
                pool,
                weights,
                &mut ws,
                &mod_table,
                &eff_ctx,
                &x_bf16,
                i,
                frames,
                2,
                &pair_masks,
                pair_plain,
                0,
                prof.as_mut(),
            );
            let v_full = &ws.v_out[..n_elems];
            let v_drop_ref = &ws.v_out[n_elems..2 * n_elems];
            let alpha_ref = if opts.cfg_zero_star {
                let mut dot = 0.0f64;
                let mut n2 = 0.0f64;
                for idx in 0..n_elems {
                    let vc = v_full[idx] as f64;
                    let vu = v_drop_ref[idx] as f64;
                    dot += vc * vu;
                    n2 += vu * vu;
                }
                ((dot / (n2 + 1e-8)) as f32).clamp(0.0, 2.0)
            } else {
                1.0f32
            };
            let ref_key = (plan.branch_masks[refresh_br], pair_plain);
            if let Some(entry) = cond_cache.get_mut(&ref_key) {
                if opts.cfg_cache_taylor {
                    if entry.prev.len() != n_elems {
                        entry.prev.resize(n_elems, 0.0);
                    }
                    entry.prev.copy_from_slice(&entry.cur);
                    entry.t_prev = entry.t_cur;
                    entry.has_prev = true;
                }
                for idx in 0..n_elems {
                    entry.cur[idx] = v_full[idx] - alpha_ref * v_drop_ref[idx];
                }
                entry.t_cur = t;
            }
            // Assemble FULL guidance: v = v_full + Σ s_j * d_hat_j
            cur_vel.copy_from_slice(v_full);
            for br in 1..b {
                let s_j = -plan.branch_coefs[br];
                let key = (plan.branch_masks[br], plan.branch_is_plain[br]);
                let entry = &cond_cache[&key];
                if br != refresh_br
                    && opts.cfg_cache_taylor
                    && entry.has_prev
                    && (entry.t_cur - entry.t_prev).abs() > 1e-6
                {
                    // Damped 1st-order extrapolation on true Δt (damping 0.5 prevents overshoot!)
                    let ratio = (0.5 * (t - entry.t_cur) / (entry.t_cur - entry.t_prev)).clamp(-0.75, 0.75);
                    for idx in 0..n_elems {
                        let d_hat = entry.cur[idx] + ratio * (entry.cur[idx] - entry.prev[idx]);
                        cur_vel[idx] += s_j * d_hat;
                    }
                } else {
                    for idx in 0..n_elems {
                        cur_vel[idx] += s_j * entry.cur[idx];
                    }
                }
            }
        } else if can_reuse_cfg {
            // Only evaluate full conditioned branch (1 branch instead of 3-4)!
            run_dit_velocity_step_cpu(
                pool,
                weights,
                &mut ws,
                &mod_table,
                &eff_ctx,
                &x_bf16,
                i,
                frames,
                1,
                &plan.branch_masks[..1],
                false,
                0,
                prof.as_mut(),
            );
            let v_full = &ws.v_out[..n_elems];
            if opts.cfg_cache_taylor && cache_has_prev && (cache_t_cur - cache_t_prev).abs() > 1e-6 {
                let ratio = (0.5 * (t - cache_t_cur) / (cache_t_cur - cache_t_prev)).clamp(-0.75, 0.75);
                for idx in 0..n_elems {
                    let d_extrap = cache_delta_cur[idx] + ratio * (cache_delta_cur[idx] - cache_delta_prev[idx]);
                    cur_vel[idx] = v_full[idx] + d_extrap;
                }
            } else {
                for idx in 0..n_elems {
                    cur_vel[idx] = v_full[idx] + cache_delta_cur[idx];
                }
            }
            cache_age += 1;
        } else {
            run_dit_velocity_step_cpu(
                pool,
                weights,
                &mut ws,
                &mod_table,
                &eff_ctx,
                &x_bf16,
                i,
                frames,
                b,
                &plan.branch_masks,
                plan.uses_plain_text,
                0,
                prof.as_mut(),
            );
        }

        if !use_ab2_mode && !use_custom_cfg {
            // Fast exact default path (bit-identical to reference Euler CFG).
            for idx in 0..n_elems {
                let mut vel = 0.0f32;
                for br in 0..b {
                    vel = plan.branch_coefs[br].mul_add(ws.v_out[br * n_elems + idx], vel);
                }
                if rk > 0.0 && t < 1.0 {
                    let ss = u * u * rs * rs;
                    let ratio = if ss == 0.0 {
                        1.0
                    } else {
                        (ss + t * t) / (ss / rk + t * t)
                    };
                    vel = (ratio * (u * vel + x_f32[idx]) - x_f32[idx]) / u;
                }
                x_f32[idx] += dt * vel;
                x_bf16[idx] = round_bf16(x_f32[idx]);
            }
        } else {
            if !can_reuse_cfg && !can_interleave {
                // Zero-NFE guided velocity assembly with optional CFG-Zero* & APG.
                let v_full = &ws.v_out[..n_elems];
                cur_vel.copy_from_slice(v_full);
                if b > 1 {
                    let v_full_norm2: f64 = if opts.apg_eta.is_some() {
                        v_full.iter().map(|&v| (v as f64) * (v as f64)).sum()
                    } else {
                        0.0
                    };
                    for br in 1..b {
                        let s_j = -plan.branch_coefs[br];
                        let v_drop = &ws.v_out[br * n_elems..(br + 1) * n_elems];
                        let alpha = if opts.cfg_zero_star {
                            let mut dot = 0.0f64;
                            let mut n2 = 0.0f64;
                            for idx in 0..n_elems {
                                let vc = v_full[idx] as f64;
                                let vu = v_drop[idx] as f64;
                                dot += vc * vu;
                                n2 += vu * vu;
                            }
                            ((dot / (n2 + 1e-8)) as f32).clamp(0.0, 2.0)
                        } else {
                            1.0f32
                        };

                        if use_interleaved {
                            let key = (plan.branch_masks[br], plan.branch_is_plain[br]);
                            let entry = cond_cache.entry(key).or_insert_with(|| CondResidualEntry {
                                cur: vec![0.0; n_elems],
                                prev: Vec::new(),
                                t_cur: t,
                                t_prev: t,
                                has_prev: false,
                            });
                            if opts.cfg_cache_taylor && (entry.t_cur - t).abs() > 1e-6 {
                                if entry.prev.len() != n_elems {
                                    entry.prev.resize(n_elems, 0.0);
                                }
                                entry.prev.copy_from_slice(&entry.cur);
                                entry.t_prev = entry.t_cur;
                                entry.has_prev = true;
                            }
                            for idx in 0..n_elems {
                                entry.cur[idx] = v_full[idx] - alpha * v_drop[idx];
                            }
                            entry.t_cur = t;
                        }

                        if let Some(eta) = opts.apg_eta {
                            let mut proj_dot = 0.0f64;
                            for idx in 0..n_elems {
                                let d = (v_full[idx] - alpha * v_drop[idx]) as f64;
                                proj_dot += d * (v_full[idx] as f64);
                            }
                            let par_coeff =
                                ((eta as f64 - 1.0) * proj_dot / (v_full_norm2 + 1e-8)) as f32;
                            let scale_norm = if let Some(r_thr) = opts.apg_norm_threshold {
                                let mut d_n2 = 0.0f64;
                                for idx in 0..n_elems {
                                    let d =
                                        (v_full[idx] - alpha * v_drop[idx]) + par_coeff * v_full[idx];
                                    d_n2 += (d as f64) * (d as f64);
                                }
                                let norm = d_n2.sqrt() as f32;
                                if norm > r_thr && norm > 1e-8 {
                                    r_thr / norm
                                } else {
                                    1.0
                                }
                            } else {
                                1.0
                            };
                            let eff_s = s_j * scale_norm;
                            for idx in 0..n_elems {
                                let d =
                                    (v_full[idx] - alpha * v_drop[idx]) + par_coeff * v_full[idx];
                                cur_vel[idx] += eff_s * d;
                            }
                        } else {
                            for idx in 0..n_elems {
                                cur_vel[idx] += s_j * (v_full[idx] - alpha * v_drop[idx]);
                            }
                        }
                    }
                    if use_cfg_cache {
                        let same_regime = cache_masks == plan.branch_masks;
                        if opts.cfg_cache_taylor && same_regime && cache_age > 0 {
                            cache_delta_prev.copy_from_slice(&cache_delta_cur);
                            cache_t_prev = cache_t_cur;
                            cache_has_prev = true;
                        } else {
                            cache_has_prev = false;
                        }
                        for idx in 0..n_elems {
                            cache_delta_cur[idx] = cur_vel[idx] - v_full[idx];
                        }
                        cache_masks.clone_from(&plan.branch_masks);
                        cache_t_cur = t;
                        cache_age = 1;
                    }
                } else if use_cfg_cache {
                    cache_masks.clear();
                    cache_age = 0;
                    cache_has_prev = false;
                }
            }
            if rk > 0.0 && t < 1.0 {
                let ss = u * u * rs * rs;
                let ratio = if ss == 0.0 {
                    1.0
                } else {
                    (ss + t * t) / (ss / rk + t * t)
                };
                for idx in 0..n_elems {
                    cur_vel[idx] = (ratio * (u * cur_vel[idx] + x_f32[idx]) - x_f32[idx]) / u;
                }
            }

            // Variable-step Adams-Bashforth 2nd order (resets cleanly to Euler on step 0,
            // across CFG guidance branch-count changes, or on large >2x step jumps).
            let step_ratio = if prev_dt != 0.0 { dt / prev_dt } else { 0.0 };
            let do_ab2 = use_ab2_mode
                && i > 0
                && b == prev_branches
                && step_ratio > 0.0
                && step_ratio <= 2.0;
            if do_ab2 {
                let c_cur = 1.0 + 0.5 * step_ratio;
                let c_prev = -0.5 * step_ratio;
                for idx in 0..n_elems {
                    let v_eff = c_cur.mul_add(cur_vel[idx], c_prev * prev_vel[idx]);
                    x_f32[idx] += dt * v_eff;
                    x_bf16[idx] = round_bf16(x_f32[idx]);
                }
            } else {
                for idx in 0..n_elems {
                    x_f32[idx] += dt * cur_vel[idx];
                    x_bf16[idx] = round_bf16(x_f32[idx]);
                }
            }
            if use_ab2_mode {
                prev_vel.copy_from_slice(&cur_vel);
                prev_dt = dt;
                prev_branches = b;
            }
        }

        if spk_scaled {
            if let Some(min_t) = opts.speaker_kv_min_t {
                if times[i + 1] < min_t && times[i] >= min_t {
                    eff_ctx.speaker = ctx.speaker.clone();
                    spk_scaled = false;
                }
            }
        }
    }
    if let Some(p) = &prof {
        p.print_report(&format!("RF({steps},{})", opts.schedule_mode));
    }

    Ok(x_f32)
}
