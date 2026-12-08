//! Pure-Rust HunYuanDenseV1 (Hy-MT3-1.8B / Hy-MT2-1.8B / HY-MT1.5-1.8B) inference engine.
//!
//! Supports official BF16 safetensors as well as offline-quantized Q8K128 (INT8) and Q4K128 (INT4)
//! `.himg` bundles, with KV-cached single-request streaming (for Umeko LLM Provider) and true
//! batched decode (for high-throughput bulk translation).

use crate::format::{HimgFile, QuantMatrixView, StreamingHimgWriter, TensorDType};
use crate::rng::Rng;
use crate::simd::{
    ActQuantBuf, axpy_f32, dot_f32, linear, pack_emb_q8, pack_q4k128, pack_q8k128,
    rms_norm_inplace, silu,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

pub const MODEL_FAMILY: &str = "Hy-MT3-1.8B";
pub const HIDDEN_SIZE: usize = 2048;
pub const INTERMEDIATE_SIZE: usize = 6144;
pub const NUM_LAYERS: usize = 32;
pub const Q_HEADS: usize = 16;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = Q_HEADS * HEAD_DIM; // 2048
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 512
pub const QKV_DIM: usize = Q_DIM + 2 * KV_DIM; // 3072
pub const VOCAB_SIZE: usize = 120_818;
pub const RMS_EPS: f32 = 1e-5;
pub const DEFAULT_ROPE_THETA: f64 = 10_000.0;
pub const DEFAULT_ROPE_ALPHA: f64 = 1_000.0;
pub const BOS_TOKEN_ID: u32 = 120_000;
pub const EOS_TOKEN_ID: u32 = 120_020;
pub const PAD_TOKEN_ID: u32 = 120_002;

pub const Q8_FORMAT: &str = "hunyuan-mt-1.8b-q8k128";
pub const Q4_FORMAT: &str = "hunyuan-mt-1.8b-q4k128";

const EMBED_TENSOR: &str = "embed_tokens.weight";
const LM_HEAD_TENSOR: &str = "lm_head.weight";
const FINAL_NORM_TENSOR: &str = "norm.weight";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtQuantMode {
    Int8,
    Int4,
}

impl MtQuantMode {
    pub fn format_tag(self) -> &'static str {
        match self {
            Self::Int8 => Q8_FORMAT,
            Self::Int4 => Q4_FORMAT,
        }
    }

    pub fn linear_dtype(self) -> TensorDType {
        match self {
            Self::Int8 => TensorDType::Q8K128,
            Self::Int4 => TensorDType::Q4K128,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RopeScalingConfig {
    #[serde(rename = "type")]
    rope_type: Option<String>,
    alpha: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct MtConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default)]
    rope_scaling: Option<RopeScalingConfig>,
    #[serde(default)]
    use_qk_norm: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    #[serde(default = "default_bos")]
    bos_token_id: u32,
    #[serde(default = "default_eos")]
    eos_token_id: u32,
}

fn default_head_dim() -> usize {
    HEAD_DIM
}
fn default_rope_theta() -> f64 {
    DEFAULT_ROPE_THETA
}
fn default_true() -> bool {
    true
}
fn default_bos() -> u32 {
    BOS_TOKEN_ID
}
fn default_eos() -> u32 {
    EOS_TOKEN_ID
}

impl MtConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == "hunyuan_v1_dense"
                && self.hidden_size == HIDDEN_SIZE
                && self.intermediate_size == INTERMEDIATE_SIZE
                && self.num_hidden_layers == NUM_LAYERS
                && self.num_attention_heads == Q_HEADS
                && self.num_key_value_heads == KV_HEADS
                && self.head_dim == HEAD_DIM
                && self.vocab_size == VOCAB_SIZE
                && self.use_qk_norm
                && !self.attention_bias
                && self.tie_word_embeddings,
            "config.json does not describe a supported HunYuanDenseV1 1.8B translation checkpoint"
        );
        Ok(())
    }

    fn rope_base(&self) -> f64 {
        let alpha = self
            .rope_scaling
            .as_ref()
            .filter(|r| {
                matches!(
                    r.rope_type.as_deref(),
                    Some("dynamic") | Some("ntk_alpha") | None
                )
            })
            .and_then(|r| r.alpha);
        match alpha {
            Some(a) if a > 0.0 => {
                let dim = self.head_dim as f64;
                self.rope_theta * a.powf(dim / (dim - 2.0))
            }
            _ => self.rope_theta,
        }
    }
}

#[derive(Deserialize)]
struct WeightIndex {
    weight_map: BTreeMap<String, String>,
}

/// Memory-mapped official Hugging Face BF16 checkpoint (single `model.safetensors` or sharded).
pub struct MtBf16Weights {
    config: MtConfig,
    single_mmap: Option<Mmap>,
    index: Option<WeightIndex>,
    shards: BTreeMap<String, Mmap>,
}

impl MtBf16Weights {
    pub fn open(directory: &Path) -> Result<Self> {
        let config: MtConfig = read_json(&directory.join("config.json"))?;
        config.validate()?;

        let single_path = directory.join("model.safetensors");
        if single_path.is_file() {
            let file = File::open(&single_path)
                .with_context(|| format!("Opening {}", single_path.display()))?;
            // SAFETY: checkpoint file is immutable for the lifetime of the model.
            let mmap = unsafe { Mmap::map(&file)? };
            return Ok(Self {
                config,
                single_mmap: Some(mmap),
                index: None,
                shards: BTreeMap::new(),
            });
        }

        let index: WeightIndex = read_json(&directory.join("model.safetensors.index.json"))?;
        let mut shards = BTreeMap::new();
        for filename in index.weight_map.values() {
            if shards.contains_key(filename) {
                continue;
            }
            let path = Path::new(filename);
            ensure!(
                path.file_name().and_then(|x| x.to_str()) == Some(filename)
                    && path.extension().and_then(|x| x.to_str()) == Some("safetensors"),
                "Invalid shard filename in weight index"
            );
            let shard = directory.join(path);
            let file =
                File::open(&shard).with_context(|| format!("Opening {}", shard.display()))?;
            // SAFETY: checkpoint file is immutable for the lifetime of the model.
            shards.insert(filename.clone(), unsafe { Mmap::map(&file)? });
        }
        Ok(Self {
            config,
            single_mmap: None,
            index: Some(index),
            shards,
        })
    }

    pub fn model(&self) -> Result<HunyuanMtModel<'_>> {
        let tensors = self.tensors()?;
        tensors.build_model(
            self.config.rms_norm_eps,
            self.config.rope_base(),
            self.config.bos_token_id,
            self.config.eos_token_id,
        )
    }

    fn tensors(&self) -> Result<Bf16Tensors<'_>> {
        if let Some(mmap) = &self.single_mmap {
            let st = SafeTensors::deserialize(mmap)?;
            Ok(Bf16Tensors::Single(st))
        } else {
            let index = self.index.as_ref().expect("index present for sharded");
            let shards = self
                .shards
                .iter()
                .map(|(name, mmap)| Ok((name.as_str(), SafeTensors::deserialize(mmap)?)))
                .collect::<Result<_>>()?;
            Ok(Bf16Tensors::Sharded { index, shards })
        }
    }
}

enum Bf16Tensors<'a> {
    Single(SafeTensors<'a>),
    Sharded {
        index: &'a WeightIndex,
        shards: BTreeMap<&'a str, SafeTensors<'a>>,
    },
}

impl<'a> Bf16Tensors<'a> {
    fn bytes(&self, name: &str, shape: &[usize]) -> Result<&'a [u8]> {
        let tensor = match self {
            Self::Single(st) => st
                .tensor(name)
                .or_else(|_| st.tensor(&format!("model.{name}")))
                .with_context(|| format!("Missing tensor '{name}' in model.safetensors"))?,
            Self::Sharded { index, shards } => {
                let shard = index
                    .weight_map
                    .get(name)
                    .or_else(|| index.weight_map.get(&format!("model.{name}")))
                    .with_context(|| format!("Missing tensor '{name}' in weight index"))?;
                let st = &shards[shard.as_str()];
                st.tensor(name)
                    .or_else(|_| st.tensor(&format!("model.{name}")))?
            }
        };
        ensure!(
            tensor.dtype() == Dtype::BF16 && tensor.shape() == shape,
            "Tensor '{name}' has {:?} {:?}, expected BF16 {shape:?}",
            tensor.dtype(),
            tensor.shape()
        );
        let bytes = tensor.data();
        bytemuck::try_cast_slice::<u8, u16>(bytes)
            .map_err(|err| anyhow!("Unaligned BF16 tensor '{name}': {err}"))?;
        Ok(bytes)
    }

    fn build_model(
        &self,
        rms_eps: f32,
        rope_base: f64,
        bos_id: u32,
        eos_id: u32,
    ) -> Result<HunyuanMtModel<'a>> {
        let embed_bytes = self.bytes(EMBED_TENSOR, &[VOCAB_SIZE, HIDDEN_SIZE])?;
        let lm_head = QuantMatrixView {
            dtype: TensorDType::BF16,
            n: VOCAB_SIZE,
            k: HIDDEN_SIZE,
            data: embed_bytes,
        };

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let p = format!("layers.{i}");
            let mat = |suffix, n, k| -> Result<QuantMatrixView<'a>> {
                Ok(QuantMatrixView {
                    dtype: TensorDType::BF16,
                    n,
                    k,
                    data: self.bytes(&format!("{p}.{suffix}.weight"), &[n, k])?,
                })
            };
            let norm = |suffix, w| -> Result<Cow<'a, [f32]>> {
                Ok(Cow::Owned(bf16_as_f32(
                    self.bytes(&format!("{p}.{suffix}.weight"), &[w])?,
                )))
            };
            layers.push(MtLayer {
                input_ln: norm("input_layernorm", HIDDEN_SIZE)?,
                qkv: MtProj::Split3([
                    mat("self_attn.q_proj", Q_DIM, HIDDEN_SIZE)?,
                    mat("self_attn.k_proj", KV_DIM, HIDDEN_SIZE)?,
                    mat("self_attn.v_proj", KV_DIM, HIDDEN_SIZE)?,
                ]),
                q_norm: norm("self_attn.query_layernorm", HEAD_DIM)?,
                k_norm: norm("self_attn.key_layernorm", HEAD_DIM)?,
                o_proj: mat("self_attn.o_proj", HIDDEN_SIZE, Q_DIM)?,
                post_ln: norm("post_attention_layernorm", HIDDEN_SIZE)?,
                gate_up: MtProj::Split2([
                    mat("mlp.gate_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE)?,
                    mat("mlp.up_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE)?,
                ]),
                down_proj: mat("mlp.down_proj", HIDDEN_SIZE, INTERMEDIATE_SIZE)?,
            });
        }
        let final_norm = Cow::Owned(bf16_as_f32(
            self.bytes(FINAL_NORM_TENSOR, &[HIDDEN_SIZE])?,
        ));
        Ok(HunyuanMtModel::new(
            TensorDType::BF16,
            embed_bytes,
            lm_head,
            layers,
            final_norm,
            rms_eps,
            rope_base,
            bos_id,
            eos_id,
        ))
    }
}

/// Load a quantized Q8K128 or Q4K128 `.himg` checkpoint into [`HunyuanMtModel`].
pub fn load_himg_model(file: &HimgFile) -> Result<HunyuanMtModel<'_>> {
    let expected_dtype = match file.header.quant_mode.as_str() {
        Q8_FORMAT => TensorDType::Q8K128,
        Q4_FORMAT => TensorDType::Q4K128,
        other => bail!(
            "Unsupported .himg quant_mode '{other}' (expected '{Q8_FORMAT}' or '{Q4_FORMAT}')"
        ),
    };

    let rms_eps = file
        .header
        .metadata
        .get("rms_norm_eps")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(RMS_EPS);
    let rope_base = file
        .header
        .metadata
        .get("rope_base")
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| {
            let dim = HEAD_DIM as f64;
            DEFAULT_ROPE_THETA * DEFAULT_ROPE_ALPHA.powf(dim / (dim - 2.0))
        });
    let bos_id = file
        .header
        .metadata
        .get("bos_token_id")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(BOS_TOKEN_ID);
    let eos_id = file
        .header
        .metadata
        .get("eos_token_id")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(EOS_TOKEN_ID);

    let (emb_meta, embed_bytes) = file.raw_bytes(EMBED_TENSOR)?;
    ensure!(
        emb_meta.shape == [VOCAB_SIZE, HIDDEN_SIZE] && emb_meta.dtype == TensorDType::EmbQ8,
        "Invalid EmbQ8 embedding table"
    );

    let lm_head = file.quantized_matrix(LM_HEAD_TENSOR)?;
    ensure!(
        lm_head.n == VOCAB_SIZE && lm_head.k == HIDDEN_SIZE,
        "Invalid lm_head shape [{}, {}]",
        lm_head.n,
        lm_head.k
    );

    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for i in 0..NUM_LAYERS {
        let p = format!("layers.{i}");
        let mat = |suffix: &str, n: usize, k: usize| -> Result<QuantMatrixView<'_>> {
            let name = format!("{p}.{suffix}");
            let m = file.quantized_matrix(&name)?;
            ensure!(
                m.n == n && m.k == k && m.dtype == expected_dtype,
                "Invalid tensor '{name}': expected {expected_dtype:?} [{n}, {k}], got {:?} [{}, {}]",
                m.dtype,
                m.n,
                m.k
            );
            Ok(m)
        };
        let norm = |suffix: &str, w: usize| -> Result<Cow<'_, [f32]>> {
            let name = format!("{p}.{suffix}");
            let (meta, values) = file.f32_slice(&name)?;
            ensure!(meta.shape == [w], "Wrong shape for '{name}'");
            Ok(Cow::Borrowed(values))
        };

        layers.push(MtLayer {
            input_ln: norm("input_layernorm.weight", HIDDEN_SIZE)?,
            qkv: MtProj::Fused(mat("self_attn.qkv_proj.weight", QKV_DIM, HIDDEN_SIZE)?),
            q_norm: norm("self_attn.query_layernorm.weight", HEAD_DIM)?,
            k_norm: norm("self_attn.key_layernorm.weight", HEAD_DIM)?,
            o_proj: mat("self_attn.o_proj.weight", HIDDEN_SIZE, Q_DIM)?,
            post_ln: norm("post_attention_layernorm.weight", HIDDEN_SIZE)?,
            gate_up: MtProj::Fused(mat(
                "mlp.gate_up_proj.weight",
                INTERMEDIATE_SIZE * 2,
                HIDDEN_SIZE,
            )?),
            down_proj: mat("mlp.down_proj.weight", HIDDEN_SIZE, INTERMEDIATE_SIZE)?,
        });
    }

    let (fn_meta, fn_vals) = file.f32_slice(FINAL_NORM_TENSOR)?;
    ensure!(fn_meta.shape == [HIDDEN_SIZE], "Wrong final norm shape");

    Ok(HunyuanMtModel::new(
        TensorDType::EmbQ8,
        embed_bytes,
        lm_head,
        layers,
        Cow::Borrowed(fn_vals),
        rms_eps,
        rope_base,
        bos_id,
        eos_id,
    ))
}

/// Convert an official Hugging Face BF16 Hy-MT 1.8B directory into a quantized `.himg` file
/// (`Q8K128` or `Q4K128`), fusing `qkv_proj` and `gate_up_proj` for faster batched decode.
pub fn quantize_to_himg(
    model_dir: &Path,
    output: &Path,
    mode: MtQuantMode,
) -> Result<()> {
    let weights = MtBf16Weights::open(model_dir)?;
    let tensors = weights.tensors()?;

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let temp = temp_path(output);
    let result = (|| -> Result<()> {
        let mut writer = StreamingHimgWriter::create(&temp, mode.format_tag())?;
        writer.set_meta("model", serde_json::json!(MODEL_FAMILY));
        writer.set_meta("model_type", serde_json::json!("hunyuan_v1_dense"));
        writer.set_meta("hidden_size", serde_json::json!(HIDDEN_SIZE));
        writer.set_meta("intermediate_size", serde_json::json!(INTERMEDIATE_SIZE));
        writer.set_meta("num_hidden_layers", serde_json::json!(NUM_LAYERS));
        writer.set_meta("num_attention_heads", serde_json::json!(Q_HEADS));
        writer.set_meta("num_key_value_heads", serde_json::json!(KV_HEADS));
        writer.set_meta("head_dim", serde_json::json!(HEAD_DIM));
        writer.set_meta("vocab_size", serde_json::json!(VOCAB_SIZE));
        writer.set_meta("rms_norm_eps", serde_json::json!(weights.config.rms_norm_eps));
        writer.set_meta("rope_base", serde_json::json!(weights.config.rope_base()));
        writer.set_meta("bos_token_id", serde_json::json!(weights.config.bos_token_id));
        writer.set_meta("eos_token_id", serde_json::json!(weights.config.eos_token_id));

        // 1. Embeddings (EmbQ8) + tied LM Head (Q8K128 for high output token fidelity even in Int4 mode).
        let emb_f32 = bf16_as_f32(tensors.bytes(EMBED_TENSOR, &[VOCAB_SIZE, HIDDEN_SIZE])?);
        let emb_q8 = pack_emb_q8(&emb_f32, VOCAB_SIZE, HIDDEN_SIZE);
        writer.add_raw(
            EMBED_TENSOR,
            TensorDType::EmbQ8,
            vec![VOCAB_SIZE, HIDDEN_SIZE],
            &emb_q8,
        )?;
        drop(emb_q8);

        let lm_q8 = pack_q8k128(&emb_f32, VOCAB_SIZE, HIDDEN_SIZE);
        writer.add_raw(
            LM_HEAD_TENSOR,
            TensorDType::Q8K128,
            vec![VOCAB_SIZE, HIDDEN_SIZE],
            &lm_q8,
        )?;
        drop(lm_q8);
        drop(emb_f32);

        let pack_linear = |data: &[f32], n: usize, k: usize| -> Vec<u8> {
            match mode {
                MtQuantMode::Int8 => pack_q8k128(data, n, k),
                MtQuantMode::Int4 => pack_q4k128(data, n, k),
            }
        };
        let dtype = mode.linear_dtype();

        // 2. 32 transformer layers with fused qkv_proj and gate_up_proj.
        for i in 0..NUM_LAYERS {
            let p = format!("layers.{i}");
            for (suffix, w) in [
                ("input_layernorm.weight", HIDDEN_SIZE),
                ("post_attention_layernorm.weight", HIDDEN_SIZE),
                ("self_attn.query_layernorm.weight", HEAD_DIM),
                ("self_attn.key_layernorm.weight", HEAD_DIM),
            ] {
                let name = format!("{p}.{suffix}");
                let vals = bf16_as_f32(tensors.bytes(&name, &[w])?);
                writer.add_f32(&name, vec![w], &vals)?;
            }

            // Fuse Q [2048, 2048], K [512, 2048], V [512, 2048] -> [3072, 2048]
            let mut qkv_f32 = Vec::with_capacity(QKV_DIM * HIDDEN_SIZE);
            qkv_f32.extend_from_slice(&bf16_as_f32(
                tensors.bytes(&format!("{p}.self_attn.q_proj.weight"), &[Q_DIM, HIDDEN_SIZE])?,
            ));
            qkv_f32.extend_from_slice(&bf16_as_f32(
                tensors.bytes(&format!("{p}.self_attn.k_proj.weight"), &[KV_DIM, HIDDEN_SIZE])?,
            ));
            qkv_f32.extend_from_slice(&bf16_as_f32(
                tensors.bytes(&format!("{p}.self_attn.v_proj.weight"), &[KV_DIM, HIDDEN_SIZE])?,
            ));
            let packed_qkv = pack_linear(&qkv_f32, QKV_DIM, HIDDEN_SIZE);
            writer.add_raw(
                &format!("{p}.self_attn.qkv_proj.weight"),
                dtype,
                vec![QKV_DIM, HIDDEN_SIZE],
                &packed_qkv,
            )?;
            drop(packed_qkv);
            drop(qkv_f32);

            let o_f32 = bf16_as_f32(
                tensors.bytes(&format!("{p}.self_attn.o_proj.weight"), &[HIDDEN_SIZE, Q_DIM])?,
            );
            let packed_o = pack_linear(&o_f32, HIDDEN_SIZE, Q_DIM);
            writer.add_raw(
                &format!("{p}.self_attn.o_proj.weight"),
                dtype,
                vec![HIDDEN_SIZE, Q_DIM],
                &packed_o,
            )?;
            drop(packed_o);
            drop(o_f32);

            // Fuse Gate [6144, 2048] + Up [6144, 2048] -> [12288, 2048]
            let mut gu_f32 = Vec::with_capacity(INTERMEDIATE_SIZE * 2 * HIDDEN_SIZE);
            gu_f32.extend_from_slice(&bf16_as_f32(tensors.bytes(
                &format!("{p}.mlp.gate_proj.weight"),
                &[INTERMEDIATE_SIZE, HIDDEN_SIZE],
            )?));
            gu_f32.extend_from_slice(&bf16_as_f32(tensors.bytes(
                &format!("{p}.mlp.up_proj.weight"),
                &[INTERMEDIATE_SIZE, HIDDEN_SIZE],
            )?));
            let packed_gu = pack_linear(&gu_f32, INTERMEDIATE_SIZE * 2, HIDDEN_SIZE);
            writer.add_raw(
                &format!("{p}.mlp.gate_up_proj.weight"),
                dtype,
                vec![INTERMEDIATE_SIZE * 2, HIDDEN_SIZE],
                &packed_gu,
            )?;
            drop(packed_gu);
            drop(gu_f32);

            let down_f32 = bf16_as_f32(tensors.bytes(
                &format!("{p}.mlp.down_proj.weight"),
                &[HIDDEN_SIZE, INTERMEDIATE_SIZE],
            )?);
            let packed_down = pack_linear(&down_f32, HIDDEN_SIZE, INTERMEDIATE_SIZE);
            writer.add_raw(
                &format!("{p}.mlp.down_proj.weight"),
                dtype,
                vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
                &packed_down,
            )?;
        }

        let final_norm = bf16_as_f32(tensors.bytes(FINAL_NORM_TENSOR, &[HIDDEN_SIZE])?);
        writer.add_f32(FINAL_NORM_TENSOR, vec![HIDDEN_SIZE], &final_norm)?;
        writer.finish()?;

        if output.exists() {
            let _ = fs::remove_file(output);
        }
        fs::rename(&temp, output)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

enum MtProj<'a> {
    Fused(QuantMatrixView<'a>),
    Split3([QuantMatrixView<'a>; 3]),
    Split2([QuantMatrixView<'a>; 2]),
}

impl MtProj<'_> {
    fn forward(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        quant: &mut ActQuantBuf,
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Fused(m) => linear(input, rows, *m, None, output, quant),
            Self::Split3(ms) => split_linear(input, rows, ms, output, quant, scratch),
            Self::Split2(ms) => split_linear(input, rows, ms, output, quant, scratch),
        }
    }
}

fn split_linear(
    input: &[f32],
    rows: usize,
    matrices: &[QuantMatrixView<'_>],
    output: &mut [f32],
    quant: &mut ActQuantBuf,
    scratch: &mut Vec<f32>,
) {
    let stride = output.len() / rows;
    let mut col = 0;
    for &m in matrices {
        scratch.resize(rows * m.n, 0.0);
        linear(input, rows, m, None, scratch, quant);
        for (dst, src) in output
            .chunks_exact_mut(stride)
            .zip(scratch.chunks_exact(m.n))
        {
            dst[col..col + m.n].copy_from_slice(src);
        }
        col += m.n;
    }
}

struct MtLayer<'a> {
    input_ln: Cow<'a, [f32]>,
    qkv: MtProj<'a>,
    q_norm: Cow<'a, [f32]>,
    k_norm: Cow<'a, [f32]>,
    o_proj: QuantMatrixView<'a>,
    post_ln: Cow<'a, [f32]>,
    gate_up: MtProj<'a>,
    down_proj: QuantMatrixView<'a>,
}

/// Per-sequence KV cache for causal autoregressive decoding.
/// Stores K and V in layout `[layer][kv_head * cap_stride...]` — dynamically grown per token as
/// `[pos * KV_DIM + kv_head * HEAD_DIM ..]`, keeping memory proportional to actual sequence length.
#[derive(Clone)]
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub seq_len: usize,
}

impl KvCache {
    pub fn new(reserve_tokens: usize) -> Self {
        let cap = reserve_tokens * KV_DIM;
        Self {
            k: (0..NUM_LAYERS).map(|_| Vec::with_capacity(cap)).collect(),
            v: (0..NUM_LAYERS).map(|_| Vec::with_capacity(cap)).collect(),
            seq_len: 0,
        }
    }

    pub fn clear(&mut self) {
        for l in 0..NUM_LAYERS {
            self.k[l].clear();
            self.v[l].clear();
        }
        self.seq_len = 0;
    }
}

/// Generation parameters aligned with `tencent/Hy-MT3-1.8B/generation_config.json`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GenerateParams {
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
    /// `0.0` = deterministic greedy decoding.
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_rep_penalty")]
    pub repetition_penalty: f32,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_max_new_tokens() -> usize {
    1024
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.8
}
fn default_top_k() -> usize {
    20
}
fn default_rep_penalty() -> f32 {
    1.05
}
fn default_seed() -> u64 {
    42
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 1024,
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.05,
            seed: 42,
        }
    }
}

impl GenerateParams {
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Render OpenAI-style chat messages using the exact `tencent/Hy-MT3-1.8B` `chat_template.jinja`.
pub fn format_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    let (system_msg, rest) = match messages.first() {
        Some(m) if m.role == "system" => (Some(m.content.as_str()), &messages[1..]),
        _ => (None, messages),
    };
    out.push_str("<｜hy_begin▁of▁sentence｜>");
    if let Some(sys) = system_msg {
        out.push_str(sys);
        out.push_str("<｜hy_place▁holder▁no▁3｜>");
    }
    for msg in rest {
        match msg.role.as_str() {
            "user" => {
                out.push_str("<｜hy_User｜>");
                out.push_str(&msg.content);
            }
            "assistant" => {
                out.push_str("<｜hy_Assistant｜>");
                out.push_str(&msg.content);
                out.push_str("<｜hy_place▁holder▁no▁2｜>");
            }
            _ => {
                out.push_str("<｜hy_User｜>");
                out.push_str(&msg.content);
            }
        }
    }
    out.push_str("<｜hy_Assistant｜>");
    out
}

/// Build the official Hy-MT3 translation user prompt (Chinese prompt when target is Chinese or
/// Chinese-named, English prompt otherwise; supports optional glossary and style constraints).
pub fn build_translation_prompt(
    source_text: &str,
    target_lang: &str,
    glossary: &[(String, String)],
    style: Option<&str>,
) -> String {
    let use_zh = target_lang.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        || matches!(
            target_lang.to_ascii_lowercase().as_str(),
            "zh" | "zh-cn" | "zh-hans" | "chinese" | "simplified chinese"
        );
    let target_label = if use_zh
        && matches!(
            target_lang.to_ascii_lowercase().as_str(),
            "zh" | "zh-cn" | "zh-hans" | "chinese" | "simplified chinese"
        ) {
        "中文"
    } else {
        target_lang
    };

    let mut prompt = String::new();
    if use_zh {
        if !glossary.is_empty() {
            prompt.push_str("参考下面的翻译：\n");
            for (src, tgt) in glossary {
                prompt.push_str(&format!("{src} 翻译成 {tgt}\n"));
            }
        }
        if let Some(st) = style {
            prompt.push_str(&format!(
                "请将以下文本翻译为{target_label}。\n注意翻译的风格要严格符合【{st}】，只需要输出翻译后的结果，不要额外解释：\n\n{source_text}"
            ));
        } else {
            prompt.push_str(&format!(
                "将以下文本翻译为{target_label}，注意只需要输出翻译后的结果，不要额外解释：\n\n{source_text}"
            ));
        }
    } else {
        if !glossary.is_empty() {
            prompt.push_str("Reference the following translations:\n");
            for (src, tgt) in glossary {
                prompt.push_str(&format!("{src} translates to {tgt}\n"));
            }
            prompt.push('\n');
        }
        if let Some(st) = style {
            prompt.push_str(&format!(
                "Please translate the following text into {target_label}. Note that the translation style must strictly conform to [{st}], and only output the translated result without any additional explanation:\n\n{source_text}"
            ));
        } else {
            prompt.push_str(&format!(
                "Translate the following text into {target_label}. Note that you should only output the translated result without any additional explanation:\n\n{source_text}"
            ));
        }
    }
    prompt
}

/// Reusable workspace buffers to avoid per-step heap allocations during batched decode.
struct DecodeScratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate_up: Vec<f32>,
    mlp_act: Vec<f32>,
    logits: Vec<f32>,
    split_buf: Vec<f32>,
    quant: ActQuantBuf,
}

impl DecodeScratch {
    fn new() -> Self {
        Self {
            x: Vec::new(),
            norm: Vec::new(),
            qkv: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            gate_up: Vec::new(),
            mlp_act: Vec::new(),
            logits: Vec::new(),
            split_buf: Vec::new(),
            quant: ActQuantBuf::default(),
        }
    }
}

pub struct HunyuanMtModel<'a> {
    embed_dtype: TensorDType,
    embed_bytes: &'a [u8],
    lm_head: QuantMatrixView<'a>,
    layers: Vec<MtLayer<'a>>,
    final_norm: Cow<'a, [f32]>,
    rms_eps: f32,
    inv_freq: [f64; HEAD_DIM / 2],
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl<'a> HunyuanMtModel<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        embed_dtype: TensorDType,
        embed_bytes: &'a [u8],
        lm_head: QuantMatrixView<'a>,
        layers: Vec<MtLayer<'a>>,
        final_norm: Cow<'a, [f32]>,
        rms_eps: f32,
        rope_base: f64,
        bos_token_id: u32,
        eos_token_id: u32,
    ) -> Self {
        let mut inv_freq = [0.0f64; HEAD_DIM / 2];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / rope_base.powf((2 * i) as f64 / HEAD_DIM as f64);
        }
        Self {
            embed_dtype,
            embed_bytes,
            lm_head,
            layers,
            final_norm,
            rms_eps,
            inv_freq,
            bos_token_id,
            eos_token_id,
        }
    }

    fn embed_tokens_into(&self, tokens: &[u32], dst: &mut [f32]) -> Result<()> {
        ensure!(dst.len() == tokens.len() * HIDDEN_SIZE);
        match self.embed_dtype {
            TensorDType::BF16 => {
                let raw: &[u16] = bytemuck::cast_slice(self.embed_bytes);
                for (row_idx, &tid) in tokens.iter().enumerate() {
                    let id = tid as usize;
                    ensure!(id < VOCAB_SIZE, "Token id {id} out of vocab {VOCAB_SIZE}");
                    let src = &raw[id * HIDDEN_SIZE..(id + 1) * HIDDEN_SIZE];
                    let out = &mut dst[row_idx * HIDDEN_SIZE..(row_idx + 1) * HIDDEN_SIZE];
                    for (o, &b) in out.iter_mut().zip(src.iter()) {
                        *o = f32::from_bits((b as u32) << 16);
                    }
                }
            }
            TensorDType::EmbQ8 => {
                let table_bytes = VOCAB_SIZE * HIDDEN_SIZE;
                let (q_bytes, scale_bytes) = self.embed_bytes.split_at(table_bytes);
                let scales: &[f32] = bytemuck::cast_slice(scale_bytes);
                for (row_idx, &tid) in tokens.iter().enumerate() {
                    let id = tid as usize;
                    ensure!(id < VOCAB_SIZE, "Token id {id} out of vocab {VOCAB_SIZE}");
                    let scale = scales[id];
                    let src = &q_bytes[id * HIDDEN_SIZE..(id + 1) * HIDDEN_SIZE];
                    let out = &mut dst[row_idx * HIDDEN_SIZE..(row_idx + 1) * HIDDEN_SIZE];
                    for (o, &q) in out.iter_mut().zip(src.iter()) {
                        *o = (q as i8) as f32 * scale;
                    }
                }
            }
            other => bail!("Unsupported embedding dtype {other:?}"),
        }
        Ok(())
    }

    #[inline]
    fn apply_rope_head(&self, head: &mut [f32], pos: usize) {
        let half = HEAD_DIM / 2;
        let pos_f = pos as f64;
        for i in 0..half {
            let angle = pos_f * self.inv_freq[i];
            let (sin, cos) = angle.sin_cos();
            let c = cos as f32;
            let s = sin as f32;
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }

    /// Prefill a single prompt sequence, populating `kv` and returning the last-token logits `[VOCAB_SIZE]`.
    pub fn prefill_one(&self, tokens: &[u32], kv: &mut KvCache) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "Prompt must contain at least one token");
        let seq_len = tokens.len();
        let start_pos = kv.seq_len;

        let mut x = vec![0.0f32; seq_len * HIDDEN_SIZE];
        self.embed_tokens_into(tokens, &mut x)?;

        let mut norm = vec![0.0f32; seq_len * HIDDEN_SIZE];
        let mut qkv = vec![0.0f32; seq_len * QKV_DIM];
        let mut attn_out = vec![0.0f32; seq_len * Q_DIM];
        let mut proj_out = vec![0.0f32; seq_len * HIDDEN_SIZE];
        let mut gate_up = vec![0.0f32; seq_len * INTERMEDIATE_SIZE * 2];
        let mut mlp_act = vec![0.0f32; seq_len * INTERMEDIATE_SIZE];
        let mut split_buf = Vec::new();
        let mut quant = ActQuantBuf::default();

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let gqa = Q_HEADS / KV_HEADS;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            norm.copy_from_slice(&x);
            norm.par_chunks_exact_mut(HIDDEN_SIZE).for_each(|row| {
                rms_norm_inplace(row, &layer.input_ln, self.rms_eps);
            });

            layer
                .qkv
                .forward(&norm, seq_len, &mut qkv, &mut quant, &mut split_buf);

            // Apply RoPE FIRST, then QK-Norm (exact HunYuanDenseV1Attention order!), then append K/V to cache.
            let k_cache = &mut kv.k[layer_idx];
            let v_cache = &mut kv.v[layer_idx];
            k_cache.reserve(seq_len * KV_DIM);
            v_cache.reserve(seq_len * KV_DIM);

            qkv.par_chunks_exact_mut(QKV_DIM)
                .enumerate()
                .for_each(|(t, row)| {
                    let pos = start_pos + t;
                    let (q_slice, kv_slice) = row.split_at_mut(Q_DIM);
                    let (k_slice, _v_slice) = kv_slice.split_at_mut(KV_DIM);
                    for h in 0..Q_HEADS {
                        let qh = &mut q_slice[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        self.apply_rope_head(qh, pos);
                        rms_norm_inplace(qh, &layer.q_norm, self.rms_eps);
                    }
                    for h in 0..KV_HEADS {
                        let kh = &mut k_slice[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        self.apply_rope_head(kh, pos);
                        rms_norm_inplace(kh, &layer.k_norm, self.rms_eps);
                    }
                });

            for row in qkv.chunks_exact(QKV_DIM) {
                k_cache.extend_from_slice(&row[Q_DIM..Q_DIM + KV_DIM]);
                v_cache.extend_from_slice(&row[Q_DIM + KV_DIM..QKV_DIM]);
            }

            let total_kv = start_pos + seq_len;
            let k_ref: &[f32] = k_cache;
            let v_ref: &[f32] = v_cache;

            // Causal GQA attention over [0..=start_pos + t] for each token t.
            attn_out
                .par_chunks_exact_mut(Q_DIM)
                .enumerate()
                .for_each(|(t, out_row)| {
                    let q_row = &qkv[t * QKV_DIM..t * QKV_DIM + Q_DIM];
                    let valid_len = start_pos + t + 1;
                    let mut scores = vec![0.0f32; valid_len];
                    for h in 0..Q_HEADS {
                        let kv_h = h / gqa;
                        let qh = &q_row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        let mut max_s = f32::NEG_INFINITY;
                        for (s_idx, score_slot) in scores.iter_mut().enumerate() {
                            let k_off = s_idx * KV_DIM + kv_h * HEAD_DIM;
                            let s = dot_f32(qh, &k_ref[k_off..k_off + HEAD_DIM]) * scale;
                            if s > max_s {
                                max_s = s;
                            }
                            *score_slot = s;
                        }
                        let mut sum_exp = 0.0f32;
                        for s in &mut scores {
                            let e = (*s - max_s).exp();
                            *s = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let oh = &mut out_row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        oh.fill(0.0);
                        for (s_idx, &w) in scores.iter().enumerate() {
                            let v_off = s_idx * KV_DIM + kv_h * HEAD_DIM;
                            axpy_f32(oh, &v_ref[v_off..v_off + HEAD_DIM], w * inv_sum);
                        }
                    }
                });
            let _ = total_kv;

            linear(&attn_out, seq_len, layer.o_proj, None, &mut proj_out, &mut quant);
            for (dst, &src) in x.iter_mut().zip(proj_out.iter()) {
                *dst += src;
            }

            // Post-attention RMSNorm + SwiGLU MLP.
            norm.copy_from_slice(&x);
            norm.par_chunks_exact_mut(HIDDEN_SIZE).for_each(|row| {
                rms_norm_inplace(row, &layer.post_ln, self.rms_eps);
            });
            layer
                .gate_up
                .forward(&norm, seq_len, &mut gate_up, &mut quant, &mut split_buf);
            mlp_act
                .par_chunks_exact_mut(INTERMEDIATE_SIZE)
                .zip(gate_up.par_chunks_exact(INTERMEDIATE_SIZE * 2))
                .for_each(|(dst, gu)| {
                    let (gate, up) = gu.split_at(INTERMEDIATE_SIZE);
                    for j in 0..INTERMEDIATE_SIZE {
                        dst[j] = silu(gate[j]) * up[j];
                    }
                });
            linear(&mlp_act, seq_len, layer.down_proj, None, &mut proj_out, &mut quant);
            for (dst, &src) in x.iter_mut().zip(proj_out.iter()) {
                *dst += src;
            }
        }

        kv.seq_len = start_pos + seq_len;

        // Compute logits for the last token only.
        let mut last_hidden = x[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE].to_vec();
        rms_norm_inplace(&mut last_hidden, &self.final_norm, self.rms_eps);
        let mut logits = vec![0.0f32; VOCAB_SIZE];
        linear(&last_hidden, 1, self.lm_head, None, &mut logits, &mut quant);
        Ok(logits)
    }

    /// True batched 1-token decode step across `B = token_ids.len()` active sequences.
    /// Stacks all `B` sequences into `[B, HIDDEN_SIZE]` so every linear projection executes as a
    /// single register-blocked GEMM (reading weights once per 6 sequences on AVX2/VNNI & Apple NEON).
    fn decode_batch_step(
        &self,
        token_ids: &[u32],
        kvs: &mut [&mut KvCache],
        scratch: &mut DecodeScratch,
    ) -> Result<()> {
        let batch = token_ids.len();
        ensure!(batch > 0 && batch == kvs.len());

        scratch.x.resize(batch * HIDDEN_SIZE, 0.0);
        self.embed_tokens_into(token_ids, &mut scratch.x)?;

        scratch.norm.resize(batch * HIDDEN_SIZE, 0.0);
        scratch.qkv.resize(batch * QKV_DIM, 0.0);
        scratch.attn_out.resize(batch * Q_DIM, 0.0);
        scratch.proj_out.resize(batch * HIDDEN_SIZE, 0.0);
        scratch.gate_up.resize(batch * INTERMEDIATE_SIZE * 2, 0.0);
        scratch.mlp_act.resize(batch * INTERMEDIATE_SIZE, 0.0);

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let gqa = Q_HEADS / KV_HEADS;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            scratch.norm.copy_from_slice(&scratch.x);
            for row in scratch.norm.chunks_exact_mut(HIDDEN_SIZE) {
                rms_norm_inplace(row, &layer.input_ln, self.rms_eps);
            }

            layer.qkv.forward(
                &scratch.norm,
                batch,
                &mut scratch.qkv,
                &mut scratch.quant,
                &mut scratch.split_buf,
            );

            // Per-sequence RoPE -> QK-Norm -> KV-cache append -> GQA attention (parallel across batch).
            scratch
                .attn_out
                .par_chunks_exact_mut(Q_DIM)
                .zip(scratch.qkv.par_chunks_exact_mut(QKV_DIM))
                .zip(kvs.par_iter_mut())
                .for_each(|((out_row, qkv_row), kv)| {
                    let pos = kv.seq_len;
                    let (q_slice, kv_slice) = qkv_row.split_at_mut(Q_DIM);
                    let (k_slice, v_slice) = kv_slice.split_at_mut(KV_DIM);

                    for h in 0..Q_HEADS {
                        let qh = &mut q_slice[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        self.apply_rope_head(qh, pos);
                        rms_norm_inplace(qh, &layer.q_norm, self.rms_eps);
                    }
                    for h in 0..KV_HEADS {
                        let kh = &mut k_slice[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        self.apply_rope_head(kh, pos);
                        rms_norm_inplace(kh, &layer.k_norm, self.rms_eps);
                    }

                    let k_cache = &mut kv.k[layer_idx];
                    let v_cache = &mut kv.v[layer_idx];
                    k_cache.extend_from_slice(k_slice);
                    v_cache.extend_from_slice(v_slice);

                    let valid_len = pos + 1;
                    let mut scores = vec![0.0f32; valid_len];
                    for h in 0..Q_HEADS {
                        let kv_h = h / gqa;
                        let qh = &q_slice[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        let mut max_s = f32::NEG_INFINITY;
                        for (s_idx, score_slot) in scores.iter_mut().enumerate() {
                            let k_off = s_idx * KV_DIM + kv_h * HEAD_DIM;
                            let s = dot_f32(qh, &k_cache[k_off..k_off + HEAD_DIM]) * scale;
                            if s > max_s {
                                max_s = s;
                            }
                            *score_slot = s;
                        }
                        let mut sum_exp = 0.0f32;
                        for s in &mut scores {
                            let e = (*s - max_s).exp();
                            *s = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let oh = &mut out_row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                        oh.fill(0.0);
                        for (s_idx, &w) in scores.iter().enumerate() {
                            let v_off = s_idx * KV_DIM + kv_h * HEAD_DIM;
                            axpy_f32(oh, &v_cache[v_off..v_off + HEAD_DIM], w * inv_sum);
                        }
                    }
                });

            linear(
                &scratch.attn_out,
                batch,
                layer.o_proj,
                None,
                &mut scratch.proj_out,
                &mut scratch.quant,
            );
            for (dst, &src) in scratch.x.iter_mut().zip(scratch.proj_out.iter()) {
                *dst += src;
            }

            scratch.norm.copy_from_slice(&scratch.x);
            for row in scratch.norm.chunks_exact_mut(HIDDEN_SIZE) {
                rms_norm_inplace(row, &layer.post_ln, self.rms_eps);
            }
            layer.gate_up.forward(
                &scratch.norm,
                batch,
                &mut scratch.gate_up,
                &mut scratch.quant,
                &mut scratch.split_buf,
            );
            scratch
                .mlp_act
                .par_chunks_exact_mut(INTERMEDIATE_SIZE)
                .zip(scratch.gate_up.par_chunks_exact(INTERMEDIATE_SIZE * 2))
                .for_each(|(dst, gu)| {
                    let (gate, up) = gu.split_at(INTERMEDIATE_SIZE);
                    for j in 0..INTERMEDIATE_SIZE {
                        dst[j] = silu(gate[j]) * up[j];
                    }
                });
            linear(
                &scratch.mlp_act,
                batch,
                layer.down_proj,
                None,
                &mut scratch.proj_out,
                &mut scratch.quant,
            );
            for (dst, &src) in scratch.x.iter_mut().zip(scratch.proj_out.iter()) {
                *dst += src;
            }
        }

        for kv in kvs.iter_mut() {
            kv.seq_len += 1;
        }

        for row in scratch.x.chunks_exact_mut(HIDDEN_SIZE) {
            rms_norm_inplace(row, &self.final_norm, self.rms_eps);
        }
        scratch.logits.resize(batch * VOCAB_SIZE, 0.0);
        linear(
            &scratch.x,
            batch,
            self.lm_head,
            None,
            &mut scratch.logits,
            &mut scratch.quant,
        );
        Ok(())
    }

    /// Generate a single completion with incremental UTF-8 token streaming (Route 1: LLM Provider).
    pub fn generate_stream<F>(
        &self,
        tokenizer: &Tokenizer,
        prompt_tokens: &[u32],
        params: GenerateParams,
        mut on_delta: F,
    ) -> Result<(String, usize, usize)>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let mut kv = KvCache::new(prompt_tokens.len() + params.max_new_tokens.min(512));
        let mut logits = self.prefill_one(prompt_tokens, &mut kv)?;
        let mut generated: Vec<u32> = Vec::with_capacity(params.max_new_tokens.min(256));
        let mut all_tokens: Vec<u32> = prompt_tokens.to_vec();
        let mut rng = Rng::from_seed(params.seed);
        let mut scratch = DecodeScratch::new();
        let mut emitted_text = String::new();

        for step in 0..params.max_new_tokens {
            let next_id = sample_next_token(&mut logits, &all_tokens, params, &mut rng);
            if next_id == self.eos_token_id {
                break;
            }
            generated.push(next_id);
            all_tokens.push(next_id);

            let decoded = tokenizer
                .decode(&generated, true)
                .map_err(|e| anyhow!("decode failed: {e}"))?;
            // Hold back incomplete UTF-8 replacement chars at the tail until the next token arrives.
            if let Some(delta) = safe_utf8_delta(&emitted_text, &decoded)
                && !delta.is_empty()
            {
                on_delta(delta)?;
                emitted_text.push_str(delta);
            }

            if step + 1 == params.max_new_tokens {
                break;
            }
            let mut kv_slice = [&mut kv];
            self.decode_batch_step(&[next_id], &mut kv_slice, &mut scratch)?;
            logits.copy_from_slice(&scratch.logits[..VOCAB_SIZE]);
        }

        let final_text = tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("final decode failed: {e}"))?;
        if final_text.len() > emitted_text.len() && final_text.starts_with(&emitted_text) {
            let tail = &final_text[emitted_text.len()..];
            if !tail.is_empty() {
                on_delta(tail)?;
            }
        }

        Ok((final_text, prompt_tokens.len(), generated.len()))
    }

    /// Generate completions for a large batch of prompts using true batched decode (Route 2: Batch Tool).
    /// Sorts prompts by token length into micro-batches of `batch_size`, runs batched decode on all
    /// still-active slots (compacting out finished sequences dynamically), and restores original order.
    pub fn generate_batch(
        &self,
        tokenizer: &Tokenizer,
        prompts: &[Vec<u32>],
        batch_size: usize,
        params: GenerateParams,
    ) -> Result<Vec<(String, usize, usize)>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let bs = batch_size.max(1);

        // Sort indices by prompt length so similar-length sentences decode together.
        let mut order: Vec<usize> = (0..prompts.len()).collect();
        order.sort_by_key(|&i| prompts[i].len());

        let mut results: Vec<Option<(String, usize, usize)>> = vec![None; prompts.len()];
        let mut scratch = DecodeScratch::new();

        for chunk in order.chunks(bs) {
            struct Slot {
                orig_idx: usize,
                kv: KvCache,
                all_tokens: Vec<u32>,
                generated: Vec<u32>,
                next_token: u32,
                rng: Rng,
                done: bool,
                prompt_len: usize,
            }

            let mut slots: Vec<Slot> = Vec::with_capacity(chunk.len());
            for (slot_i, &orig_idx) in chunk.iter().enumerate() {
                let p_tokens = &prompts[orig_idx];
                let mut kv = KvCache::new(p_tokens.len() + params.max_new_tokens.min(256));
                let mut logits = self.prefill_one(p_tokens, &mut kv)?;
                let mut rng = Rng::from_seed(params.seed.wrapping_add(slot_i as u64 + 1));
                let first = sample_next_token(&mut logits, p_tokens, params, &mut rng);
                let mut all_tokens = p_tokens.clone();
                let mut generated = Vec::new();
                let done = first == self.eos_token_id || params.max_new_tokens == 0;
                if !done {
                    generated.push(first);
                    all_tokens.push(first);
                }
                slots.push(Slot {
                    orig_idx,
                    kv,
                    all_tokens,
                    generated,
                    next_token: first,
                    rng,
                    done,
                    prompt_len: p_tokens.len(),
                });
            }

            for _step in 1..params.max_new_tokens {
                let active_indices: Vec<usize> = slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| (!s.done).then_some(i))
                    .collect();
                if active_indices.is_empty() {
                    break;
                }

                let active_tokens: Vec<u32> =
                    active_indices.iter().map(|&i| slots[i].next_token).collect();

                // Collect disjoint `&mut KvCache` references for the active slots.
                let mut active_kvs: Vec<&mut KvCache> = Vec::with_capacity(active_indices.len());
                let mut active_iter = active_indices.iter().copied().peekable();
                for (idx, slot) in slots.iter_mut().enumerate() {
                    if active_iter.peek() == Some(&idx) {
                        active_iter.next();
                        active_kvs.push(&mut slot.kv);
                    }
                }

                self.decode_batch_step(&active_tokens, &mut active_kvs, &mut scratch)?;

                for (pos, &slot_idx) in active_indices.iter().enumerate() {
                    let slot = &mut slots[slot_idx];
                    let logits =
                        &mut scratch.logits[pos * VOCAB_SIZE..(pos + 1) * VOCAB_SIZE];
                    let next_id =
                        sample_next_token(logits, &slot.all_tokens, params, &mut slot.rng);
                    if next_id == self.eos_token_id {
                        slot.done = true;
                    } else {
                        slot.generated.push(next_id);
                        slot.all_tokens.push(next_id);
                        slot.next_token = next_id;
                    }
                }
            }

            for slot in slots {
                let text = tokenizer
                    .decode(&slot.generated, true)
                    .map_err(|e| anyhow!("batch decode failed: {e}"))?;
                results[slot.orig_idx] = Some((text, slot.prompt_len, slot.generated.len()));
            }
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("every prompt produced a result"))
            .collect())
    }
}

fn safe_utf8_delta<'a>(emitted: &str, full: &'a str) -> Option<&'a str> {
    if !full.starts_with(emitted) {
        return None;
    }
    let tail = &full[emitted.len()..];
    if tail.contains('\u{FFFD}') {
        return None;
    }
    Some(tail)
}

fn sample_next_token(
    logits: &mut [f32],
    history: &[u32],
    params: GenerateParams,
    rng: &mut Rng,
) -> u32 {
    if params.repetition_penalty > 1.0 && (params.repetition_penalty - 1.0).abs() > 1e-6 {
        let rp = params.repetition_penalty;
        for &tid in history {
            let idx = tid as usize;
            if idx < logits.len() {
                let v = logits[idx];
                logits[idx] = if v > 0.0 { v / rp } else { v * rp };
            }
        }
    }

    // Greedy decoding when temperature <= 0 or top_k == 1.
    if params.temperature <= 1e-6 || params.top_k == 1 {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        return best_id as u32;
    }

    let inv_t = 1.0 / params.temperature;
    let k = if params.top_k == 0 {
        64
    } else {
        params.top_k.min(logits.len())
    };

    // Partial top-k selection without sorting the entire 120k vocabulary.
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((i, v));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                min_top = top[k - 1].1;
            }
        } else if v > min_top {
            top[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
            min_top = top[k - 1].1;
        }
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = top[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(top.len());
    let mut sum = 0.0f32;
    for &(id, l) in &top {
        let p = ((l - max_l) * inv_t).exp();
        sum += p;
        probs.push((id, p));
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // Nucleus (top-p) truncation.
    let mut kept = probs.len();
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                kept = idx + 1;
                break;
            }
        }
    }
    probs.truncate(kept.max(1));
    let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
    let u = rng.next_f64() as f32 * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if u <= acc {
            return id as u32;
        }
    }
    probs[0].0 as u32
}

fn bf16_as_f32(bytes: &[u8]) -> Vec<f32> {
    let raw: &[u16] = bytemuck::cast_slice(bytes);
    raw.iter()
        .map(|&bits| f32::from_bits((bits as u32) << 16))
        .collect()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let raw = fs::read_to_string(path).with_context(|| format!("Reading {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("Parsing {}", path.display()))
}

fn temp_path(output: &Path) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let name = output
        .file_name()
        .and_then(|x| x.to_str())
        .unwrap_or("model.himg");
    output.with_file_name(format!(".{name}.{}.{stamp}.tmp", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_official_chat_template_with_and_without_system() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hello".into(),
        }];
        assert_eq!(
            format_chat_prompt(&msgs),
            "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_Assistant｜>"
        );

        let with_sys = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are a translator.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
        ];
        assert_eq!(
            format_chat_prompt(&with_sys),
            "<｜hy_begin▁of▁sentence｜>You are a translator.<｜hy_place▁holder▁no▁3｜><｜hy_User｜>Hi<｜hy_Assistant｜>"
        );
    }

    #[test]
    fn builds_zh_and_en_translation_prompts_with_glossary() {
        let p_zh = build_translation_prompt("Hello world", "中文", &[], None);
        assert!(p_zh.contains("将以下文本翻译为中文"));
        assert!(p_zh.ends_with("Hello world"));

        let glossary = vec![("Transformer".to_string(), "变换器".to_string())];
        let p_en = build_translation_prompt("你好世界", "English", &glossary, Some("formal"));
        assert!(p_en.contains("Transformer translates to 变换器"));
        assert!(p_en.contains("Translate") || p_en.contains("translate"));
        assert!(p_en.contains("[formal]"));
    }

    #[test]
    fn ntk_alpha_rope_base_matches_transformers() {
        let cfg = MtConfig {
            model_type: "hunyuan_v1_dense".into(),
            hidden_size: HIDDEN_SIZE,
            intermediate_size: INTERMEDIATE_SIZE,
            num_hidden_layers: NUM_LAYERS,
            num_attention_heads: Q_HEADS,
            num_key_value_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            vocab_size: VOCAB_SIZE,
            rms_norm_eps: RMS_EPS,
            rope_theta: 10_000.0,
            rope_scaling: Some(RopeScalingConfig {
                rope_type: Some("dynamic".into()),
                alpha: Some(1000.0),
            }),
            use_qk_norm: true,
            attention_bias: false,
            tie_word_embeddings: true,
            bos_token_id: BOS_TOKEN_ID,
            eos_token_id: EOS_TOKEN_ID,
        };
        let expected = 10_000.0 * 1000.0f64.powf(128.0 / 126.0);
        assert!((cfg.rope_base() - expected).abs() < 1e-6);
    }

    #[test]
    fn greedy_sampler_picks_argmax_and_applies_rep_penalty() {
        let mut logits = vec![0.1, 2.0, 1.5, 0.5];
        let mut rng = Rng::from_seed(0);
        assert_eq!(
            sample_next_token(&mut logits, &[], GenerateParams::greedy(16), &mut rng),
            1
        );
        let mut logits2 = vec![0.1, 2.0, 1.9, 0.5];
        let mut params = GenerateParams::greedy(16);
        params.repetition_penalty = 1.2;
        assert_eq!(sample_next_token(&mut logits2, &[1], params, &mut rng), 2);
    }
}
