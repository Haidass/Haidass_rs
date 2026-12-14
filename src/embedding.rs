//! Native embedding checkpoints, pooling and streaming INT8 / INT4 conversion.
mod bert;

use crate::format::{HimgFile, QuantMatrixView, StreamingHimgWriter, TensorDType};
use crate::qwen3::{
    Projection, QWEN3_RMS_EPS, QWEN3_ROPE_THETA, Qwen3Encoder, Qwen3Geometry, Qwen3Layer,
};
use crate::simd::{pack_emb_q8, pack_q4k128, pack_q8k128};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MODEL_ID: &str = "Qwen3-Embedding-4B";
pub const HIDDEN_SIZE: usize = 2560;
pub const VOCAB_SIZE: usize = 151_665;
pub const MAX_CONTEXT: usize = 32_768;
const INT8_FORMAT: &str = "qwen3-embedding-q8k128";
const INT8_EMBEDDINGS: &str = "embed_tokens.weight";

const LARGE: Qwen3Geometry = Qwen3Geometry {
    layers: 36,
    hidden: HIDDEN_SIZE,
    intermediate: 9728,
    query_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    eps: QWEN3_RMS_EPS,
    theta: QWEN3_ROPE_THETA,
};

const YOUTU: Qwen3Geometry = Qwen3Geometry {
    layers: 32,
    hidden: 2048,
    intermediate: 8192,
    query_heads: 32,
    kv_heads: 32,
    head_dim: 64,
    eps: 1e-8,
    theta: 1_600_000.,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Qwen4,
    QwenSmall,
    Youtu,
    Bge,
}

impl Model {
    pub fn id(self) -> &'static str {
        match self {
            Self::Qwen4 => MODEL_ID,
            Self::QwenSmall => "Qwen3-Embedding-0.6B",
            Self::Youtu => "Youtu-Embedding-2B",
            Self::Bge => "bge-small-zh-v1.5",
        }
    }
    pub fn dimensions(self) -> usize {
        match self {
            Self::Bge => 512,
            _ => self.geometry().hidden,
        }
    }
    pub fn context(self) -> usize {
        match self {
            Self::Bge => 512,
            Self::Youtu => 8192,
            _ => MAX_CONTEXT,
        }
    }
    pub fn vocab(self) -> usize {
        match self {
            Self::Qwen4 => VOCAB_SIZE,
            Self::QwenSmall => 151669,
            Self::Bge => 21128,
            Self::Youtu => 128256,
        }
    }
    fn geometry(self) -> Qwen3Geometry {
        match self {
            Self::Qwen4 => LARGE,
            Self::QwenSmall => crate::qwen3::IMAGE_GEOMETRY,
            Self::Youtu => YOUTU,
            Self::Bge => unreachable!("BERT is bidirectional"),
        }
    }
    fn dtype(self) -> TensorDType {
        match self {
            Self::Bge | Self::Youtu => TensorDType::F32,
            _ => TensorDType::BF16,
        }
    }
    fn from_config(c: &Value) -> Result<Self> {
        let model = match (c["model_type"].as_str(), c["hidden_size"].as_u64()) {
            (Some("qwen3"), Some(2560)) => Self::Qwen4,
            (Some("qwen3"), Some(1024)) => Self::QwenSmall,
            (Some("utu"), Some(2048)) => Self::Youtu,
            (Some("bert"), Some(512)) => Self::Bge,
            _ => anyhow::bail!("Unsupported embedding architecture"),
        };
        ensure!(
            c["vocab_size"] == model.vocab()
                && c["max_position_embeddings"].as_u64().unwrap_or(0) >= model.context() as u64,
            "Invalid vocabulary or context"
        );
        if model == Self::Bge {
            ensure!(
                c["num_hidden_layers"] == 4
                    && c["num_attention_heads"] == 8
                    && c["intermediate_size"] == 2048
                    && c["hidden_act"] == "gelu"
                    && c["type_vocab_size"] == 2
                    && c["layer_norm_eps"].as_f64() == Some(1e-12)
                    && c["position_embedding_type"] == "absolute",
                "Expected BGE-small-zh v1.5"
            );
        } else {
            let g = model.geometry();
            ensure!(
                c["intermediate_size"] == g.intermediate
                    && c["num_hidden_layers"] == g.layers
                    && c["num_attention_heads"] == g.query_heads
                    && c["num_key_value_heads"] == g.kv_heads
                    && c["head_dim"] == g.head_dim
                    && c["rms_norm_eps"].as_f64().map(|x| x as f32) == Some(g.eps)
                    && c["rope_theta"].as_f64().map(|x| x as f32) == Some(g.theta)
                    && c["hidden_act"] == "silu"
                    && c["attention_bias"] == false
                    && c["use_sliding_window"] != true
                    && c["mlp_bias"] != true
                    && c["rope_scaling"].is_null(),
                "Unsupported attention configuration"
            );
        }
        Ok(model)
    }
}

#[derive(Deserialize)]
struct WeightIndex {
    weight_map: BTreeMap<String, String>,
}

/// Holds the file mappings for an BF16 or FP32 Hugging Face checkpoint.
/// The files must remain unchanged while open.
pub type Bf16Weights = NativeWeights;
pub struct NativeWeights {
    model: Model,
    index: WeightIndex,
    shards: BTreeMap<String, Mmap>,
}

impl NativeWeights {
    pub fn open(directory: &Path) -> Result<Self> {
        let model = Model::from_config(&read_json(&directory.join("config.json"))?)?;
        let index_path = directory.join("model.safetensors.index.json");
        let index: WeightIndex = if index_path.exists() {
            read_json(&index_path)?
        } else {
            let file = File::open(directory.join("model.safetensors"))?;
            // SAFETY: read-only, immutable checkpoint.
            let map = unsafe { Mmap::map(&file)? };
            let tensors = SafeTensors::deserialize(&map)?;
            WeightIndex {
                weight_map: tensors
                    .names()
                    .into_iter()
                    .map(|k| (k.to_owned(), "model.safetensors".into()))
                    .collect(),
            }
        };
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
            // SAFETY: a checkpoint is an immutable input for the life of the encoder.
            shards.insert(filename.clone(), unsafe { Mmap::map(&file)? });
        }
        Ok(Self {
            model,
            index,
            shards,
        })
    }

    pub fn encoder(&self) -> Result<EmbeddingEncoder<'_>> {
        EmbeddingEncoder::new(&self.tensors()?, self.model)
    }

    fn tensors(&self) -> Result<NativeTensors<'_>> {
        let shards = self
            .shards
            .iter()
            .map(|(name, mmap)| Ok((name.as_str(), SafeTensors::deserialize(mmap)?)))
            .collect::<Result<_>>()?;
        Ok(NativeTensors {
            model: self.model,
            index: &self.index,
            shards,
        })
    }
}

struct NativeTensors<'a> {
    model: Model,
    index: &'a WeightIndex,
    shards: BTreeMap<&'a str, SafeTensors<'a>>,
}

impl<'a> NativeTensors<'a> {
    fn bytes(&self, name: &str, shape: &[usize]) -> Result<&'a [u8]> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .or_else(|| self.index.weight_map.get(&format!("model.{name}")))
            .with_context(|| format!("Missing tensor '{name}' in weight index"))?;
        let tensors = &self.shards[shard.as_str()];
        let tensor = tensors
            .tensor(name)
            .or_else(|_| tensors.tensor(&format!("model.{name}")))?;
        let dtype = if self.model.dtype() == TensorDType::F32 {
            Dtype::F32
        } else {
            Dtype::BF16
        };
        ensure!(
            tensor.dtype() == dtype && tensor.shape() == shape,
            "Tensor {name}: expected {dtype:?} {shape:?}"
        );
        let bytes = tensor.data();
        ensure!(
            bytes.as_ptr().align_offset(dtype.size()) == 0,
            "Unaligned tensor {name}"
        );
        Ok(bytes)
    }
}

trait ModelTensors<'a> {
    fn table(&self, name: &str, rows: usize, cols: usize) -> Result<(TensorDType, &'a [u8])>;
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Cow<'a, [f32]>>;
    fn norm(&self, name: &str, width: usize) -> Result<Cow<'a, [f32]>> {
        self.floats(name, &[width])
    }
    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<QuantMatrixView<'a>>;

    fn decoder(&self, model: Model) -> Result<Qwen3Encoder<'a>> {
        let geometry = model.geometry();
        let (embed_dtype, embeddings) =
            self.table(INT8_EMBEDDINGS, model.vocab(), geometry.hidden)?;
        let hidden = geometry.hidden;
        let intermediate = geometry.intermediate;
        let head_dim = geometry.head_dim;
        let q = geometry.query_heads * head_dim;
        let kv = geometry.kv_heads * head_dim;
        let mut layers = Vec::with_capacity(geometry.layers);
        for layer in 0..geometry.layers {
            let prefix = format!("layers.{layer}");
            let matrix = |suffix, n, k| self.matrix(&format!("{prefix}.{suffix}.weight"), n, k);
            let norm = |suffix, width| self.norm(&format!("{prefix}.{suffix}.weight"), width);
            layers.push(Qwen3Layer {
                input_ln: norm("input_layernorm", hidden)?,
                qkv: Projection::Split([
                    matrix("self_attn.q_proj", q, hidden)?,
                    matrix("self_attn.k_proj", kv, hidden)?,
                    matrix("self_attn.v_proj", kv, hidden)?,
                ]),
                q_norm: norm("self_attn.q_norm", head_dim)?,
                k_norm: norm("self_attn.k_norm", head_dim)?,
                o_proj: matrix("self_attn.o_proj", hidden, q)?,
                post_ln: norm("post_attention_layernorm", hidden)?,
                gate_up: Projection::Split([
                    matrix("mlp.gate_proj", intermediate, hidden)?,
                    matrix("mlp.up_proj", intermediate, hidden)?,
                ]),
                down_proj: matrix("mlp.down_proj", hidden, intermediate)?,
            });
        }
        let final_norm = self.norm("norm.weight", hidden)?;
        Ok(Qwen3Encoder::new(
            geometry,
            embed_dtype,
            embeddings,
            model.vocab(),
            layers,
            final_norm,
        ))
    }
}

impl<'a> ModelTensors<'a> for NativeTensors<'a> {
    fn table(&self, name: &str, rows: usize, cols: usize) -> Result<(TensorDType, &'a [u8])> {
        Ok((self.model.dtype(), self.bytes(name, &[rows, cols])?))
    }
    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<QuantMatrixView<'a>> {
        Ok(QuantMatrixView {
            dtype: self.model.dtype(),
            n,
            k,
            data: self.bytes(name, &[n, k])?,
        })
    }

    fn floats(&self, name: &str, shape: &[usize]) -> Result<Cow<'a, [f32]>> {
        Ok(as_f32(self.bytes(name, shape)?, self.model.dtype()))
    }
}

struct Packed<'a>(&'a HimgFile, TensorDType);
impl<'a> ModelTensors<'a> for Packed<'a> {
    fn table(&self, name: &str, rows: usize, cols: usize) -> Result<(TensorDType, &'a [u8])> {
        let (meta, data) = self.0.raw_bytes(name)?;
        ensure!(
            meta.shape == [rows, cols] && meta.dtype == TensorDType::EmbQ8,
            "Invalid embedding table"
        );
        Ok((meta.dtype, data))
    }
    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<QuantMatrixView<'a>> {
        let meta = self.0.meta(name)?;
        ensure!(
            meta.shape == [n, k] && meta.dtype == self.1,
            "Invalid packed tensor '{name}': expected [{n}, {k}]"
        );
        self.0.quantized_matrix(name)
    }

    fn floats(&self, name: &str, shape: &[usize]) -> Result<Cow<'a, [f32]>> {
        let (meta, values) = self.0.f32_slice(name)?;
        ensure!(meta.shape == shape, "Wrong shape for {name}");
        Ok(Cow::Borrowed(values))
    }
}

enum Network<'a> {
    Decoder(Qwen3Encoder<'a>),
    Bert(bert::Bert<'a>),
}
pub struct EmbeddingEncoder<'a> {
    model: Model,
    network: Network<'a>,
}
impl<'a> EmbeddingEncoder<'a> {
    fn new(t: &impl ModelTensors<'a>, model: Model) -> Result<Self> {
        let network = match model {
            Model::Bge => Network::Bert(bert::Bert::load(t)?),
            _ => Network::Decoder(t.decoder(model)?),
        };
        Ok(Self { model, network })
    }
    pub fn model(&self) -> Model {
        self.model
    }
    pub fn load_int8(weights: &'a HimgFile) -> Result<Self> {
        Self::load(weights, false)
    }
    pub fn load(weights: &'a HimgFile, int4: bool) -> Result<Self> {
        let id = weights
            .header
            .metadata
            .get("model")
            .and_then(Value::as_str)
            .context("Missing model id")?;
        let model = [Model::Qwen4, Model::QwenSmall, Model::Youtu, Model::Bge]
            .into_iter()
            .find(|m| m.id() == id)
            .context("Unknown model id")?;
        ensure!(
            weights.header.quant_mode == format_id(model, int4),
            "Checkpoint precision mismatch"
        );
        Self::new(
            &Packed(
                weights,
                if int4 {
                    TensorDType::Q4K128
                } else {
                    TensorDType::Q8K128
                },
            ),
            model,
        )
    }
    pub fn embed(&self, ids: &[u32], dimensions: usize) -> Result<Vec<f32>> {
        self.embed_skipping(
            ids,
            dimensions,
            usize::from(self.model == Model::Youtu && ids.first() == Some(&128000)),
        )
    }
    pub fn embed_skipping(&self, ids: &[u32], dimensions: usize, skip: usize) -> Result<Vec<f32>> {
        let width = self.model.dimensions();
        ensure!(
            dimensions == width
                || (matches!(self.model, Model::Qwen4 | Model::QwenSmall)
                    && (32..=width).contains(&dimensions)),
            "Unsupported embedding dimension"
        );
        ensure!(
            skip < ids.len()
                && ids.len() <= self.model.context()
                && ids.iter().all(|&id| (id as usize) < self.model.vocab()),
            "Unsupported input tokens"
        );
        let mut vector = match &self.network {
            Network::Bert(bert) => bert.cls(ids)?,
            Network::Decoder(decoder) => {
                let hidden = decoder.encode(ids)?;
                if self.model == Model::Youtu {
                    // Exclude the BOS and optional query instruction from mean pooling.
                    let mut sums = vec![0.; width];
                    for row in hidden[skip * width..].chunks_exact(width) {
                        for (sum, x) in sums.iter_mut().zip(row) {
                            *sum += x
                        }
                    }
                    sums // L2 normalization cancels the common divisor.
                } else {
                    let start = hidden.len() - width;
                    hidden[start..start + dimensions].to_vec()
                }
            }
        };
        let length = vector
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(
            length.is_finite() && length > 0.0,
            "Embedding has an invalid norm"
        );
        for value in &mut vector {
            *value = (f64::from(*value) / length) as f32;
        }
        Ok(vector)
    }
}

fn format_id(model: Model, int4: bool) -> &'static str {
    match (model, int4) {
        (Model::Qwen4 | Model::QwenSmall, false) => INT8_FORMAT,
        (Model::Qwen4 | Model::QwenSmall, true) => "qwen3-embedding-q4k128",
        (Model::Bge, false) => "bge-q8k128",
        (Model::Bge, true) => "bge-q4k128",
        (Model::Youtu, false) => "youtu-q8k128",
        (Model::Youtu, true) => "youtu-q4k128",
    }
}

pub fn quantize_int8(source: &Bf16Weights, output: &Path) -> Result<()> {
    quantize(source, output, false)
}

pub fn quantize(source: &NativeWeights, output: &Path, int4: bool) -> Result<()> {
    ensure!(
        output.file_name().is_some() && !output.exists(),
        "Output must be a new file"
    );
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let staging = Staging(parent.join(format!(".haidass-quantize-{}-{stamp}", std::process::id())));
    fs::create_dir(&staging.0)?;
    let file = staging.0.join("packed.himg");
    let tensors = source.tensors()?;
    let model = source.model;
    drop(EmbeddingEncoder::new(&tensors, model)?);
    let mut writer = StreamingHimgWriter::create(&file, format_id(model, int4))?;
    writer.set_meta("model", Value::String(model.id().into()));
    // Only persist the tensors used in inference, never unused heads or position ids.
    let shapes = if model == Model::Bge {
        bert::shapes()
    } else {
        tensor_shapes(model).collect()
    };
    for (name, shape) in shapes {
        let bytes = tensors.bytes(&name, &shape)?;
        match shape.as_slice() {
            [rows, cols] if name == INT8_EMBEDDINGS || name == bert::WORDS => {
                let packed = quantize_embedding_table(bytes, *rows, *cols, model.dtype());
                writer.add_raw(&name, TensorDType::EmbQ8, shape, &packed)?;
            }
            [rows, cols] if !name.starts_with("embeddings.") => {
                let w = as_f32(bytes, model.dtype());
                let (dtype, packed) = if int4 {
                    (TensorDType::Q4K128, pack_q4k128(&w, *rows, *cols))
                } else {
                    (TensorDType::Q8K128, pack_q8k128(&w, *rows, *cols))
                };
                writer.add_raw(&name, dtype, shape, &packed)?;
            }
            _ => writer.add_f32(&name, shape, &as_f32(bytes, model.dtype()))?,
        }
    }
    writer.finish()?;
    ensure!(!output.exists(), "An output file already exists");
    fs::rename(file, output)?;
    Ok(())
}

struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tensor_shapes(model: Model) -> impl Iterator<Item = (String, Vec<usize>)> {
    let geometry = model.geometry();
    let h = geometry.hidden;
    let inner = geometry.intermediate;
    let head = geometry.head_dim;
    let q = geometry.query_heads * head;
    let kv = geometry.kv_heads * head;
    let layer = [
        ("input_layernorm", vec![h]),
        ("self_attn.q_proj", vec![q, h]),
        ("self_attn.k_proj", vec![kv, h]),
        ("self_attn.v_proj", vec![kv, h]),
        ("self_attn.q_norm", vec![head]),
        ("self_attn.k_norm", vec![head]),
        ("self_attn.o_proj", vec![h, q]),
        ("post_attention_layernorm", vec![h]),
        ("mlp.gate_proj", vec![inner, h]),
        ("mlp.up_proj", vec![inner, h]),
        ("mlp.down_proj", vec![h, inner]),
    ];
    [
        (INT8_EMBEDDINGS.to_owned(), vec![model.vocab(), h]),
        ("norm.weight".to_owned(), vec![h]),
    ]
    .into_iter()
    .chain((0..geometry.layers).flat_map(move |i| {
        layer
            .clone()
            .into_iter()
            .map(move |(suffix, shape)| (format!("layers.{i}.{suffix}.weight"), shape))
    }))
}

fn quantize_embedding_table(bytes: &[u8], rows: usize, cols: usize, dtype: TensorDType) -> Vec<u8> {
    let size = if dtype == TensorDType::BF16 { 2 } else { 4 };
    let mut output = vec![0; rows * (cols + size_of::<f32>())];
    let (weights, scales) = output.split_at_mut(rows * cols);
    for (chunk, source) in bytes.chunks(256 * cols * size).enumerate() {
        let count = source.len() / (cols * size);
        let start = chunk * 256;
        let packed = pack_emb_q8(&as_f32(source, dtype), count, cols);
        let (q, s) = packed.split_at(count * cols);
        weights[start * cols..(start + count) * cols].copy_from_slice(q);
        scales[start * 4..(start + count) * 4].copy_from_slice(s);
    }
    output
}

fn as_f32(bytes: &[u8], dtype: TensorDType) -> Cow<'_, [f32]> {
    if dtype == TensorDType::F32 {
        return Cow::Borrowed(bytemuck::cast_slice(bytes));
    }
    Cow::Owned(
        bytemuck::cast_slice::<_, u16>(bytes)
            .iter()
            .map(|&bits| f32::from_bits(u32::from(bits) << 16))
            .collect(),
    )
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("Opening {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("Reading {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profiles_and_packed_shapes() {
        for (m, width, vocab, count) in [
            (Model::QwenSmall, 1024, 151669, 28),
            (Model::Youtu, 2048, 128256, 32),
            (Model::Qwen4, 2560, 151665, 36),
        ] {
            let shapes: Vec<_> = tensor_shapes(m).collect();
            assert_eq!(shapes[0].1, [vocab, width]);
            assert_eq!(shapes.len(), 2 + 11 * count);
            assert_ne!(format_id(m, true), format_id(m, false));
        }
        assert_eq!(bert::shapes().len(), 5 + 16 * 4);
        assert_eq!(Model::Bge.context(), 512);
    }
    #[test]
    fn refuse_unrelated_checkpoint() {
        assert!(
            Model::from_config(&serde_json::json!({"model_type":"bert","hidden_size":512}))
                .is_err()
        );
        assert!(
            Model::from_config(
                &serde_json::json!({"model_type":"qwen3","hidden_size":1024,"vocab_size":151936})
            )
            .is_err()
        );
    }
    #[test]
    fn f32_table_chunk_boundary() {
        let data: Vec<_> = (0..513 * 32).map(|i| (i % 79) as f32 / 79.).collect();
        assert_eq!(
            quantize_embedding_table(bytemuck::cast_slice(&data), 513, 32, TensorDType::F32),
            pack_emb_q8(&data, 513, 32)
        );
    }
}
