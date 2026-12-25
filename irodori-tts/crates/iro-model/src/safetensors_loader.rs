use crate::config::{FlowMode, ModelConfig, TextBackboneConfig};
use anyhow::{anyhow, bail, ensure, Context, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::Dtype as StDtype;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDType {
    F32,
    BF16,
    F16,
    I8,
}

impl WeightDType {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::I8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub shape: Vec<usize>,
    pub dtype: WeightDType,
    pub byte_range: Range<usize>,
}

pub enum LogicalWeight<'a> {
    Dense {
        shape: Vec<usize>,
        dtype: WeightDType,
        bytes: &'a [u8],
    },
    /// torchao per-output-channel symmetric INT8 weight-only: `W[o, k] = qdata[o, k] * scale[o]`
    Int8WeightOnly {
        shape: Vec<usize>,
        qdata: &'a [i8],
        scale_bf16: &'a [bf16],
    },
}

/// Owned single-tensor logical weight returned by mmap-free streaming reads (`read_logical_weight_owned`).
pub enum OwnedLogicalWeight {
    Dense {
        shape: Vec<usize>,
        dtype: WeightDType,
        bytes: Vec<u8>,
    },
    Int8WeightOnly {
        shape: Vec<usize>,
        qdata: Vec<i8>,
        scale_bf16: Vec<bf16>,
    },
}

pub struct SafeTensorsCheckpoint {
    pub path: PathBuf,
    file: File,
    mmap: Option<Mmap>,
    data_start: usize,
    tensors: BTreeMap<String, TensorMeta>,
    pub metadata: BTreeMap<String, String>,
    pub model_config: ModelConfig,
    pub text_config: TextBackboneConfig,
    pub flow_mode: FlowMode,
    pub is_int8_wo: bool,
}

impl SafeTensorsCheckpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        let file_len = mmap.len();
        ensure!(file_len >= 8, "safetensors file too short: {}", path.display());
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("header_len overflow"))?;
        ensure!(data_start <= file_len, "safetensors header exceeds file length");
        let header_bytes = mmap[8..data_start].to_vec();
        Self::from_parsed_header(path, file, file_len, &header_bytes, data_start, Some(mmap))
    }

    /// Open a safetensors checkpoint by reading ONLY the JSON header (zero mmap!).
    /// Use with `read_logical_weight_owned` / `read_f32_streaming` / `read_bf16_streaming` /
    /// `read_i8_streaming` / `read_embedding_rows_bf16` to eliminate multi-GB OS WorkingSet spikes.
    pub fn open_header_only(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len() as usize;
        ensure!(file_len >= 8, "safetensors file too short: {}", path.display());
        let mut len_buf = [0u8; 8];
        read_exact_at(&file, 0, &mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("header_len overflow"))?;
        ensure!(data_start <= file_len, "safetensors header exceeds file length");
        let mut header_bytes = vec![0u8; header_len];
        read_exact_at(&file, 8, &mut header_bytes)?;
        Self::from_parsed_header(path, file, file_len, &header_bytes, data_start, None)
    }

    fn from_parsed_header(
        path: &Path,
        file: File,
        file_len: usize,
        header_bytes: &[u8],
        data_start: usize,
        mmap: Option<Mmap>,
    ) -> Result<Self> {
        let header_json: Value = serde_json::from_slice(header_bytes)
            .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let obj = header_json
            .as_object()
            .ok_or_else(|| anyhow!("safetensors header must be a JSON object"))?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype_str = v
                .get("dtype")
                .and_then(|x| x.as_str())
                .ok_or_else(|| anyhow!("missing dtype for {k}"))?;
            let dtype = match dtype_str {
                "F32" => WeightDType::F32,
                "BF16" => WeightDType::BF16,
                "F16" => WeightDType::F16,
                "I8" => WeightDType::I8,
                other => bail!("unsupported safetensors dtype {other} for {k}"),
            };
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|x| x.as_array())
                .ok_or_else(|| anyhow!("missing shape for {k}"))?
                .iter()
                .map(|d| d.as_u64().ok_or_else(|| anyhow!("bad dim for {k}")).map(|n| n as usize))
                .collect::<Result<Vec<_>>>()?;
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| anyhow!("missing data_offsets for {k}"))?;
            ensure!(offs.len() == 2, "bad data_offsets for {k}");
            let start = offs[0].as_u64().ok_or_else(|| anyhow!("bad start for {k}"))? as usize;
            let end = offs[1].as_u64().ok_or_else(|| anyhow!("bad end for {k}"))? as usize;
            let expected_bytes = shape
                .iter()
                .try_fold(dtype.elem_bytes(), |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| anyhow!("shape byte overflow for {k}"))?;
            ensure!(
                end >= start && end - start == expected_bytes && data_start + end <= file_len,
                "invalid byte range for {k}: [{start}, {end}) expected {expected_bytes}"
            );
            tensors.insert(
                k.clone(),
                TensorMeta {
                    shape,
                    dtype,
                    byte_range: (data_start + start)..(data_start + end),
                },
            );
        }

        // Parse embedded ModelConfig & TextBackboneConfig
        let model_config: ModelConfig = if let Some(raw) = metadata.get("config_json") {
            serde_json::from_str(raw).context("parse config_json metadata")?
        } else {
            ModelConfig::default()
        };
        let text_config = if let Some(raw) = metadata.get("text_encoder_config_json") {
            let v: Value = serde_json::from_str(raw).context("parse text_encoder_config_json")?;
            TextBackboneConfig::from_hf_json(&v)
        } else {
            TextBackboneConfig::default()
        };

        // Detect quantization & flow mode from logical structure (zero single-SHA lock!)
        let is_int8_wo = tensors.keys().any(|k| k.ends_with("._weight_qdata"));
        let has_delta_cond = tensors.keys().any(|k| k.starts_with("delta_cond_module."));

        let out_proj_shape = tensors
            .get("out_proj.weight")
            .or_else(|| tensors.get("out_proj._weight_qdata"))
            .map(|m| m.shape.clone())
            .ok_or_else(|| anyhow!("checkpoint missing out_proj.weight"))?;

        let flow_mode = if has_delta_cond || model_config.flow_parameterization == "meanflow" {
            FlowMode::MeanFlow
        } else if out_proj_shape.len() == 2 && out_proj_shape[0] == model_config.latent_dim * 4 {
            FlowMode::Pdd4Step
        } else if out_proj_shape.len() == 2 && out_proj_shape[0] == model_config.latent_dim * 2 {
            FlowMode::Pdd2Step
        } else if out_proj_shape.len() == 2 && out_proj_shape[0] == model_config.latent_dim {
            FlowMode::RfVelocity
        } else {
            bail!(
                "unrecognized out_proj.weight shape {:?} for latent_dim={}",
                out_proj_shape,
                model_config.latent_dim
            );
        };

        // Validate minimal structural invariants
        ensure!(
            model_config.latent_dim == 32 && model_config.model_dim == 1280 && model_config.num_heads == 20,
            "unexpected model dims: latent={}, model={}, heads={}",
            model_config.latent_dim,
            model_config.model_dim,
            model_config.num_heads
        );

        let _ = StDtype::F32; // keep safetensors dependency linked if needed
        Ok(Self {
            path: path.to_path_buf(),
            file,
            mmap,
            data_start,
            tensors,
            metadata,
            model_config,
            text_config,
            flow_mode,
            is_int8_wo,
        })
    }

    /// Unmap the backing safetensors file to immediately release gigabytes of resident host WorkingSet RAM.
    /// Embedding row lookups seamlessly fall back to tiny positional file reads (~30 KiB/call).
    pub fn release_mmap(&mut self) {
        self.mmap = None;
    }

    /// Re-map the backing safetensors file on demand (used when loading optional lazy modules).
    pub fn ensure_mmap(&mut self) -> Result<()> {
        if self.mmap.is_none() {
            let mmap = unsafe { Mmap::map(&self.file) }
                .with_context(|| format!("re-mmap {}", self.path.display()))?;
            self.mmap = Some(mmap);
        }
        Ok(())
    }

    fn mmap_ref(&self) -> Result<&Mmap> {
        self.mmap
            .as_ref()
            .ok_or_else(|| anyhow!("safetensors mmap released for {}; call ensure_mmap() first", self.path.display()))
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn contains_raw(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn raw_meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in {}", self.path.display()))
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&[usize], WeightDType, &[u8])> {
        let m = self.raw_meta(name)?;
        let mm = self.mmap_ref()?;
        Ok((&m.shape, m.dtype, &mm[m.byte_range.clone()]))
    }

    /// Resolve a logical PyTorch parameter name (e.g. `blocks.0.attention.wq.weight`).
    /// For `torchao` INT8-WO checkpoints, automatically maps `prefix.weight` ->
    /// `prefix._weight_qdata` (`I8`) + `prefix._weight_scale` (`BF16`).
    pub fn logical_weight(&self, name: &str) -> Result<LogicalWeight<'_>> {
        let mm = self.mmap_ref()?;
        if let Some(m) = self.tensors.get(name) {
            return Ok(LogicalWeight::Dense {
                shape: m.shape.clone(),
                dtype: m.dtype,
                bytes: &mm[m.byte_range.clone()],
            });
        }
        if let Some(prefix) = name.strip_suffix(".weight") {
            let qname = format!("{prefix}._weight_qdata");
            let sname = format!("{prefix}._weight_scale");
            if let (Some(qm), Some(sm)) = (self.tensors.get(&qname), self.tensors.get(&sname)) {
                ensure!(
                    qm.dtype == WeightDType::I8 && sm.dtype == WeightDType::BF16,
                    "unexpected int8wo dtypes for {name}: {:?} / {:?}",
                    qm.dtype,
                    sm.dtype
                );
                let qbytes = &mm[qm.byte_range.clone()];
                let sbytes = &mm[sm.byte_range.clone()];
                let qdata: &[i8] = bytemuck::cast_slice(qbytes);
                let scale_bf16: &[bf16] = bytemuck::cast_slice(sbytes);
                ensure!(
                    qm.shape.len() == 2 && scale_bf16.len() == qm.shape[0],
                    "shape mismatch for int8wo {name}: q={:?}, scale={:?}",
                    qm.shape,
                    sm.shape
                );
                return Ok(LogicalWeight::Int8WeightOnly {
                    shape: qm.shape.clone(),
                    qdata,
                    scale_bf16,
                });
            }
        }
        bail!("missing logical weight '{name}' in {}", self.path.display())
    }

    /// Read a dense tensor as `Vec<f32>` on CPU (supports F32, BF16, F16, and INT8-WO dequantization).
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        match self.logical_weight(name)? {
            LogicalWeight::Dense { shape, dtype, bytes } => {
                let out = match dtype {
                    WeightDType::F32 => bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    WeightDType::BF16 => bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
                        .collect(),
                    WeightDType::F16 => bytes
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                        .collect(),
                    WeightDType::I8 => bytes.iter().map(|&b| (b as i8) as f32).collect(),
                };
                Ok((shape, out))
            }
            LogicalWeight::Int8WeightOnly {
                shape,
                qdata,
                scale_bf16,
            } => {
                let rows = shape[0];
                let cols = shape[1];
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let s = scale_bf16[r].to_f32();
                    let row_q = &qdata[r * cols..(r + 1) * cols];
                    let row_o = &mut out[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        row_o[c] = (row_q[c] as f32) * s;
                    }
                }
                Ok((shape, out))
            }
        }
    }

    /// Read a dense tensor as `Vec<bf16>` on CPU (dequantizing INT8-WO or converting F32 as needed).
    pub fn read_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<bf16>)> {
        match self.logical_weight(name)? {
            LogicalWeight::Dense { shape, dtype, bytes } => {
                let out = match dtype {
                    WeightDType::BF16 => bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    WeightDType::F32 => bytes
                        .chunks_exact(4)
                        .map(|c| bf16::from_f32(f32::from_le_bytes(c.try_into().unwrap())))
                        .collect(),
                    WeightDType::F16 => bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_f32(half::f16::from_le_bytes(c.try_into().unwrap()).to_f32()))
                        .collect(),
                    WeightDType::I8 => bail!("cannot convert raw I8 tensor '{name}' directly to bf16"),
                };
                Ok((shape, out))
            }
            LogicalWeight::Int8WeightOnly {
                shape,
                qdata,
                scale_bf16,
            } => {
                let rows = shape[0];
                let cols = shape[1];
                let mut out = vec![bf16::ZERO; rows * cols];
                for r in 0..rows {
                    let s = scale_bf16[r].to_f32();
                    let row_q = &qdata[r * cols..(r + 1) * cols];
                    let row_o = &mut out[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        row_o[c] = bf16::from_f32((row_q[c] as f32) * s);
                    }
                }
                Ok((shape, out))
            }
        }
    }

    pub fn read_i8(&self, name: &str) -> Result<(Vec<usize>, Vec<i8>)> {
        let (shape, dtype, bytes) = self.raw_bytes(name)?;
        ensure!(dtype == WeightDType::I8, "expected I8 tensor for {name}, got {dtype:?}");
        Ok((shape.to_vec(), bytes.iter().map(|&b| b as i8).collect()))
    }

    /// Read one raw tensor directly via positional file read (or mmap slice copy if mapped).
    /// Avoids mapping a multi-GB safetensors file into process WorkingSet RAM.
    pub fn read_raw_bytes_owned(&self, name: &str) -> Result<(Vec<usize>, WeightDType, Vec<u8>)> {
        let m = self.raw_meta(name)?;
        let len = m.byte_range.end - m.byte_range.start;
        let bytes = if let Some(ref mm) = self.mmap {
            mm[m.byte_range.clone()].to_vec()
        } else {
            let mut buf = vec![0u8; len];
            read_exact_at(&self.file, m.byte_range.start as u64, &mut buf)?;
            buf
        };
        Ok((m.shape.clone(), m.dtype, bytes))
    }

    /// Read one raw tensor into a caller-owned 4-byte-aligned reusable scratch buffer (`Vec<u32>`).
    /// Eliminates repeated OS `VirtualAlloc`/`VirtualFree` + demand-zero page faults during
    /// streaming layer-by-layer inference (`--low-ram` ModernBERT / speaker_encoder / KV projection).
    /// Returns `(shape, dtype, exact_byte_len)`.
    pub fn read_raw_bytes_into_u32(
        &self,
        name: &str,
        buf: &mut Vec<u32>,
    ) -> Result<(Vec<usize>, WeightDType, usize)> {
        let m = self.raw_meta(name)?;
        let len = m.byte_range.end - m.byte_range.start;
        let words = len.div_ceil(4);
        if buf.len() < words {
            buf.resize(words, 0);
        }
        let dst = &mut bytemuck::cast_slice_mut::<u32, u8>(buf)[..len];
        if let Some(ref mm) = self.mmap {
            dst.copy_from_slice(&mm[m.byte_range.clone()]);
        } else {
            read_exact_at(&self.file, m.byte_range.start as u64, dst)?;
        }
        Ok((m.shape.clone(), m.dtype, len))
    }

    /// Resolve a logical weight without requiring an active mmap (reads only this single tensor from disk).
    pub fn read_logical_weight_owned(&self, name: &str) -> Result<OwnedLogicalWeight> {
        if self.tensors.contains_key(name) {
            let (shape, dtype, bytes) = self.read_raw_bytes_owned(name)?;
            return Ok(OwnedLogicalWeight::Dense { shape, dtype, bytes });
        }
        if let Some(prefix) = name.strip_suffix(".weight") {
            let qname = format!("{prefix}._weight_qdata");
            let sname = format!("{prefix}._weight_scale");
            if self.tensors.contains_key(&qname) && self.tensors.contains_key(&sname) {
                let (qshape, qdtype, qbytes) = self.read_raw_bytes_owned(&qname)?;
                let (sshape, sdtype, sbytes) = self.read_raw_bytes_owned(&sname)?;
                ensure!(
                    qdtype == WeightDType::I8 && sdtype == WeightDType::BF16,
                    "unexpected int8wo dtypes for {name}: {:?} / {:?}",
                    qdtype,
                    sdtype
                );
                let qdata: Vec<i8> = qbytes.into_iter().map(|b| b as i8).collect();
                let scale_bf16: Vec<bf16> = sbytes
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                ensure!(
                    qshape.len() == 2 && scale_bf16.len() == qshape[0],
                    "shape mismatch for int8wo {name}: q={:?}, scale={:?}",
                    qshape,
                    sshape
                );
                return Ok(OwnedLogicalWeight::Int8WeightOnly {
                    shape: qshape,
                    qdata,
                    scale_bf16,
                });
            }
        }
        bail!("missing logical weight '{name}' in {}", self.path.display())
    }

    /// Mmap-free streaming variant of `read_f32`.
    pub fn read_f32_streaming(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        match self.read_logical_weight_owned(name)? {
            OwnedLogicalWeight::Dense { shape, dtype, bytes } => {
                let out = match dtype {
                    WeightDType::F32 => bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    WeightDType::BF16 => bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
                        .collect(),
                    WeightDType::F16 => bytes
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                        .collect(),
                    WeightDType::I8 => bytes.iter().map(|&b| (b as i8) as f32).collect(),
                };
                Ok((shape, out))
            }
            OwnedLogicalWeight::Int8WeightOnly {
                shape,
                qdata,
                scale_bf16,
            } => {
                let rows = shape[0];
                let cols = shape[1];
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let s = scale_bf16[r].to_f32();
                    let row_q = &qdata[r * cols..(r + 1) * cols];
                    let row_o = &mut out[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        row_o[c] = (row_q[c] as f32) * s;
                    }
                }
                Ok((shape, out))
            }
        }
    }

    /// Mmap-free streaming variant of `read_bf16`.
    pub fn read_bf16_streaming(&self, name: &str) -> Result<(Vec<usize>, Vec<bf16>)> {
        match self.read_logical_weight_owned(name)? {
            OwnedLogicalWeight::Dense { shape, dtype, bytes } => {
                let out = match dtype {
                    WeightDType::BF16 => bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    WeightDType::F32 => bytes
                        .chunks_exact(4)
                        .map(|c| bf16::from_f32(f32::from_le_bytes(c.try_into().unwrap())))
                        .collect(),
                    WeightDType::F16 => bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_f32(half::f16::from_le_bytes(c.try_into().unwrap()).to_f32()))
                        .collect(),
                    WeightDType::I8 => bail!("cannot convert raw I8 tensor '{name}' directly to bf16"),
                };
                Ok((shape, out))
            }
            OwnedLogicalWeight::Int8WeightOnly {
                shape,
                qdata,
                scale_bf16,
            } => {
                let rows = shape[0];
                let cols = shape[1];
                let mut out = vec![bf16::ZERO; rows * cols];
                for r in 0..rows {
                    let s = scale_bf16[r].to_f32();
                    let row_q = &qdata[r * cols..(r + 1) * cols];
                    let row_o = &mut out[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        row_o[c] = bf16::from_f32((row_q[c] as f32) * s);
                    }
                }
                Ok((shape, out))
            }
        }
    }

    /// Mmap-free streaming variant of `read_i8`.
    pub fn read_i8_streaming(&self, name: &str) -> Result<(Vec<usize>, Vec<i8>)> {
        let (shape, dtype, bytes) = self.read_raw_bytes_owned(name)?;
        ensure!(dtype == WeightDType::I8, "expected I8 tensor for {name}, got {dtype:?}");
        Ok((shape, bytes.into_iter().map(|b| b as i8).collect()))
    }

    /// Read specific rows of a 2D embedding table without paging in the rest of the checkpoint.
    /// Uses mmap if currently mapped, or lightweight positional file reads when mmap has been released!
    pub fn read_embedding_rows_bf16(&self, name: &str, ids: &[u32]) -> Result<(usize, Vec<bf16>)> {
        let m = self.raw_meta(name)?;
        ensure!(m.shape.len() == 2, "embedding {name} must be 2D");
        let vocab = m.shape[0];
        let dim = m.shape[1];
        let elem_b = m.dtype.elem_bytes();
        let row_bytes = dim * elem_b;
        let base = m.byte_range.start;
        let mut out = Vec::with_capacity(ids.len() * dim);
        let mut row_buf = vec![0u8; row_bytes];

        for &id in ids {
            let idx = id as usize;
            ensure!(idx < vocab, "token id {idx} >= vocab {vocab}");
            let off = base + idx * row_bytes;
            let slice: &[u8] = if let Some(ref mm) = self.mmap {
                &mm[off..off + row_bytes]
            } else {
                read_exact_at(&self.file, off as u64, &mut row_buf)?;
                &row_buf[..]
            };
            match m.dtype {
                WeightDType::F32 => {
                    for c in slice.chunks_exact(4) {
                        out.push(bf16::from_f32(f32::from_le_bytes(c.try_into().unwrap())));
                    }
                }
                WeightDType::BF16 => {
                    for c in slice.chunks_exact(2) {
                        out.push(bf16::from_le_bytes(c.try_into().unwrap()));
                    }
                }
                other => bail!("unsupported embedding dtype {other:?}"),
            }
        }
        Ok((dim, out))
    }

    pub fn data_start(&self) -> usize {
        self.data_start
    }
}

fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<()> {
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;

    while !buf.is_empty() {
        #[cfg(windows)]
        let n = file.seek_read(buf, offset)?;
        #[cfg(unix)]
        let n = file.read_at(buf, offset)?;
        ensure!(n > 0, "unexpected EOF reading safetensors at offset {offset}");
        offset += n as u64;
        let (_, rest) = buf.split_at_mut(n);
        buf = rest;
    }
    Ok(())
}
