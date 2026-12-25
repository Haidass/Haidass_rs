//! Clean-room pure-Rust PyTorch ZIP + Pickle tensor reader.
//! Supports DACVAE `weights.pth` (state_dict + metadata) and standalone `.pt` latent tensors.
//! Only interprets data descriptors — never executes external code.

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::{bf16, f16};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtDType {
    F32,
    F16,
    BF16,
    I64,
    I32,
    U8,
}

impl PtDType {
    fn from_storage_type(s: &str) -> Result<Self> {
        match s {
            "FloatStorage" | "float32" => Ok(Self::F32),
            "HalfStorage" | "float16" => Ok(Self::F16),
            "BFloat16Storage" | "bfloat16" => Ok(Self::BF16),
            "LongStorage" | "int64" => Ok(Self::I64),
            "IntStorage" | "int32" => Ok(Self::I32),
            "ByteStorage" | "uint8" => Ok(Self::U8),
            other => bail!("unsupported PyTorch storage type: {other}"),
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I64 => 8,
            Self::U8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PtTensorDesc {
    pub storage_key: String,
    pub dtype: PtDType,
    pub storage_offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum PyVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<PyVal>),
    List(Vec<PyVal>),
    Dict(Vec<(PyVal, PyVal)>),
    Global(String, String),
    Storage {
        dtype: PtDType,
        key: String,
    },
    Tensor(PtTensorDesc),
    Mark,
}

fn parse_pickle(data: &[u8]) -> Result<PyVal> {
    let mut pos = 0usize;
    let mut stack: Vec<PyVal> = Vec::with_capacity(256);
    let mut memo: BTreeMap<u32, PyVal> = BTreeMap::new();

    let read_u8 = |p: &mut usize| -> Result<u8> {
        ensure!(*p < data.len(), "unexpected EOF in pickle at {}", *p);
        let b = data[*p];
        *p += 1;
        Ok(b)
    };
    let read_bytes = |p: &mut usize, n: usize| -> Result<&[u8]> {
        ensure!(*p + n <= data.len(), "unexpected EOF reading {n} bytes at {}", *p);
        let s = &data[*p..*p + n];
        *p += n;
        Ok(s)
    };
    let read_line = |p: &mut usize| -> Result<String> {
        let start = *p;
        while *p < data.len() && data[*p] != b'\n' {
            *p += 1;
        }
        ensure!(*p < data.len(), "unterminated line in pickle");
        let s = std::str::from_utf8(&data[start..*p])?.to_string();
        *p += 1;
        Ok(s)
    };

    let pop_mark = |stack: &mut Vec<PyVal>| -> Result<Vec<PyVal>> {
        let idx = stack
            .iter()
            .rposition(|v| matches!(v, PyVal::Mark))
            .ok_or_else(|| anyhow!("missing MARK on pickle stack"))?;
        let items = stack.drain(idx + 1..).collect();
        stack.pop(); // remove Mark
        Ok(items)
    };

    while pos < data.len() {
        let op = read_u8(&mut pos)?;
        match op {
            0x80 => {
                // PROTO
                let _ver = read_u8(&mut pos)?;
            }
            0x95 => {
                // FRAME (protocol 4)
                let _ = read_bytes(&mut pos, 8)?;
            }
            b'.' => {
                // STOP
                return stack.pop().ok_or_else(|| anyhow!("empty pickle stack at STOP"));
            }
            b'(' => stack.push(PyVal::Mark),
            b'N' => stack.push(PyVal::None),
            0x88 => stack.push(PyVal::Bool(true)),  // NEWTRUE
            0x89 => stack.push(PyVal::Bool(false)), // NEWFALSE
            b'K' => {
                // BININT1
                let v = read_u8(&mut pos)? as i64;
                stack.push(PyVal::Int(v));
            }
            b'M' => {
                // BININT2
                let b = read_bytes(&mut pos, 2)?;
                stack.push(PyVal::Int(u16::from_le_bytes(b.try_into().unwrap()) as i64));
            }
            b'J' => {
                // BININT
                let b = read_bytes(&mut pos, 4)?;
                stack.push(PyVal::Int(i32::from_le_bytes(b.try_into().unwrap()) as i64));
            }
            0x8a => {
                // LONG1
                let n = read_u8(&mut pos)? as usize;
                let b = read_bytes(&mut pos, n)?;
                let mut val: i64 = if !b.is_empty() && (b[n - 1] & 0x80) != 0 { -1 } else { 0 };
                for (i, &byte) in b.iter().enumerate() {
                    if i < 8 {
                        val = (val & !(0xffi64 << (i * 8))) | ((byte as i64) << (i * 8));
                    }
                }
                stack.push(PyVal::Int(val));
            }
            b'G' => {
                // BINFLOAT (big-endian IEEE754 f64)
                let b = read_bytes(&mut pos, 8)?;
                stack.push(PyVal::Float(f64::from_be_bytes(b.try_into().unwrap())));
            }
            b'X' => {
                // BINUNICODE
                let len = u32::from_le_bytes(read_bytes(&mut pos, 4)?.try_into().unwrap()) as usize;
                let s = std::str::from_utf8(read_bytes(&mut pos, len)?)?.to_string();
                stack.push(PyVal::Str(s));
            }
            0x8c => {
                // SHORT_BINUNICODE
                let len = read_u8(&mut pos)? as usize;
                let s = std::str::from_utf8(read_bytes(&mut pos, len)?)?.to_string();
                stack.push(PyVal::Str(s));
            }
            b'c' => {
                // GLOBAL
                let module = read_line(&mut pos)?;
                let name = read_line(&mut pos)?;
                stack.push(PyVal::Global(module, name));
            }
            0x93 => {
                // STACK_GLOBAL
                let name = match stack.pop() {
                    Some(PyVal::Str(s)) => s,
                    other => bail!("STACK_GLOBAL bad name: {other:?}"),
                };
                let module = match stack.pop() {
                    Some(PyVal::Str(s)) => s,
                    other => bail!("STACK_GLOBAL bad module: {other:?}"),
                };
                stack.push(PyVal::Global(module, name));
            }
            b')' => stack.push(PyVal::Tuple(Vec::new())), // EMPTY_TUPLE
            0x85 => {
                // TUPLE1
                let a = stack.pop().ok_or_else(|| anyhow!("TUPLE1 underflow"))?;
                stack.push(PyVal::Tuple(vec![a]));
            }
            0x86 => {
                // TUPLE2
                let b = stack.pop().ok_or_else(|| anyhow!("TUPLE2 underflow"))?;
                let a = stack.pop().ok_or_else(|| anyhow!("TUPLE2 underflow"))?;
                stack.push(PyVal::Tuple(vec![a, b]));
            }
            0x87 => {
                // TUPLE3
                let c = stack.pop().ok_or_else(|| anyhow!("TUPLE3 underflow"))?;
                let b = stack.pop().ok_or_else(|| anyhow!("TUPLE3 underflow"))?;
                let a = stack.pop().ok_or_else(|| anyhow!("TUPLE3 underflow"))?;
                stack.push(PyVal::Tuple(vec![a, b, c]));
            }
            b't' => {
                // TUPLE
                let items = pop_mark(&mut stack)?;
                stack.push(PyVal::Tuple(items));
            }
            b']' => stack.push(PyVal::List(Vec::new())), // EMPTY_LIST
            b'}' => stack.push(PyVal::Dict(Vec::new())), // EMPTY_DICT
            b'a' => {
                // APPEND
                let v = stack.pop().ok_or_else(|| anyhow!("APPEND underflow"))?;
                if let Some(PyVal::List(list)) = stack.last_mut() {
                    list.push(v);
                } else {
                    bail!("APPEND target is not List");
                }
            }
            b'e' => {
                // APPENDS
                let items = pop_mark(&mut stack)?;
                if let Some(PyVal::List(list)) = stack.last_mut() {
                    list.extend(items);
                } else {
                    bail!("APPENDS target is not List");
                }
            }
            b's' => {
                // SETITEM
                let v = stack.pop().ok_or_else(|| anyhow!("SETITEM underflow"))?;
                let k = stack.pop().ok_or_else(|| anyhow!("SETITEM underflow"))?;
                if let Some(PyVal::Dict(d)) = stack.last_mut() {
                    d.push((k, v));
                } else {
                    bail!("SETITEM target is not Dict");
                }
            }
            b'u' => {
                // SETITEMS
                let items = pop_mark(&mut stack)?;
                ensure!(items.len() % 2 == 0, "SETITEMS odd item count");
                if let Some(PyVal::Dict(d)) = stack.last_mut() {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        d.push((k, v));
                    }
                } else {
                    bail!("SETITEMS target is not Dict");
                }
            }
            b'q' => {
                // BINPUT
                let id = read_u8(&mut pos)? as u32;
                let top = stack.last().ok_or_else(|| anyhow!("BINPUT empty"))?.clone();
                memo.insert(id, top);
            }
            b'r' => {
                // LONG_BINPUT
                let id = u32::from_le_bytes(read_bytes(&mut pos, 4)?.try_into().unwrap());
                let top = stack.last().ok_or_else(|| anyhow!("LONG_BINPUT empty"))?.clone();
                memo.insert(id, top);
            }
            0x94 => {
                // MEMOIZE
                let id = memo.len() as u32;
                let top = stack.last().ok_or_else(|| anyhow!("MEMOIZE empty"))?.clone();
                memo.insert(id, top);
            }
            b'h' => {
                // BINGET
                let id = read_u8(&mut pos)? as u32;
                let v = memo.get(&id).ok_or_else(|| anyhow!("BINGET missing {id}"))?.clone();
                stack.push(v);
            }
            b'j' => {
                // LONG_BINGET
                let id = u32::from_le_bytes(read_bytes(&mut pos, 4)?.try_into().unwrap());
                let v = memo.get(&id).ok_or_else(|| anyhow!("LONG_BINGET missing {id}"))?.clone();
                stack.push(v);
            }
            b'Q' => {
                // BINPERSID: PyTorch storage tuple ('storage', storage_class, key, location, numel)
                let pid = stack.pop().ok_or_else(|| anyhow!("BINPERSID underflow"))?;
                match pid {
                    PyVal::Tuple(ref elems) if elems.len() >= 3 => {
                        let st_name = match &elems[1] {
                            PyVal::Global(_, name) => name.as_str(),
                            PyVal::Str(s) => s.as_str(),
                            other => bail!("unexpected storage class in BINPERSID: {other:?}"),
                        };
                        let key = match &elems[2] {
                            PyVal::Str(s) => s.clone(),
                            PyVal::Int(i) => i.to_string(),
                            other => bail!("unexpected storage key in BINPERSID: {other:?}"),
                        };
                        let dtype = PtDType::from_storage_type(st_name)?;
                        stack.push(PyVal::Storage { dtype, key });
                    }
                    other => bail!("unsupported BINPERSID payload: {other:?}"),
                }
            }
            b'R' => {
                // REDUCE(func, args_tuple)
                let args = stack.pop().ok_or_else(|| anyhow!("REDUCE args underflow"))?;
                let func = stack.pop().ok_or_else(|| anyhow!("REDUCE func underflow"))?;
                match (&func, args) {
                    (PyVal::Global(m, f), PyVal::Tuple(elems))
                        if (m == "torch._utils" && f.starts_with("_rebuild_tensor")) =>
                    {
                        // _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks)
                        ensure!(elems.len() >= 4, "_rebuild_tensor args too short");
                        let (dtype, storage_key) = match &elems[0] {
                            PyVal::Storage { dtype, key } => (*dtype, key.clone()),
                            other => bail!("expected Storage in _rebuild_tensor, got {other:?}"),
                        };
                        let storage_offset = match elems[1] {
                            PyVal::Int(n) if n >= 0 => n as usize,
                            _ => bail!("bad storage_offset"),
                        };
                        let shape = parse_int_tuple(&elems[2])?;
                        let strides = parse_int_tuple(&elems[3])?;
                        stack.push(PyVal::Tensor(PtTensorDesc {
                            storage_key,
                            dtype,
                            storage_offset,
                            shape,
                            strides,
                        }));
                    }
                    (PyVal::Global(m, f), PyVal::Tuple(elems))
                        if m == "collections" && f == "OrderedDict" =>
                    {
                        if elems.is_empty() {
                            stack.push(PyVal::Dict(Vec::new()));
                        } else if let PyVal::List(pairs) = &elems[0] {
                            let mut d = Vec::new();
                            for p in pairs {
                                if let PyVal::Tuple(kv) = p {
                                    if kv.len() == 2 {
                                        d.push((kv[0].clone(), kv[1].clone()));
                                    }
                                }
                            }
                            stack.push(PyVal::Dict(d));
                        } else {
                            stack.push(PyVal::Dict(Vec::new()));
                        }
                    }
                    (PyVal::Global(_, _), _) => {
                        // Benign metadata helper (e.g. _rebuild_parameter, codecs.encode, etc.)
                        stack.push(PyVal::None);
                    }
                    _ => stack.push(PyVal::None),
                }
            }
            b'b' => {
                // BUILD(obj, state) — ignore extra tensor/OrderedDict metadata dicts safely
                let _state = stack.pop().ok_or_else(|| anyhow!("BUILD state underflow"))?;
                if stack.is_empty() {
                    bail!("BUILD target underflow");
                }
            }
            other => bail!("unsupported pickle opcode 0x{other:02x} at byte {}", pos - 1),
        }
    }
    bail!("pickle ended without STOP")
}

fn parse_int_tuple(v: &PyVal) -> Result<Vec<usize>> {
    match v {
        PyVal::Tuple(items) | PyVal::List(items) => items
            .iter()
            .map(|x| match x {
                PyVal::Int(n) if *n >= 0 => Ok(*n as usize),
                other => bail!("expected non-negative int in shape/stride, got {other:?}"),
            })
            .collect(),
        other => bail!("expected tuple/list for shape/stride, got {other:?}"),
    }
}

pub struct PtArchive {
    prefix: String,
    tensors: BTreeMap<String, PtTensorDesc>,
    storages: BTreeMap<String, Vec<u8>>,
}

impl PtArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut zip = ZipArchive::new(file).with_context(|| format!("open zip {}", path.display()))?;

        let mut pkl_name = None;
        for i in 0..zip.len() {
            let name = zip.by_index(i)?.name().to_string();
            if name.ends_with("/data.pkl") || name == "data.pkl" {
                pkl_name = Some(name);
                break;
            }
        }
        let pkl_name = pkl_name.ok_or_else(|| anyhow!("no data.pkl in {}", path.display()))?;
        let prefix = pkl_name
            .strip_suffix("data.pkl")
            .unwrap_or("")
            .to_string();

        let mut pkl_bytes = Vec::new();
        zip.by_name(&pkl_name)?.read_to_end(&mut pkl_bytes)?;
        let root = parse_pickle(&pkl_bytes).with_context(|| format!("parse {pkl_name}"))?;

        let mut tensors = BTreeMap::new();
        match root {
            PyVal::Tensor(desc) => {
                tensors.insert("tensor".to_string(), desc);
            }
            PyVal::Dict(entries) => {
                // Check if top-level has "state_dict"
                let mut found_sd = false;
                for (k, v) in &entries {
                    if matches!(k, PyVal::Str(s) if s == "state_dict") {
                        if let PyVal::Dict(sd) = v {
                            for (tk, tv) in sd {
                                if let (PyVal::Str(name), PyVal::Tensor(desc)) = (tk, tv) {
                                    tensors.insert(name.clone(), desc.clone());
                                }
                            }
                            found_sd = true;
                        }
                    }
                }
                if !found_sd {
                    for (k, v) in entries {
                        if let (PyVal::Str(name), PyVal::Tensor(desc)) = (k, v) {
                            tensors.insert(name, desc);
                        }
                    }
                }
            }
            other => bail!("unexpected root pickle object in {}: {other:?}", path.display()),
        }

        // Load only referenced storage entries
        let mut storages = BTreeMap::new();
        for desc in tensors.values() {
            if storages.contains_key(&desc.storage_key) {
                continue;
            }
            let entry_name = format!("{prefix}data/{}", desc.storage_key);
            let mut buf = Vec::new();
            zip.by_name(&entry_name)
                .with_context(|| format!("missing zip storage {entry_name}"))?
                .read_to_end(&mut buf)?;
            storages.insert(desc.storage_key.clone(), buf);
        }

        Ok(Self {
            prefix,
            tensors,
            storages,
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn desc(&self, name: &str) -> Result<&PtTensorDesc> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in PyTorch archive ({})", self.prefix))
    }

    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let desc = self.desc(name)?;
        let raw = self
            .storages
            .get(&desc.storage_key)
            .ok_or_else(|| anyhow!("missing storage {}", desc.storage_key))?;
        let numel: usize = desc.shape.iter().product();
        let eb = desc.dtype.elem_bytes();
        let is_contig = is_row_major_contiguous(&desc.shape, &desc.strides);

        let read_at = |elem_idx: usize| -> Result<f32> {
            let b = elem_idx * eb;
            ensure!(b + eb <= raw.len(), "storage OOB in {name}");
            Ok(match desc.dtype {
                PtDType::F32 => f32::from_le_bytes(raw[b..b + 4].try_into().unwrap()),
                PtDType::BF16 => bf16::from_le_bytes(raw[b..b + 2].try_into().unwrap()).to_f32(),
                PtDType::F16 => f16::from_le_bytes(raw[b..b + 2].try_into().unwrap()).to_f32(),
                PtDType::I64 => i64::from_le_bytes(raw[b..b + 8].try_into().unwrap()) as f32,
                PtDType::I32 => i32::from_le_bytes(raw[b..b + 4].try_into().unwrap()) as f32,
                PtDType::U8 => raw[b] as f32,
            })
        };

        let mut out = Vec::with_capacity(numel);
        if is_contig {
            for i in 0..numel {
                out.push(read_at(desc.storage_offset + i)?);
            }
        } else {
            let ndim = desc.shape.len();
            let mut coords = vec![0usize; ndim];
            for _ in 0..numel {
                let mut elem_idx = desc.storage_offset;
                for d in 0..ndim {
                    elem_idx += coords[d] * desc.strides[d];
                }
                out.push(read_at(elem_idx)?);
                for d in (0..ndim).rev() {
                    coords[d] += 1;
                    if coords[d] < desc.shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
        }
        Ok((desc.shape.clone(), out))
    }

    pub fn read_first_f32(&self) -> Result<(Vec<usize>, Vec<f32>)> {
        let key = self
            .tensors
            .keys()
            .next()
            .ok_or_else(|| anyhow!("PyTorch archive contains no tensors"))?
            .clone();
        self.read_f32(&key)
    }
}

/// Streaming index-only PyTorch ZIP reader: parses only `data.pkl` at open time
/// (~few hundred KiB) and decompresses one tensor storage on demand per `read_f32` call,
/// avoiding holding the entire 430 MiB archive in RAM at once.
pub struct PtArchiveReader {
    prefix: String,
    tensors: BTreeMap<String, PtTensorDesc>,
    zip: ZipArchive<File>,
}

impl PtArchiveReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut zip = ZipArchive::new(file).with_context(|| format!("open zip {}", path.display()))?;

        let mut pkl_name = None;
        for i in 0..zip.len() {
            let name = zip.by_index(i)?.name().to_string();
            if name.ends_with("/data.pkl") || name == "data.pkl" {
                pkl_name = Some(name);
                break;
            }
        }
        let pkl_name = pkl_name.ok_or_else(|| anyhow!("no data.pkl in {}", path.display()))?;
        let prefix = pkl_name
            .strip_suffix("data.pkl")
            .unwrap_or("")
            .to_string();

        let mut pkl_bytes = Vec::new();
        zip.by_name(&pkl_name)?.read_to_end(&mut pkl_bytes)?;
        let root = parse_pickle(&pkl_bytes).with_context(|| format!("parse {pkl_name}"))?;

        let mut tensors = BTreeMap::new();
        match root {
            PyVal::Tensor(desc) => {
                tensors.insert("tensor".to_string(), desc);
            }
            PyVal::Dict(entries) => {
                let mut found_sd = false;
                for (k, v) in &entries {
                    if matches!(k, PyVal::Str(s) if s == "state_dict") {
                        if let PyVal::Dict(sd) = v {
                            for (tk, tv) in sd {
                                if let (PyVal::Str(name), PyVal::Tensor(desc)) = (tk, tv) {
                                    tensors.insert(name.clone(), desc.clone());
                                }
                            }
                            found_sd = true;
                        }
                    }
                }
                if !found_sd {
                    for (k, v) in entries {
                        if let (PyVal::Str(name), PyVal::Tensor(desc)) = (k, v) {
                            tensors.insert(name, desc);
                        }
                    }
                }
            }
            other => bail!("unexpected root pickle object in {}: {other:?}", path.display()),
        }

        Ok(Self {
            prefix,
            tensors,
            zip,
        })
    }

    pub fn desc(&self, name: &str) -> Result<&PtTensorDesc> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor '{name}' in PyTorch archive ({})", self.prefix))
    }

    pub fn read_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let desc = self.desc(name)?.clone();
        let entry_name = format!("{}data/{}", self.prefix, desc.storage_key);
        let mut raw = Vec::new();
        self.zip
            .by_name(&entry_name)
            .with_context(|| format!("missing zip storage {entry_name}"))?
            .read_to_end(&mut raw)?;

        let numel: usize = desc.shape.iter().product();
        let eb = desc.dtype.elem_bytes();
        let is_contig = is_row_major_contiguous(&desc.shape, &desc.strides);

        if is_contig && desc.dtype == PtDType::F32 {
            let byte_off = desc.storage_offset * 4;
            let byte_len = numel * 4;
            ensure!(byte_off + byte_len <= raw.len(), "storage OOB in {name}");
            let mut out = vec![0.0f32; numel];
            let slice = &raw[byte_off..byte_off + byte_len];
            for (dst, chunk) in out.iter_mut().zip(slice.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            return Ok((desc.shape, out));
        }

        let read_at = |elem_idx: usize| -> Result<f32> {
            let b = elem_idx * eb;
            ensure!(b + eb <= raw.len(), "storage OOB in {name}");
            Ok(match desc.dtype {
                PtDType::F32 => f32::from_le_bytes(raw[b..b + 4].try_into().unwrap()),
                PtDType::BF16 => bf16::from_le_bytes(raw[b..b + 2].try_into().unwrap()).to_f32(),
                PtDType::F16 => f16::from_le_bytes(raw[b..b + 2].try_into().unwrap()).to_f32(),
                PtDType::I64 => i64::from_le_bytes(raw[b..b + 8].try_into().unwrap()) as f32,
                PtDType::I32 => i32::from_le_bytes(raw[b..b + 4].try_into().unwrap()) as f32,
                PtDType::U8 => raw[b] as f32,
            })
        };

        let mut out = Vec::with_capacity(numel);
        if is_contig {
            for i in 0..numel {
                out.push(read_at(desc.storage_offset + i)?);
            }
        } else {
            let ndim = desc.shape.len();
            let mut coords = vec![0usize; ndim];
            for _ in 0..numel {
                let mut elem_idx = desc.storage_offset;
                for d in 0..ndim {
                    elem_idx += coords[d] * desc.strides[d];
                }
                out.push(read_at(elem_idx)?);
                for d in (0..ndim).rev() {
                    coords[d] += 1;
                    if coords[d] < desc.shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
        }
        Ok((desc.shape, out))
    }
}

fn is_row_major_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1usize;
    for (&dim, &st) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && st != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}
