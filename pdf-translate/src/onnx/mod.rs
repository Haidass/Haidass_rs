//! Pure-Rust ONNX protobuf parser and CPU execution engine for DocLayout-YOLO.

pub mod engine;
pub mod gemm;
pub mod tensor;

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;

pub use engine::CompiledGraph;
pub use tensor::{Tensor, TensorData};

#[derive(Debug, Clone)]
pub enum AttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(Tensor),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, AttrValue>,
}

impl OnnxNode {
    pub fn attr_int(&self, key: &str, default: i64) -> i64 {
        match self.attrs.get(key) {
            Some(AttrValue::Int(v)) => *v,
            _ => default,
        }
    }

    pub fn attr_float(&self, key: &str, default: f32) -> f32 {
        match self.attrs.get(key) {
            Some(AttrValue::Float(v)) => *v,
            _ => default,
        }
    }

    pub fn attr_str(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(AttrValue::String(v)) => Some(v.as_str()),
            _ => None,
        }
    }

    pub fn attr_ints(&self, key: &str) -> Option<&[i64]> {
        match self.attrs.get(key) {
            Some(AttrValue::Ints(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn attr_tensor(&self, key: &str) -> Option<&Tensor> {
        match self.attrs.get(key) {
            Some(AttrValue::Tensor(v)) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct OnnxModel {
    pub metadata: HashMap<String, String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub initializers: HashMap<String, Tensor>,
    pub nodes: Vec<OnnxNode>,
}

impl OnnxModel {
    pub fn from_file(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("cannot open ONNX model {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("cannot memory-map ONNX model {}", path.display()))?;
        Self::from_bytes(&mmap)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut metadata = HashMap::new();
        let mut graph_slice: Option<&[u8]> = None;

        for item in ProtoIter::new(bytes) {
            let (field, wire, payload) = item?;
            match (field, wire) {
                (7, Wire::Bytes) => graph_slice = Some(payload.as_bytes()?),
                (14, Wire::Bytes) => {
                    let (k, v) = parse_string_pair(payload.as_bytes()?)?;
                    metadata.insert(k, v);
                }
                _ => {}
            }
        }

        let graph_bytes = graph_slice.ok_or_else(|| anyhow!("ONNX model missing GraphProto"))?;
        let (inputs, outputs, initializers, nodes) = parse_graph(graph_bytes)?;
        Ok(Self {
            metadata,
            inputs,
            outputs,
            initializers,
            nodes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wire {
    Varint,
    Fixed64,
    Bytes,
    Fixed32,
}

#[derive(Debug, Clone, Copy)]
enum Payload<'a> {
    Varint(u64),
    Fixed64(&'a [u8]),
    Bytes(&'a [u8]),
    Fixed32(&'a [u8]),
}

impl<'a> Payload<'a> {
    fn as_varint(self) -> Result<u64> {
        match self {
            Payload::Varint(v) => Ok(v),
            _ => bail!("expected protobuf varint"),
        }
    }

    fn as_bytes(self) -> Result<&'a [u8]> {
        match self {
            Payload::Bytes(b) => Ok(b),
            _ => bail!("expected protobuf length-delimited bytes"),
        }
    }

    fn as_f32(self) -> Result<f32> {
        match self {
            Payload::Fixed32(b) => Ok(f32::from_le_bytes(b.try_into().unwrap())),
            _ => bail!("expected protobuf fixed32"),
        }
    }

    fn as_f64(self) -> Result<f64> {
        match self {
            Payload::Fixed64(b) => Ok(f64::from_le_bytes(b.try_into().unwrap())),
            _ => bail!("expected protobuf fixed64"),
        }
    }
}

struct ProtoIter<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoIter<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
}

impl<'a> Iterator for ProtoIter<'a> {
    type Item = Result<(u32, Wire, Payload<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.buf.len() {
            return None;
        }
        Some(self.read_field())
    }
}

impl<'a> ProtoIter<'a> {
    fn read_varint(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            ensure!(self.pos < self.buf.len(), "truncated protobuf varint");
            let b = self.buf[self.pos];
            self.pos += 1;
            result |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            ensure!(shift < 64, "protobuf varint overflow");
        }
    }

    fn read_field(&mut self) -> Result<(u32, Wire, Payload<'a>)> {
        let tag = self.read_varint()?;
        let field = (tag >> 3) as u32;
        let wire_num = (tag & 7) as u32;
        match wire_num {
            0 => {
                let v = self.read_varint()?;
                Ok((field, Wire::Varint, Payload::Varint(v)))
            }
            1 => {
                ensure!(self.pos + 8 <= self.buf.len(), "truncated fixed64");
                let slice = &self.buf[self.pos..self.pos + 8];
                self.pos += 8;
                Ok((field, Wire::Fixed64, Payload::Fixed64(slice)))
            }
            2 => {
                let len = self.read_varint()? as usize;
                ensure!(
                    self.pos + len <= self.buf.len(),
                    "truncated length-delimited field"
                );
                let slice = &self.buf[self.pos..self.pos + len];
                self.pos += len;
                Ok((field, Wire::Bytes, Payload::Bytes(slice)))
            }
            5 => {
                ensure!(self.pos + 4 <= self.buf.len(), "truncated fixed32");
                let slice = &self.buf[self.pos..self.pos + 4];
                self.pos += 4;
                Ok((field, Wire::Fixed32, Payload::Fixed32(slice)))
            }
            other => bail!("unsupported protobuf wire type {other}"),
        }
    }
}

fn read_packed_varints(buf: &[u8]) -> Result<Vec<i64>> {
    let mut iter = ProtoIter::new(buf);
    let mut out = Vec::new();
    while iter.pos < buf.len() {
        out.push(iter.read_varint()? as i64);
    }
    Ok(out)
}

fn parse_string_pair(buf: &[u8]) -> Result<(String, String)> {
    let mut key = String::new();
    let mut val = String::new();
    for item in ProtoIter::new(buf) {
        let (field, _, payload) = item?;
        match field {
            1 => key = String::from_utf8_lossy(payload.as_bytes()?).into_owned(),
            2 => val = String::from_utf8_lossy(payload.as_bytes()?).into_owned(),
            _ => {}
        }
    }
    Ok((key, val))
}

fn parse_value_info_name(buf: &[u8]) -> Result<String> {
    for item in ProtoIter::new(buf) {
        let (field, _, payload) = item?;
        if field == 1 {
            return Ok(String::from_utf8_lossy(payload.as_bytes()?).into_owned());
        }
    }
    Ok(String::new())
}

fn parse_graph(
    buf: &[u8],
) -> Result<(Vec<String>, Vec<String>, HashMap<String, Tensor>, Vec<OnnxNode>)> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut initializers = HashMap::new();
    let mut nodes = Vec::new();

    for item in ProtoIter::new(buf) {
        let (field, wire, payload) = item?;
        if wire != Wire::Bytes {
            continue;
        }
        let b = payload.as_bytes()?;
        match field {
            1 => nodes.push(parse_node(b)?),
            5 => {
                let (name, tensor) = parse_tensor(b)?;
                initializers.insert(name, tensor);
            }
            11 => inputs.push(parse_value_info_name(b)?),
            12 => outputs.push(parse_value_info_name(b)?),
            _ => {}
        }
    }

    // Filter out graph inputs that are also initializers (legacy ONNX convention).
    inputs.retain(|name| !initializers.contains_key(name));
    Ok((inputs, outputs, initializers, nodes))
}

fn parse_node(buf: &[u8]) -> Result<OnnxNode> {
    let mut op_type = String::new();
    let mut name = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attrs = HashMap::new();

    for item in ProtoIter::new(buf) {
        let (field, _, payload) = item?;
        match field {
            1 => inputs.push(String::from_utf8_lossy(payload.as_bytes()?).into_owned()),
            2 => outputs.push(String::from_utf8_lossy(payload.as_bytes()?).into_owned()),
            3 => name = String::from_utf8_lossy(payload.as_bytes()?).into_owned(),
            4 => op_type = String::from_utf8_lossy(payload.as_bytes()?).into_owned(),
            5 => {
                let (k, v) = parse_attribute(payload.as_bytes()?)?;
                attrs.insert(k, v);
            }
            _ => {}
        }
    }

    Ok(OnnxNode {
        op_type,
        name,
        inputs,
        outputs,
        attrs,
    })
}

fn parse_attribute(buf: &[u8]) -> Result<(String, AttrValue)> {
    let mut name = String::new();
    let mut attr_type = 0u64;
    let mut f_val: Option<f32> = None;
    let mut i_val: Option<i64> = None;
    let mut s_val: Option<String> = None;
    let mut t_val: Option<Tensor> = None;
    let mut floats = Vec::new();
    let mut ints = Vec::new();
    let mut strings = Vec::new();

    for item in ProtoIter::new(buf) {
        let (field, wire, payload) = item?;
        match field {
            1 => name = String::from_utf8_lossy(payload.as_bytes()?).into_owned(),
            2 => f_val = Some(payload.as_f32()?),
            3 => i_val = Some(payload.as_varint()? as i64),
            4 => s_val = Some(String::from_utf8_lossy(payload.as_bytes()?).into_owned()),
            5 => {
                let (_, tensor) = parse_tensor(payload.as_bytes()?)?;
                t_val = Some(tensor);
            }
            7 => {
                if wire == Wire::Bytes {
                    let b = payload.as_bytes()?;
                    for chunk in b.chunks_exact(4) {
                        floats.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                } else {
                    floats.push(payload.as_f32()?);
                }
            }
            8 => {
                if wire == Wire::Bytes {
                    ints.extend(read_packed_varints(payload.as_bytes()?)?);
                } else {
                    ints.push(payload.as_varint()? as i64);
                }
            }
            9 => strings.push(String::from_utf8_lossy(payload.as_bytes()?).into_owned()),
            20 => attr_type = payload.as_varint()?,
            _ => {}
        }
    }

    // ONNX AttributeType enum: 1=FLOAT, 2=INT, 3=STRING, 4=TENSOR, 6=FLOATS, 7=INTS, 8=STRINGS
    let val = match attr_type {
        1 => AttrValue::Float(f_val.unwrap_or(0.0)),
        2 => AttrValue::Int(i_val.unwrap_or(0)),
        3 => AttrValue::String(s_val.unwrap_or_default()),
        4 => AttrValue::Tensor(t_val.ok_or_else(|| anyhow!("missing tensor attr {name}"))?),
        6 => AttrValue::Floats(floats),
        7 => AttrValue::Ints(ints),
        8 => AttrValue::Strings(strings),
        _ => {
            if let Some(t) = t_val {
                AttrValue::Tensor(t)
            } else if !ints.is_empty() {
                AttrValue::Ints(ints)
            } else if !floats.is_empty() {
                AttrValue::Floats(floats)
            } else if !strings.is_empty() {
                AttrValue::Strings(strings)
            } else if let Some(s) = s_val {
                AttrValue::String(s)
            } else if let Some(i) = i_val {
                AttrValue::Int(i)
            } else if let Some(f) = f_val {
                AttrValue::Float(f)
            } else {
                AttrValue::Int(0)
            }
        }
    };

    Ok((name, val))
}

fn parse_tensor(buf: &[u8]) -> Result<(String, Tensor)> {
    let mut dims = Vec::new();
    let mut data_type = 0u64;
    let mut name = String::new();
    let mut raw_data: Option<&[u8]> = None;
    let mut float_data = Vec::new();
    let mut int32_data = Vec::new();
    let mut int64_data = Vec::new();
    let mut double_data = Vec::new();

    for item in ProtoIter::new(buf) {
        let (field, wire, payload) = item?;
        match field {
            1 => {
                if wire == Wire::Bytes {
                    for v in read_packed_varints(payload.as_bytes()?)? {
                        dims.push(v as usize);
                    }
                } else {
                    dims.push(payload.as_varint()? as usize);
                }
            }
            2 => data_type = payload.as_varint()?,
            4 => {
                if wire == Wire::Bytes {
                    for chunk in payload.as_bytes()?.chunks_exact(4) {
                        float_data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                } else {
                    float_data.push(payload.as_f32()?);
                }
            }
            5 => {
                if wire == Wire::Bytes {
                    int32_data.extend(read_packed_varints(payload.as_bytes()?)?);
                } else {
                    int32_data.push(payload.as_varint()? as i64);
                }
            }
            7 => {
                if wire == Wire::Bytes {
                    int64_data.extend(read_packed_varints(payload.as_bytes()?)?);
                } else {
                    int64_data.push(payload.as_varint()? as i64);
                }
            }
            8 => name = String::from_utf8_lossy(payload.as_bytes()?).into_owned(),
            9 => raw_data = Some(payload.as_bytes()?),
            10 => {
                if wire == Wire::Bytes {
                    for chunk in payload.as_bytes()?.chunks_exact(8) {
                        double_data.push(f64::from_le_bytes(chunk.try_into().unwrap()));
                    }
                } else {
                    double_data.push(payload.as_f64()?);
                }
            }
            _ => {}
        }
    }

    // ONNX TensorProto.DataType:
    // 1=FLOAT, 2=UINT8, 3=INT8, 6=INT32, 7=INT64, 9=BOOL, 11=DOUBLE
    let tensor = match data_type {
        1 => {
            let data = if let Some(raw) = raw_data {
                ensure!(raw.len() % 4 == 0, "invalid raw f32 byte length");
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            } else {
                float_data
            };
            Tensor::from_f32(dims, data)?
        }
        11 => {
            let data = if let Some(raw) = raw_data {
                ensure!(raw.len() % 8 == 0, "invalid raw f64 byte length");
                raw.chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                    .collect()
            } else {
                double_data.into_iter().map(|v| v as f32).collect()
            };
            Tensor::from_f32(dims, data)?
        }
        7 => {
            let data = if let Some(raw) = raw_data {
                ensure!(raw.len() % 8 == 0, "invalid raw i64 byte length");
                raw.chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            } else {
                int64_data
            };
            Tensor::from_i64(dims, data)?
        }
        6 => {
            let data = if let Some(raw) = raw_data {
                ensure!(raw.len() % 4 == 0, "invalid raw i32 byte length");
                raw.chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                    .collect()
            } else {
                int32_data
            };
            Tensor::from_i64(dims, data)?
        }
        2 | 9 => {
            let data = if let Some(raw) = raw_data {
                raw.iter().map(|&b| b as i64).collect()
            } else {
                int32_data
            };
            Tensor::from_i64(dims, data)?
        }
        3 => {
            let data = if let Some(raw) = raw_data {
                raw.iter().map(|&b| (b as i8) as i64).collect()
            } else {
                int32_data
            };
            Tensor::from_i64(dims, data)?
        }
        other => bail!("unsupported ONNX tensor dtype {other} in tensor '{name}'"),
    };

    Ok((name, tensor))
}
