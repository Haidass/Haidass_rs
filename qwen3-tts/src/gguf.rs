#[cfg(target_arch = "x86_64")]
mod q4k_avx2;

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::BF16),
            _ => bail!("Unsupported GGML tensor type id: {}", v),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let bs = self.block_size();
        assert!(
            cols % bs == 0,
            "cols {} not divisible by block_size {} for {:?}",
            cols,
            bs,
            self
        );
        (cols / bs) * self.type_size()
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayStr(Vec<String>),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayI64(Vec<i64>),
    ArrayF32(Vec<f32>),
    ArrayOther,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>, // ggml order: ne[0] fastest (innermost)
    pub dtype: GgmlType,
    pub offset: usize, // relative to data_offset
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn byte_len(&self) -> usize {
        let ne0 = self.dims[0];
        let rows: usize = self.dims[1..].iter().product::<usize>().max(1);
        self.dtype.row_bytes(ne0) * rows
    }
}

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("Unexpected EOF in GGUF at offset {} (need {})", self.pos, n);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into()?))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact(2)?.try_into()?))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into()?))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into()?))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into()?))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into()?))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into()?))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into()?))
    }
    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_exact(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.read_u8()?),
            1 => GgufValue::I8(self.read_i8()?),
            2 => GgufValue::U16(self.read_u16()?),
            3 => GgufValue::I16(self.read_i16()?),
            4 => GgufValue::U32(self.read_u32()?),
            5 => GgufValue::I32(self.read_i32()?),
            6 => GgufValue::F32(self.read_f32()?),
            7 => GgufValue::Bool(self.read_u8()? != 0),
            8 => GgufValue::String(self.read_string()?),
            9 => {
                let elem_type = self.read_u32()?;
                let n = self.read_u64()? as usize;
                match elem_type {
                    8 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.read_string()?);
                        }
                        GgufValue::ArrayStr(v)
                    }
                    4 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.read_u32()?);
                        }
                        GgufValue::ArrayU32(v)
                    }
                    5 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.read_i32()?);
                        }
                        GgufValue::ArrayI32(v)
                    }
                    6 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.read_f32()?);
                        }
                        GgufValue::ArrayF32(v)
                    }
                    10 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.read_u64()?);
                        }
                        GgufValue::ArrayU64(v)
                    }
                    11 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.read_i64()?);
                        }
                        GgufValue::ArrayI64(v)
                    }
                    _ => {
                        for _ in 0..n {
                            let _ = self.read_value(elem_type)?;
                        }
                        GgufValue::ArrayOther
                    }
                }
            }
            10 => GgufValue::U64(self.read_u64()?),
            11 => GgufValue::I64(self.read_i64()?),
            12 => GgufValue::F64(self.read_f64()?),
            _ => bail!("Unknown GGUF value type {}", vtype),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut cur = Cursor::new(&mmap);

        let magic = cur.read_exact(4)?;
        if magic != b"GGUF" {
            bail!("Invalid GGUF magic in {}", path.display());
        }
        let version = cur.read_u32()?;
        if version < 2 || version > 3 {
            bail!("Unsupported GGUF version {}", version);
        }
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()? as usize);
            }
            let dtype = GgmlType::from_u32(cur.read_u32()?)?;
            let offset = cur.read_u64()? as usize;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                },
            );
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::U32(a)) => *a as usize,
            Some(GgufValue::U64(a)) => *a as usize,
            _ => 32usize,
        };
        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos + (alignment - rem)
        };

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key) {
            Some(GgufValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_u32(&self, key: &str) -> Result<u32> {
        match self.metadata.get(key) {
            Some(GgufValue::U32(v)) => Ok(*v),
            Some(GgufValue::I32(v)) => Ok(*v as u32),
            Some(GgufValue::U64(v)) => Ok(*v as u32),
            _ => bail!("Missing GGUF u32 key '{}'", key),
        }
    }

    pub fn get_u32_opt(&self, key: &str) -> Option<u32> {
        self.get_u32(key).ok()
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        match self.metadata.get(key) {
            Some(GgufValue::F32(v)) => Ok(*v),
            Some(GgufValue::F64(v)) => Ok(*v as f32),
            _ => bail!("Missing GGUF f32 key '{}'", key),
        }
    }

    pub fn get_arr_str(&self, key: &str) -> Option<&[String]> {
        match self.metadata.get(key) {
            Some(GgufValue::ArrayStr(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get_arr_u32(&self, key: &str) -> Option<Vec<u32>> {
        match self.metadata.get(key) {
            Some(GgufValue::ArrayU32(v)) => Some(v.clone()),
            Some(GgufValue::ArrayI32(v)) => Some(v.iter().map(|&x| x as u32).collect()),
            Some(GgufValue::ArrayU64(v)) => Some(v.iter().map(|&x| x as u32).collect()),
            Some(GgufValue::ArrayI64(v)) => Some(v.iter().map(|&x| x as u32).collect()),
            _ => None,
        }
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Missing GGUF tensor '{}'", name))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = self.data_offset + info.offset;
        let end = start + info.byte_len();
        &self.mmap[start..end]
    }

    /// Read an entire tensor into a contiguous Vec<f32> (useful for norms, biases, convs, codebooks).
    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)?;
        let raw = self.tensor_bytes(info);
        let ne0 = info.dims[0];
        let rows: usize = info.dims[1..].iter().product::<usize>().max(1);
        let row_bytes = info.dtype.row_bytes(ne0);
        let mut out = vec![0.0f32; ne0 * rows];
        for r in 0..rows {
            let src = &raw[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * ne0..(r + 1) * ne0];
            dequant_row(info.dtype, src, dst);
        }
        Ok(out)
    }

    /// Borrow a 2D matrix view (rows = ne[1], cols = ne[0]) directly from the mmap without copying.
    pub fn matrix_view(&self, name: &str) -> Result<MatrixView<'_>> {
        let info = self.tensor_info(name)?;
        if info.dims.len() < 2 {
            bail!("Tensor '{}' is not >= 2D (dims={:?})", name, info.dims);
        }
        let cols = info.dims[0];
        let rows: usize = info.dims[1..].iter().product();
        Ok(MatrixView {
            data: self.tensor_bytes(info),
            dtype: info.dtype,
            rows,
            cols,
            row_bytes: info.dtype.row_bytes(cols),
        })
    }
}

/// Zero-copy quantized/float 2D matrix view `[rows, cols]` where `cols` is contiguous (`ne[0]`).
#[derive(Clone, Copy)]
pub struct MatrixView<'a> {
    pub data: &'a [u8],
    pub dtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

impl<'a> MatrixView<'a> {
    /// Dequantize a single row `r` into `out[0..cols]`.
    #[inline]
    pub fn dequant_row_into(&self, r: usize, out: &mut [f32]) {
        debug_assert!(r < self.rows && out.len() == self.cols);
        let src = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
        dequant_row(self.dtype, src, out);
    }

    /// Compute `y[r] = dot(W[r, :], x[:])` for all `r in 0..rows` in parallel.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        #[cfg(target_arch = "x86_64")]
        if self.dtype == GgmlType::Q4K && self.rows >= 256 && is_x86_feature_detected!("avx2") {
            return q4k_avx2::matvec(self, x, y);
        }
        if self.rows >= 256 {
            y.par_iter_mut().enumerate().for_each(|(r, out)| {
                let src = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
                *out = dot_row(self.dtype, src, x);
            });
        } else {
            for (r, out) in y.iter_mut().enumerate() {
                let src = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
                *out = dot_row(self.dtype, src, x);
            }
        }
    }

    /// Compute `Y[t, r] = dot(W[r, :], X[t, :])` for `T` tokens (`X` is `[T, cols]`, `Y` is `[T, rows]`).
    pub fn matmul_batch(&self, x: &[f32], t_len: usize, y: &mut [f32]) {
        debug_assert_eq!(x.len(), t_len * self.cols);
        debug_assert_eq!(y.len(), t_len * self.rows);
        if t_len == 1 {
            self.matvec(x, y);
            return;
        }
        // Parallelize over output rows so each row's quantized weights are loaded once for all T tokens.
        let mut y_t = vec![0.0f32; self.rows * t_len];
        y_t.par_chunks_mut(t_len).enumerate().for_each(|(r, row_out)| {
            let src = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
            // Dequantize row once when T >= 4 for faster F32 SIMD dot across T tokens.
            if t_len >= 4 && !matches!(self.dtype, GgmlType::F32) {
                let mut w_f32 = vec![0.0f32; self.cols];
                dequant_row(self.dtype, src, &mut w_f32);
                for t in 0..t_len {
                    let xt = &x[t * self.cols..(t + 1) * self.cols];
                    row_out[t] = dot_f32(&w_f32, xt);
                }
            } else {
                for t in 0..t_len {
                    let xt = &x[t * self.cols..(t + 1) * self.cols];
                    row_out[t] = dot_row(self.dtype, src, xt);
                }
            }
        });
        for t in 0..t_len {
            let yt = &mut y[t * self.rows..(t + 1) * self.rows];
            for r in 0..self.rows {
                yt[r] = y_t[r * t_len + t];
            }
        }
    }
}

#[inline]
fn read_f16_le(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

#[inline]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequant_row(dtype: GgmlType, src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    match dtype {
        GgmlType::F32 => {
            for (i, chunk) in src.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in src.chunks_exact(2).enumerate() {
                dst[i] = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, chunk) in src.chunks_exact(2).enumerate() {
                dst[i] = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let lo = (qs[j] & 0x0F) as i32 - 8;
                    let hi = (qs[j] >> 4) as i32 - 8;
                    out[j] = (lo as f32) * d;
                    out[j + 16] = (hi as f32) * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                let out = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    out[j] = (qs[j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4K => {
            let nb = n / 256;
            for b in 0..nb {
                let blk = &src[b * 144..(b + 1) * 144];
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let out = &mut dst[b * 256..(b + 1) * 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..(j + 1) * 32];
                    let base = j * 64;
                    for l in 0..32 {
                        out[base + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                        out[base + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            let nb = n / 256;
            for b in 0..nb {
                let blk = &src[b * 176..(b + 1) * 176];
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let out = &mut dst[b * 256..(b + 1) * 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..(j + 1) * 32];
                    let u1 = 1u8 << (2 * j);
                    let u2 = 1u8 << (2 * j + 1);
                    let base = j * 64;
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[base + l] = d1 * ((q[l] & 0x0F) + h1) as f32 - min1;
                        out[base + 32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - min2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            let nb = n / 256;
            for b in 0..nb {
                let blk = &src[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = read_f16_le(&blk[208..210]);
                let out = &mut dst[b * 256..(b + 1) * 256];
                for half_idx in 0..2 {
                    let n_off = half_idx * 128;
                    let ql_off = half_idx * 64;
                    let qh_off = half_idx * 32;
                    let sc_off = half_idx * 8;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4))
                            as i32
                            - 32;
                        let q2 = ((ql[ql_off + l + 32] & 0x0F)
                            | (((qh[qh_off + l] >> 2) & 3) << 4))
                            as i32
                            - 32;
                        let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4))
                            as i32
                            - 32;
                        let q4 = ((ql[ql_off + l + 32] >> 4)
                            | (((qh[qh_off + l] >> 6) & 3) << 4))
                            as i32
                            - 32;
                        out[n_off + l] = d * (sc[sc_off + is] as i8 as f32) * (q1 as f32);
                        out[n_off + l + 32] = d * (sc[sc_off + is + 2] as i8 as f32) * (q2 as f32);
                        out[n_off + l + 64] = d * (sc[sc_off + is + 4] as i8 as f32) * (q3 as f32);
                        out[n_off + l + 96] = d * (sc[sc_off + is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_f32_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_f32_scalar(a, b)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n = a.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 16 <= n {
            let a0 = _mm256_loadu_ps(ap.add(i));
            let b0 = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            let a1 = _mm256_loadu_ps(ap.add(i + 8));
            let b1 = _mm256_loadu_ps(bp.add(i + 8));
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            let a0 = _mm256_loadu_ps(ap.add(i));
            let b0 = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            i += 8;
        }
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    unsafe {
        let n = a.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 8 <= n {
            let a0 = vld1q_f32(ap.add(i));
            let b0 = vld1q_f32(bp.add(i));
            acc0 = vfmaq_f32(acc0, a0, b0);
            let a1 = vld1q_f32(ap.add(i + 4));
            let b1 = vld1q_f32(bp.add(i + 4));
            acc1 = vfmaq_f32(acc1, a1, b1);
            i += 8;
        }
        acc0 = vaddq_f32(acc0, acc1);
        let mut sum = vaddvq_f32(acc0);
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
}

/// Fused quantized/float row dot product against `x: &[f32]`.
pub fn dot_row(dtype: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    match dtype {
        GgmlType::F32 => {
            if (src.as_ptr() as usize) % 4 == 0 {
                let s = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const f32, n) };
                return dot_f32(s, x);
            }
            let mut sum = 0.0f32;
            for (i, c) in src.chunks_exact(4).enumerate() {
                sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[i];
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for (i, c) in src.chunks_exact(2).enumerate() {
                sum += f16::from_le_bytes([c[0], c[1]]).to_f32() * x[i];
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for (i, c) in src.chunks_exact(2).enumerate() {
                sum += bf16::from_le_bytes([c[0], c[1]]).to_f32() * x[i];
            }
            sum
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                let xb = &x[b * 32..(b + 1) * 32];
                let mut acc = 0.0f32;
                for j in 0..16 {
                    let lo = (qs[j] & 0x0F) as i32 - 8;
                    let hi = (qs[j] >> 4) as i32 - 8;
                    acc += (lo as f32) * xb[j] + (hi as f32) * xb[j + 16];
                }
                sum += acc * d;
            }
            sum
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = read_f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                let xb = &x[b * 32..(b + 1) * 32];
                let mut acc = 0.0f32;
                for j in 0..32 {
                    acc += (qs[j] as i8 as f32) * xb[j];
                }
                sum += acc * d;
            }
            sum
        }
        GgmlType::Q4K => {
            let nb = n / 256;
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = &src[b * 144..(b + 1) * 144];
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let xb = &x[b * 256..(b + 1) * 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..(j + 1) * 32];
                    let x0 = &xb[j * 64..j * 64 + 32];
                    let x1 = &xb[j * 64 + 32..j * 64 + 64];
                    let mut a1 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    let mut s2 = 0.0f32;
                    for l in 0..32 {
                        a1 += (q[l] & 0x0F) as f32 * x0[l];
                        s1 += x0[l];
                        a2 += (q[l] >> 4) as f32 * x1[l];
                        s2 += x1[l];
                    }
                    sum += d1 * a1 - min1 * s1 + d2 * a2 - min2 * s2;
                }
            }
            sum
        }
        GgmlType::Q5K => {
            let nb = n / 256;
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = &src[b * 176..(b + 1) * 176];
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let xb = &x[b * 256..(b + 1) * 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..(j + 1) * 32];
                    let u1 = 1u8 << (2 * j);
                    let u2 = 1u8 << (2 * j + 1);
                    let x0 = &xb[j * 64..j * 64 + 32];
                    let x1 = &xb[j * 64 + 32..j * 64 + 64];
                    let mut a1 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    let mut s2 = 0.0f32;
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        a1 += ((q[l] & 0x0F) + h1) as f32 * x0[l];
                        s1 += x0[l];
                        a2 += ((q[l] >> 4) + h2) as f32 * x1[l];
                        s2 += x1[l];
                    }
                    sum += d1 * a1 - min1 * s1 + d2 * a2 - min2 * s2;
                }
            }
            sum
        }
        GgmlType::Q6K => {
            let nb = n / 256;
            let mut sum = 0.0f32;
            for b in 0..nb {
                let blk = &src[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = read_f16_le(&blk[208..210]);
                let xb = &x[b * 256..(b + 1) * 256];
                let mut bsum = 0.0f32;
                for half_idx in 0..2 {
                    let n_off = half_idx * 128;
                    let ql_off = half_idx * 64;
                    let qh_off = half_idx * 32;
                    let sc_off = half_idx * 8;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4))
                            as i32
                            - 32;
                        let q2 = ((ql[ql_off + l + 32] & 0x0F)
                            | (((qh[qh_off + l] >> 2) & 3) << 4))
                            as i32
                            - 32;
                        let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4))
                            as i32
                            - 32;
                        let q4 = ((ql[ql_off + l + 32] >> 4)
                            | (((qh[qh_off + l] >> 6) & 3) << 4))
                            as i32
                            - 32;
                        bsum += (sc[sc_off + is] as i8 as f32) * (q1 as f32) * xb[n_off + l]
                            + (sc[sc_off + is + 2] as i8 as f32) * (q2 as f32) * xb[n_off + l + 32]
                            + (sc[sc_off + is + 4] as i8 as f32) * (q3 as f32) * xb[n_off + l + 64]
                            + (sc[sc_off + is + 6] as i8 as f32) * (q4 as f32) * xb[n_off + l + 96];
                    }
                }
                sum += d * bsum;
            }
            sum
        }
    }
}
