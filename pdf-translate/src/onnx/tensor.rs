use anyhow::{Result, bail, ensure};

#[derive(Debug, Clone)]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

impl Tensor {
    pub fn from_f32(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = numel_of(&shape);
        ensure!(
            data.len() == expected,
            "f32 tensor length {} does not match shape {:?} ({})",
            data.len(),
            shape,
            expected
        );
        Ok(Self {
            shape,
            data: TensorData::F32(data),
        })
    }

    pub fn from_i64(shape: Vec<usize>, data: Vec<i64>) -> Result<Self> {
        let expected = numel_of(&shape);
        ensure!(
            data.len() == expected,
            "i64 tensor length {} does not match shape {:?} ({})",
            data.len(),
            shape,
            expected
        );
        Ok(Self {
            shape,
            data: TensorData::I64(data),
        })
    }

    pub fn scalar_f32(v: f32) -> Self {
        Self {
            shape: Vec::new(),
            data: TensorData::F32(vec![v]),
        }
    }

    pub fn scalar_i64(v: i64) -> Self {
        Self {
            shape: Vec::new(),
            data: TensorData::I64(vec![v]),
        }
    }

    pub fn numel(&self) -> usize {
        numel_of(&self.shape)
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn is_f32(&self) -> bool {
        matches!(self.data, TensorData::F32(_))
    }

    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            TensorData::F32(v) => Ok(v),
            TensorData::I64(_) => bail!("expected f32 tensor, found i64 (shape {:?})", self.shape),
        }
    }

    pub fn as_i64(&self) -> Result<&[i64]> {
        match &self.data {
            TensorData::I64(v) => Ok(v),
            TensorData::F32(_) => bail!("expected i64 tensor, found f32 (shape {:?})", self.shape),
        }
    }

    pub fn to_i64_vec(&self) -> Vec<i64> {
        match &self.data {
            TensorData::I64(v) => v.clone(),
            TensorData::F32(v) => v.iter().map(|&x| x as i64).collect(),
        }
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        match &self.data {
            TensorData::F32(v) => v.clone(),
            TensorData::I64(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }

    pub fn with_shape(&self, new_shape: Vec<usize>) -> Result<Self> {
        ensure!(
            numel_of(&new_shape) == self.numel(),
            "cannot reshape {:?} ({}) to {:?} ({})",
            self.shape,
            self.numel(),
            new_shape,
            numel_of(&new_shape)
        );
        Ok(Self {
            shape: new_shape,
            data: self.data.clone(),
        })
    }
}

pub fn numel_of(shape: &[usize]) -> usize {
    shape.iter().copied().product::<usize>()
}

pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len()).rev() {
        if i + 1 < shape.len() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    strides
}

pub fn norm_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    ensure!(
        a >= 0 && a < r,
        "axis {axis} out of range for rank {rank}"
    );
    Ok(a as usize)
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            bail!("incompatible broadcast shapes {:?} and {:?}", a, b);
        }
    }
    Ok(out)
}

pub fn broadcast_strides(src_shape: &[usize], out_rank: usize) -> Vec<usize> {
    let src_strides = compute_strides(src_shape);
    let pad = out_rank - src_shape.len();
    let mut b_strides = vec![0usize; out_rank];
    for i in 0..src_shape.len() {
        b_strides[pad + i] = if src_shape[i] == 1 { 0 } else { src_strides[i] };
    }
    b_strides
}

pub fn binary_f32<F: Fn(f32, f32) -> f32 + Sync>(
    a: &Tensor,
    b: &Tensor,
    op: F,
) -> Result<Tensor> {
    let ad = a.as_f32()?;
    let bd = b.as_f32()?;
    if a.shape == b.shape {
        let out: Vec<f32> = ad.iter().zip(bd.iter()).map(|(&x, &y)| op(x, y)).collect();
        return Tensor::from_f32(a.shape.clone(), out);
    }
    if bd.len() == 1 {
        let s = bd[0];
        let out: Vec<f32> = ad.iter().map(|&x| op(x, s)).collect();
        return Tensor::from_f32(a.shape.clone(), out);
    }
    if ad.len() == 1 {
        let s = ad[0];
        let out: Vec<f32> = bd.iter().map(|&y| op(s, y)).collect();
        return Tensor::from_f32(b.shape.clone(), out);
    }
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let out_len = numel_of(&out_shape);
    let rank = out_shape.len();
    let a_strides = broadcast_strides(&a.shape, rank);
    let b_strides = broadcast_strides(&b.shape, rank);

    let mut out = vec![0.0f32; out_len];
    let mut coords = vec![0usize; rank];
    for dst in out.iter_mut() {
        let mut ia = 0usize;
        let mut ib = 0usize;
        for d in 0..rank {
            ia += coords[d] * a_strides[d];
            ib += coords[d] * b_strides[d];
        }
        *dst = op(ad[ia], bd[ib]);
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Tensor::from_f32(out_shape, out)
}

pub fn binary_i64<F: Fn(i64, i64) -> i64 + Sync>(
    a: &Tensor,
    b: &Tensor,
    op: F,
) -> Result<Tensor> {
    let ad = a.as_i64()?;
    let bd = b.as_i64()?;
    if a.shape == b.shape {
        let out: Vec<i64> = ad.iter().zip(bd.iter()).map(|(&x, &y)| op(x, y)).collect();
        return Tensor::from_i64(a.shape.clone(), out);
    }
    if bd.len() == 1 {
        let s = bd[0];
        let out: Vec<i64> = ad.iter().map(|&x| op(x, s)).collect();
        return Tensor::from_i64(a.shape.clone(), out);
    }
    if ad.len() == 1 {
        let s = ad[0];
        let out: Vec<i64> = bd.iter().map(|&y| op(s, y)).collect();
        return Tensor::from_i64(b.shape.clone(), out);
    }
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let out_len = numel_of(&out_shape);
    let rank = out_shape.len();
    let a_strides = broadcast_strides(&a.shape, rank);
    let b_strides = broadcast_strides(&b.shape, rank);

    let mut out = vec![0i64; out_len];
    let mut coords = vec![0usize; rank];
    for dst in out.iter_mut() {
        let mut ia = 0usize;
        let mut ib = 0usize;
        for d in 0..rank {
            ia += coords[d] * a_strides[d];
            ib += coords[d] * b_strides[d];
        }
        *dst = op(ad[ia], bd[ib]);
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Tensor::from_i64(out_shape, out)
}
