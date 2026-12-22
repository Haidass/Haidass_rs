//! Checked boundary to the statically linked C++ MLX backend.
use crate::gguf::{GgmlType, MatrixView, get_scale_min_k4};
use anyhow::{Result, bail, ensure};
use half::f16;
use rayon::prelude::*;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::NonNull;

unsafe extern "C" {
    fn ha_mlx_create(
        out: *mut *mut c_void,
        hd: i32,
        theta: f32,
        eps: f32,
        window: i32,
    ) -> *const c_char;
    fn ha_mlx_reset(model: *mut c_void);
    fn ha_mlx_free(model: *mut c_void);
    fn ha_mlx_weight(
        model: *mut c_void,
        key: *const c_char,
        data: *const f32,
        shape: *const i32,
        rank: i32,
    ) -> *const c_char;
    fn ha_mlx_quantized(
        model: *mut c_void,
        key: *const c_char,
        data: *const u32,
        scales: *const f32,
        biases: *const f32,
        rows: i32,
        cols: i32,
        bits: i32,
    ) -> *const c_char;
    fn ha_mlx_forward(
        model: *mut c_void,
        head: i32,
        data: *const f32,
        n: i32,
        dim: i32,
        hidden: *mut f32,
        h_len: usize,
        out: *mut f32,
        len: usize,
    ) -> *const c_char;
}

// Errors are thread-local and must be copied before the next FFI call.
fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        bail!(
            "MLX: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

pub(crate) struct Model(NonNull<c_void>);

impl Drop for Model {
    fn drop(&mut self) {
        // Each successful create transfers sole ownership to this wrapper.
        unsafe { ha_mlx_free(self.0.as_ptr()) }
    }
}

impl Model {
    pub fn new(hd: usize, theta: f32, eps: f32, window: usize) -> Result<Self> {
        ensure!(hd > 0, "invalid head size");
        let mut p = std::ptr::null_mut();
        check(unsafe { ha_mlx_create(&mut p, hd.try_into()?, theta, eps, window.try_into()?) })?;
        Ok(Self(
            NonNull::new(p).ok_or_else(|| anyhow::anyhow!("MLX unavailable"))?,
        ))
    }

    pub fn reset(&mut self) {
        // We own the live model exclusively. Cached arrays are owned by MLX.
        unsafe { ha_mlx_reset(self.0.as_ptr()) }
    }

    pub fn put(&mut self, name: &str, data: &[f32], shape: &[usize]) -> Result<()> {
        let size = shape.iter().copied().try_fold(1usize, usize::checked_mul);
        ensure!(
            !data.is_empty() && size == Some(data.len()),
            "invalid MLX shape for {name}"
        );
        let shape = shape
            .iter()
            .copied()
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let key = CString::new(name)?;
        // The MLX iterator constructor copies exactly product(shape) values.
        check(unsafe {
            ha_mlx_weight(
                self.0.as_ptr(),
                key.as_ptr(),
                data.as_ptr(),
                shape.as_ptr(),
                shape.len().try_into()?,
            )
        })
    }

    pub fn vector(&mut self, name: &str, data: &[f32]) -> Result<()> {
        self.put(name, data, &[data.len()])
    }

    pub fn matrix(&mut self, name: &str, w: &MatrixView<'_>) -> Result<()> {
        if matches!(w.dtype, GgmlType::Q4K | GgmlType::Q8_0) {
            let (packed, scales, biases, bits) = repack(w);
            let key = CString::new(name)?;
            // repack produces one scale/bias and 'bits' u32 words per 32 weights.
            return check(unsafe {
                ha_mlx_quantized(
                    self.0.as_ptr(),
                    key.as_ptr(),
                    packed.as_ptr(),
                    scales.as_ptr(),
                    biases.as_ptr(),
                    w.rows.try_into()?,
                    w.cols.try_into()?,
                    bits,
                )
            });
        }
        let mut data = vec![0.; w.rows * w.cols];
        data.par_chunks_mut(w.cols)
            .enumerate()
            .for_each(|(r, row)| w.dequant_row_into(r, row));
        self.put(name, &data, &[w.rows, w.cols])
    }

    pub fn forward(
        &mut self,
        head: i32,
        x: &[f32],
        dim: usize,
        hidden: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        ensure!(
            dim > 0 && !x.is_empty() && x.len().is_multiple_of(dim),
            "invalid MLX input"
        );
        // The C++ side checks each destination length and layout before writing.
        check(unsafe {
            ha_mlx_forward(
                self.0.as_ptr(),
                head,
                x.as_ptr(),
                (x.len() / dim).try_into()?,
                dim.try_into()?,
                hidden.as_mut_ptr(),
                hidden.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        ensure!(
            out.iter().chain(hidden.iter()).all(|v| v.is_finite()),
            "non-finite MLX output (head {head}, rows {}, dim {dim})",
            x.len() / dim
        );
        Ok(())
    }
}

// Rearrange GGML blocks for MLX affine QMM. This changes packing only: each
// original integer keeps its exact scale and additive offset, without calibration.
fn repack(w: &MatrixView<'_>) -> (Vec<u32>, Vec<f32>, Vec<f32>, i32) {
    let bits = if w.dtype == GgmlType::Q4K { 4 } else { 8 };
    let groups = w.rows * (w.cols / 32);
    let mut words = vec![0u32; groups * bits];
    let mut scales = vec![0f32; groups];
    let mut biases = vec![0f32; groups];
    let block = w.dtype.type_size();
    let stride = w.dtype.block_size() / 32;
    words
        .par_chunks_mut(bits * stride * 128)
        .zip(scales.par_chunks_mut(stride * 128))
        .zip(biases.par_chunks_mut(stride * 128))
        .zip(w.data.par_chunks(block * 128))
        .for_each(|(((dst, sc), bias), src)| {
            for (i, b) in src.chunks_exact(block).enumerate() {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                if bits == 8 {
                    sc[i] = d;
                    bias[i] = -128.0 * d;
                    for j in 0..8 {
                        let offset = 2 + j * 4;
                        dst[8 * i + j] =
                            u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
                                ^ 0x80808080;
                    }
                } else {
                    let min = f16::from_le_bytes([b[2], b[3]]).to_f32();
                    for g in 0..8 {
                        let (s, m) = get_scale_min_k4(g, &b[4..16]);
                        sc[8 * i + g] = d * s as f32;
                        bias[8 * i + g] = -min * m as f32;
                    }
                    // Each byte contains two values 32 columns apart. MLX packs
                    // eight consecutive columns into each little-endian word.
                    for (j, q) in b[16..].chunks_exact(8).enumerate() {
                        let offset = 32 * i + j / 4 * 8 + j % 4;
                        let raw = u64::from_le_bytes(q.try_into().unwrap());
                        dst[offset] = pack_nibbles(raw);
                        dst[offset + 4] = pack_nibbles(raw >> 4);
                    }
                }
            }
        });
    (words, scales, biases, bits as i32)
}

fn pack_nibbles(x: u64) -> u32 {
    let x = x & 0x0f0f0f0f0f0f0f0f;
    let x = (x | (x >> 4)) & 0x00ff00ff00ff00ff;
    let x = (x | (x >> 8)) & 0x0000ffff0000ffff;
    (x | (x >> 16)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_repack_preserves_every_gguf_weight() {
        for dtype in [GgmlType::Q4K, GgmlType::Q8_0] {
            let (cols, rows) = (512, 67);
            let row_bytes = dtype.row_bytes(cols);
            let mut data = vec![0u8; row_bytes * rows];
            for (i, b) in data.chunks_exact_mut(dtype.type_size()).enumerate() {
                for (j, byte) in b.iter_mut().enumerate() {
                    *byte = (i * 53 + j * 137) as u8;
                }
                b[..2].copy_from_slice(&f16::from_f32((i + 1) as f32 / 1024.).to_le_bytes());
                if dtype == GgmlType::Q4K {
                    b[2..4].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
                }
            }
            let w = MatrixView {
                data: &data,
                dtype,
                rows,
                cols,
                row_bytes,
            };
            let (words, scales, biases, bits) = repack(&w);
            let bits = bits as usize;
            let mask = (1 << bits) - 1;
            let mut expected = vec![0.; cols];
            for row in 0..rows {
                w.dequant_row_into(row, &mut expected);
                for (col, &v) in expected.iter().enumerate() {
                    let index = row * cols + col;
                    let group = index / 32;
                    let bit = index * bits;
                    let q = (words[bit / 32] >> (bit % 32)) & mask;
                    assert_eq!(scales[group] * q as f32 + biases[group], v);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Metal and QWEN3_TTS_TEST_CODEC pointing to a 12Hz GGUF"]
    fn decoder_matches_cpu_across_dac_blocks_and_sliding_window() -> Result<()> {
        use crate::{codec::Codec12Hz, gguf::GgufFile};
        let path = std::env::var("QWEN3_TTS_TEST_CODEC")?;
        let file = GgufFile::open(std::path::Path::new(&path))?;
        let codec = Codec12Hz::load(&file, false)?;
        let mut decoder = codec.mlx()?;
        for len in [1, codec.tfm_sliding_window + 9] {
            let codes: Vec<[i32; 16]> = (0..len)
                .map(|i| std::array::from_fn(|g| ((137 * i + 29 * g) % 2048) as i32))
                .collect();
            let cpu = codec.decode_codes(&codes);
            let gpu = decoder.decode(&codes)?;
            assert_eq!(cpu.len(), gpu.len());
            let peak = cpu
                .iter()
                .zip(&gpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            eprintln!("{len} frames, max abs diff {peak}");
            assert!(peak < 0.0001);
        }
        Ok(())
    }
}
