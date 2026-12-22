//! One AVX2 lane per 32-element Q4_K group. Transpose only the shared
//! activation, so the weights stay packed and each dot keeps its sum order.
use super::{MatrixView, get_scale_min_k4, read_f16_le};
use rayon::prelude::*;
use std::arch::x86_64::*;

struct Block {
    values: [[f32; 8]; 32],
    sums: [f32; 8],
}

impl Block {
    fn new(x: &[f32; 256]) -> Self {
        let mut sums = [0.; 8];
        let values = std::array::from_fn(|i| {
            std::array::from_fn(|group| {
                let value = x[group * 32 + i];
                sums[group] += value;
                value
            })
        });
        Self { values, sums }
    }
}

pub(super) fn matvec(w: &MatrixView<'_>, x: &[f32], y: &mut [f32]) {
    let blocks: Vec<_> = x.as_chunks::<256>().0.iter().map(Block::new).collect();
    y.par_chunks_mut(8).enumerate().for_each(|(chunk, dst)| {
        for (i, out) in dst.iter_mut().enumerate() {
            let offset = (chunk * 8 + i) * w.row_bytes;
            let row = &w.data[offset..offset + w.row_bytes];
            // SAFETY: MatrixView::matvec checked AVX2 before dispatching.
            *out = unsafe { dot(row, &blocks) };
        }
    });
}

#[target_feature(enable = "avx2")]
unsafe fn dot(row: &[u8], x: &[Block]) -> f32 {
    let mut sum = 0.0;
    for (block, activation) in row.as_chunks::<144>().0.iter().zip(x) {
        let mut acc = _mm256_setzero_ps();
        // Each byte holds coefficients for two neighboring groups. Interleave
        // four byte streams, then expand both nibbles into independent lanes.
        let q = block[16..].as_ptr();
        let mask = _mm_set1_epi8(15);
        // SAFETY: each 4-byte read ends at most at 96+28+4 = 128.
        // Every activation row has exactly eight f32 values. No alignment required.
        unsafe {
            for i in (0..32).step_by(4) {
                let a = _mm_loadu_si32(q.add(i));
                let b = _mm_loadu_si32(q.add(i + 32));
                let c = _mm_loadu_si32(q.add(i + 64));
                let d = _mm_loadu_si32(q.add(i + 96));
                let packed = _mm_unpacklo_epi16(_mm_unpacklo_epi8(a, b), _mm_unpacklo_epi8(c, d));
                let hi = _mm_srli_epi16::<4>(packed);
                let pairs = [_mm_unpacklo_epi8(packed, hi), _mm_unpackhi_epi8(packed, hi)];
                for (j, pair) in pairs.into_iter().enumerate() {
                    let pair = _mm_and_si128(pair, mask);
                    for (k, bytes) in [pair, _mm_srli_si128::<8>(pair)].into_iter().enumerate() {
                        let weights = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                        let input = _mm256_loadu_ps(activation.values[i + 2 * j + k].as_ptr());
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(weights, input));
                    }
                }
            }
        }
        let mut products = [0f32; 8];
        // SAFETY: products has space for the eight lanes.
        unsafe { _mm256_storeu_ps(products.as_mut_ptr(), acc) };
        let d = read_f16_le(block);
        let min = read_f16_le(&block[2..]);
        for j in (0..8).step_by(2) {
            let (s0, m0) = get_scale_min_k4(j, &block[4..16]);
            let (s1, m1) = get_scale_min_k4(j + 1, &block[4..16]);
            sum += d * s0 as f32 * products[j] - min * m0 as f32 * activation.sums[j]
                + d * s1 as f32 * products[j + 1]
                - min * m1 as f32 * activation.sums[j + 1];
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, dot_row};
    use half::f16;

    #[test]
    fn packed_rows_match_scalar_exactly() {
        let mut rng = 0x919a_ed4du32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };
        for cols in [256, 1024, 2048, 3072] {
            let rows = 259;
            let dtype = GgmlType::Q4K;
            let row_bytes = dtype.row_bytes(cols);
            let mut raw = vec![0u8; 1 + rows * row_bytes];
            for block in raw[1..].chunks_exact_mut(144) {
                block[..2].copy_from_slice(&f16::from_f32(0.00137).to_le_bytes());
                block[2..4].copy_from_slice(&f16::from_f32(0.0061).to_le_bytes());
                for v in &mut block[4..] {
                    *v = next() as u8;
                }
            }
            let data = &raw[1..];
            let x: Vec<_> = (0..cols).map(|_| next() as i32 as f32 / 1e9).collect();
            let matrix = MatrixView {
                data,
                dtype,
                rows,
                cols,
                row_bytes,
            };
            let mut y = vec![0.; rows];
            matrix.matvec(&x, &mut y);
            for (r, row) in data.chunks_exact(row_bytes).enumerate() {
                assert_eq!(
                    y[r].to_bits(),
                    dot_row(dtype, row, &x).to_bits(),
                    "row {r}, width {cols}"
                );
            }
        }
    }

    /// A reproducible comparison on real x86 runners, including activation
    /// preparation, identical Rayon pool, and no extra model downloads.
    #[test]
    #[ignore = "timing comparison for release builds"]
    fn compare_q4k_matvec() {
        use std::{hint::black_box, time::Instant};
        if !is_x86_feature_detected!("avx2") {
            println!("AVX2 unavailable, using scalar Q4_K");
            return;
        }
        let rows = 1024;
        let cols = 3072;
        let dtype = GgmlType::Q4K;
        let row_bytes = dtype.row_bytes(cols);
        let mut data = vec![0u8; rows * row_bytes];
        for (i, block) in data.chunks_exact_mut(144).enumerate() {
            block[..4].copy_from_slice(&[1, 23, 3, 29]);
            for (k, byte) in block[4..].iter_mut().enumerate() {
                *byte = (i * 7 + k * 19) as u8;
            }
        }
        let x: Vec<_> = (0..cols).map(|i| (i as f32).sin()).collect();
        let matrix = MatrixView {
            data: &data,
            dtype,
            rows,
            cols,
            row_bytes,
        };
        let mut times = [Vec::new(), Vec::new()];
        let mut results = [vec![0.; rows], vec![0.; rows]];
        for round in 0..14 {
            for order in 0..2 {
                let mode = (round + order) % 2;
                let y = &mut results[mode];
                let start = Instant::now();
                if mode == 0 {
                    y.par_iter_mut().enumerate().for_each(|(r, out)| {
                        *out = dot_row(dtype, &data[r * row_bytes..(r + 1) * row_bytes], &x)
                    });
                } else {
                    matrix.matvec(&x, y);
                }
                black_box(y);
                if round > 0 {
                    times[mode].push(start.elapsed().as_nanos());
                }
            }
            assert_eq!(results[0], results[1]);
        }
        let [scalar, avx] = times.map(|mut t| {
            t.sort_unstable();
            t[t.len() / 2]
        });
        println!(
            "Q4_K {rows}x{cols} median: scalar {scalar} ns, AVX2 {avx} ns, {:.2}x",
            scalar as f64 / avx as f64
        );
    }
}
