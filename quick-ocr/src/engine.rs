use std::{borrow::Cow, fs, path::Path};

use anyhow::{Context, Result, ensure};
use image::{RgbImage, imageops};
use ort::{
    environment::Environment,
    ep::CPU,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use sha2::{Digest, Sha256};

use crate::{
    detection,
    model_specs::MODELS,
    pixels::{nearest_stride, prepare_detection, resize, write_bgr_tensor},
};

const HEIGHT: usize = 48;
const CLS_WIDTH: usize = 192;
const REC_WIDTH: usize = 320;
const MAX_REC_WIDTH: usize = 2048;
const BATCH: usize = 6;
const ALPHABET_LEN: usize = 18_710;

pub type ModelBytes = [Cow<'static, [u8]>; 3];

pub fn read_models(path: Option<&Path>) -> Result<ModelBytes> {
    #[cfg(feature = "embed-models")]
    if path.is_none() {
        return Ok([
            Cow::Borrowed(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/PP-OCRv6_det_small.onnx"
            ))),
            Cow::Borrowed(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/ch_ppocr_mobile_v2.0_cls_mobile.onnx"
            ))),
            Cow::Borrowed(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/PP-OCRv6_rec_small.onnx"
            ))),
        ]);
    }
    let default_dir = std::env::current_exe()?.with_file_name("models");
    let dir = path.unwrap_or(&default_dir);
    let read = |(name, checksum): (&str, &str)| {
        let path = dir.join(name);
        let data = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            format!("{:x}", Sha256::digest(&data)) == checksum,
            "invalid SHA256 for {}",
            path.display()
        );
        Ok(Cow::Owned(data))
    };
    Ok([read(MODELS[0])?, read(MODELS[1])?, read(MODELS[2])?])
}

pub struct QuickOcr {
    det: Session,
    cls: Session,
    rec: Session,
    alphabet: Vec<String>,
}

impl QuickOcr {
    pub fn load(weights: &ModelBytes, threads: usize) -> Result<Self> {
        let env = ort::init()
            .with_name("haidass-quick-ocr")
            .with_telemetry(false)
            .build()
            .map_err(ort_error)?;
        let det = session(&env, &weights[0], threads)?;
        let cls = session(&env, &weights[1], threads)?;
        let rec = session(&env, &weights[2], threads)?;
        let alphabet = rec
            .metadata()
            .map_err(ort_error)?
            .custom("character")
            .context("missing recognizer alphabet in ONNX metadata")?;
        let alphabet: Vec<_> = std::iter::once("")
            .chain(alphabet.lines())
            .chain(std::iter::once(" "))
            .map(str::to_owned)
            .collect();
        ensure!(
            alphabet.len() == ALPHABET_LEN,
            "unexpected recognizer alphabet length"
        );
        Ok(Self {
            det,
            cls,
            rec,
            alphabet,
        })
    }

    pub fn recognize(&mut self, image: RgbImage) -> Result<String> {
        let image = prepare_detection(image);
        let (w, h) = image.dimensions();
        let (w, h) = (f64::from(w), f64::from(h));
        let ratio = (736.0 / w.min(h)).max(1.0).min(4096.0 / w.max(h));
        let (w, h) = (nearest_stride(w * ratio), nearest_stride(h * ratio));
        let scaled = resize(&image, w, h);
        let mut input = vec![0.0; 3 * w as usize * h as usize];
        write_bgr_tensor(&scaled, w as usize, &mut input);
        let input =
            Tensor::from_array(([1, 3, h as usize, w as usize], input)).map_err(ort_error)?;
        let output = self.det.run(ort::inputs![input]).map_err(ort_error)?;
        let (shape, scores) = output[0].try_extract_tensor::<f32>().map_err(ort_error)?;
        let [1, 1, height, width] = &shape[..] else {
            anyhow::bail!("unexpected text detection shape {shape:?}");
        };
        let (width, height) = (u32::try_from(*width)?, u32::try_from(*height)?);
        ensure!(width > 0 && height > 0, "empty text detection map");
        let regions = detection::boxes(scores, width, height, image.dimensions());
        drop(output);

        let mut order: Vec<_> = (0..regions.len()).collect();
        order.sort_by(|&a, &b| {
            detection::aspect_ratio(regions[a]).total_cmp(&detection::aspect_ratio(regions[b]))
        });
        let mut lines = vec![String::new(); regions.len()];
        for chunk in order.chunks(BATCH) {
            let (indices, mut crops): (Vec<_>, Vec<_>) = chunk
                .iter()
                .filter_map(|&i| detection::crop(&image, regions[i]).map(|crop| (i, crop)))
                .unzip();
            if crops.is_empty() {
                continue;
            }
            self.orient(&mut crops)?;
            self.read_lines(&crops, &indices, &mut lines)?;
        }
        Ok(lines
            .into_iter()
            .filter(|line| !line.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn orient(&mut self, crops: &mut [RgbImage]) -> Result<()> {
        let input = line_tensor(crops, CLS_WIDTH)?;
        let output = self.cls.run(ort::inputs![input]).map_err(ort_error)?;
        let (shape, scores) = output[0].try_extract_tensor::<f32>().map_err(ort_error)?;
        ensure!(
            shape[..] == [crops.len() as i64, 2],
            "unexpected classifier shape {shape:?}"
        );
        for (crop, label) in crops.iter_mut().zip(scores.as_chunks::<2>().0) {
            if label[1] > label[0] && label[1] > 0.9 {
                imageops::rotate180_in_place(crop);
            }
        }
        Ok(())
    }

    fn read_lines(
        &mut self,
        crops: &[RgbImage],
        indices: &[usize],
        lines: &mut [String],
    ) -> Result<()> {
        let width = crops
            .iter()
            .map(|crop| (crop.width() as usize * HEIGHT) / crop.height() as usize)
            .fold(REC_WIDTH, usize::max)
            .min(MAX_REC_WIDTH);
        let input = line_tensor(crops, width)?;
        let output = self.rec.run(ort::inputs![input]).map_err(ort_error)?;
        let (shape, scores) = output[0].try_extract_tensor::<f32>().map_err(ort_error)?;
        let [batch, steps, classes] = &shape[..] else {
            anyhow::bail!("unexpected recognizer shape {shape:?}");
        };
        ensure!(
            *batch == indices.len() as i64 && *steps > 0 && *classes == self.alphabet.len() as i64,
            "unexpected recognizer shape {shape:?}"
        );
        let classes = *classes as usize;
        for (&i, segment) in indices
            .iter()
            .zip(scores.chunks_exact(*steps as usize * classes))
        {
            lines[i] = decode_ctc(segment, &self.alphabet);
        }
        Ok(())
    }
}

fn session(env: &Environment, weights: &[u8], threads: usize) -> Result<Session> {
    let graph = if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        // The static Intel distribution predates the separate layout level.
        GraphOptimizationLevel::All
    } else {
        GraphOptimizationLevel::Level3
    };
    Session::builder(env)
        .map_err(ort_error)?
        .with_optimization_level(graph)
        .map_err(ort_error)?
        .with_intra_threads(threads)
        .map_err(ort_error)?
        .with_inter_threads(1)
        .map_err(ort_error)?
        .with_execution_providers([CPU::default().build().error_on_failure()])
        .map_err(ort_error)?
        .commit_from_memory(weights)
        .map_err(ort_error)
}

fn ort_error<R>(error: ort::Error<R>) -> anyhow::Error {
    anyhow::anyhow!("{error}")
}

fn line_tensor(crops: &[RgbImage], w: usize) -> Result<Tensor<f32>> {
    let stride = 3 * HEIGHT * w;
    let mut data = vec![0.0; crops.len() * stride];
    for (crop, out) in crops.iter().zip(data.chunks_exact_mut(stride)) {
        let resized_w = (crop.width() as usize * HEIGHT)
            .div_ceil(crop.height() as usize)
            .clamp(1, w);
        let scaled = resize(crop, resized_w as u32, HEIGHT as u32);
        write_bgr_tensor(&scaled, w, out);
    }
    Tensor::from_array(([crops.len(), 3, HEIGHT, w], data)).map_err(ort_error)
}

fn decode_ctc(scores: &[f32], alphabet: &[String]) -> String {
    let (mut previous, mut count, mut confidence) = (0, 0, 0.0);
    let mut text = String::new();
    for row in scores.chunks_exact(alphabet.len()) {
        let mut best = 0;
        for (index, &score) in row.iter().enumerate().skip(1) {
            if score > row[best] {
                best = index;
            }
        }
        if best != 0 && best != previous {
            text.push_str(&alphabet[best]);
            confidence += (f64::from(row[best]) * 100_000.0).round_ties_even();
            count += 1;
        }
        previous = best;
    }
    if count == 0 || (confidence / f64::from(count)).round_ties_even() < 50_000.0 {
        text.clear();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapses_repeat_but_preserves_repeat_after_blank() {
        let alphabet = ["", "中", "文"].map(str::to_owned);
        let scores = [
            [0.05, 0.9, 0.05],
            [0.05, 0.9, 0.05],
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
        ]
        .concat();
        assert_eq!(decode_ctc(&scores, &alphabet), "中中文");
        assert_eq!(decode_ctc(&[0.3, 0.4, 0.3], &alphabet), "");
    }
}
