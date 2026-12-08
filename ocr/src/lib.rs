use std::{num::NonZeroU32, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, imageops::FilterType};
use llama_cpp_2::{
    context::params::LlamaContextParams,
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{LlamaModel, params::LlamaModelParams},
    mtmd::{
        MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunkType, MtmdInputText,
        mtmd_default_marker,
    },
    sampling::LlamaSampler,
};
use serde::Serialize;

const MAX_IMAGE_EDGE: u32 = 2048;
const IMAGE_TOKEN_EDGE: u32 = 32; // 16-pixel patches, spatial merge of 2.
const BATCH_SIZE: u32 = 512;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Task {
    Text,
    Document,
    Table,
    Formula,
}

impl Task {
    fn prompt(self) -> &'static str {
        match self {
            Self::Text => "Extract the text in the image.",
            Self::Document => concat!(
                "Extract all information from the main body of the document image and represent ",
                "it in markdown format, ignoring headers and footers. Tables should be expressed ",
                "in OTSL format, formulas in the document should be represented using LATEX ",
                "format, and the parsing should be organized according to the reading order."
            ),
            Self::Table => "Parse the table in the image into OTSL.",
            Self::Formula => {
                "Identify the formula in the image and represent it using LATEX format."
            }
        }
    }
}

/// One local session. The two GGUF weights are reused across calls to `recognize`.
pub struct OcrEngine {
    projector: MtmdContext,
    model: LlamaModel,
    backend: LlamaBackend,
    threads: i32,
}

#[derive(Debug, Serialize)]
pub struct Recognition {
    pub text: String,
    pub width: u32,
    pub height: u32,
    pub image_tokens: usize,
    pub input_tokens: usize,
    pub output_tokens: u32,
    pub reached_token_limit: bool,
    pub first_token_seconds: f64,
    pub generation_seconds: f64,
    pub total_seconds: f64,
}

impl OcrEngine {
    pub fn load(model: &Path, projector: &Path, threads: i32) -> Result<Self> {
        ensure!(
            (1..=64).contains(&threads),
            "threads must be between 1 and 64"
        );
        let backend = LlamaBackend::init()?;
        let model_params = LlamaModelParams::default()
            .with_n_gpu_layers(0)
            .with_load_mtp(false);
        let model = LlamaModel::load_from_file(&backend, model, &model_params)
            .with_context(|| format!("Could not load language weights from {}", model.display()))?;
        ensure!(
            model.meta_val_str("general.architecture")? == "qwen35",
            "expected Xiaomi-OCR-0 Qwen3.5 language weights"
        );
        let projector_path = projector.to_str().context("Projector path must be UTF-8")?;
        let projector_params = MtmdContextParams {
            use_gpu: false,
            print_timings: false,
            n_threads: threads,
            image_min_tokens: 64,
            image_max_tokens: (MAX_IMAGE_EDGE / IMAGE_TOKEN_EDGE).pow(2) as i32,
            ..Default::default()
        };
        let projector = MtmdContext::init_from_file(projector_path, &model, &projector_params)
            .with_context(|| format!("Could not load vision weights from {projector_path}"))?;
        ensure!(
            projector.support_vision() && projector.decode_use_mrope(),
            "expected a Qwen3.5 vision projector"
        );
        Ok(Self {
            projector,
            model,
            backend,
            threads,
        })
    }

    pub fn recognize(&mut self, image: &Path, task: Task, max_tokens: u32) -> Result<Recognition> {
        ensure!(
            (1..=4096).contains(&max_tokens),
            "max-tokens must be between 1 and 4096"
        );
        let start = Instant::now();
        let bitmap = load_image(image)
            .with_context(|| format!("Could not prepare image {}", image.display()))?;
        let width = bitmap.nx();
        let height = bitmap.ny();
        let marker = mtmd_default_marker();
        let prompt = task.prompt();
        let input = MtmdInputText {
            text: format!(
                "<|im_start|>user\n{marker}{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
            add_special: false,
            parse_special: true,
        };
        let chunks = self.projector.tokenize(input, &[&bitmap])?;
        let input_tokens = chunks.total_tokens();
        let image_tokens = (0..chunks.len())
            .filter_map(|i| chunks.get(i))
            .filter(|chunk| chunk.chunk_type() == MtmdInputChunkType::Image)
            .map(|chunk| chunk.n_tokens())
            .sum();
        let context_size = (u32::try_from(input_tokens)? + max_tokens).next_multiple_of(BATCH_SIZE);
        let context_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(context_size))
            .with_n_batch(BATCH_SIZE)
            .with_n_ubatch(BATCH_SIZE)
            .with_n_threads(self.threads)
            .with_n_threads_batch(self.threads)
            .with_offload_kqv(false)
            .with_op_offload(false);
        let mut context = self.model.new_context(&self.backend, context_params)?;
        let first_position = chunks.eval_chunks(
            &mut self.projector,
            &mut context,
            0,
            0,
            BATCH_SIZE as i32,
            true,
        )?;

        let vocab = self.model.vocab();
        let mut sampler = LlamaSampler::greedy();
        let mut batch = LlamaBatch::new(1, 1);
        let mut bytes = Vec::new();
        let mut generated = 0;
        let mut reached_token_limit = true;
        let mut token = sampler.sample(&context, -1);
        let first_token = Instant::now();
        for (position, i) in (first_position..).zip(0..max_tokens) {
            if vocab.is_eog(token) {
                reached_token_limit = false;
                break;
            }
            vocab.token_to_piece_into(token, &mut bytes, false, None);
            generated += 1;
            if i + 1 == max_tokens {
                break;
            }
            batch.clear();
            batch.add(token, position, &[0], true)?;
            context.decode(&mut batch)?;
            token = sampler.sample(&context, -1);
        }
        let finish = Instant::now();
        Ok(Recognition {
            text: String::from_utf8_lossy(&bytes).into_owned(),
            width,
            height,
            input_tokens,
            image_tokens,
            output_tokens: generated,
            reached_token_limit,
            first_token_seconds: (first_token - start).as_secs_f64(),
            generation_seconds: (finish - first_token).as_secs_f64(),
            total_seconds: (finish - start).as_secs_f64(),
        })
    }
}

fn load_image(path: &Path) -> Result<MtmdBitmap> {
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    if image.color().has_alpha() {
        let mut rgb = image.to_rgba8();
        for pixel in rgb.pixels_mut() {
            let alpha = u16::from(pixel[3]);
            for channel in &mut pixel.0[..3] {
                *channel = ((u16::from(*channel) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
            }
        }
        image = DynamicImage::ImageRgba8(rgb);
    }
    if image.width().max(image.height()) > MAX_IMAGE_EDGE {
        image = image.resize(MAX_IMAGE_EDGE, MAX_IMAGE_EDGE, FilterType::CatmullRom);
    }
    let rgb = image.into_rgb8();
    Ok(MtmdBitmap::from_image_data(
        rgb.width(),
        rgb.height(),
        rgb.as_raw(),
    )?)
}
