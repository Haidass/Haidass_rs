mod protocol;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;

use haidass_pdf_translate::layout::{DetectConfig, DocLayoutModel, LayoutBox};
use haidass_pdf_translate::pdf::rebuild::RebuildOptions;
use haidass_pdf_translate::pdf::{
    ExtractPlan, extract_pdf, parse_translations_json, render_translated,
};

#[derive(Parser)]
#[command(
    version,
    about = "100% pure-Rust offline PDF layout analysis, formula-preserving extraction, and re-typesetting engine"
)]
struct Cli {
    /// Number of CPU worker threads (defaults to available logical cores).
    #[arg(long, global = true, value_parser = clap::value_parser!(u8).range(1..=128))]
    threads: Option<u8>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run DocLayout-YOLO layout detection on a single PNG/JPEG page image.
    Detect {
        /// Path to doclayout_yolo_docstructbench_imgsz1024.onnx.
        #[arg(long, value_name = "ONNX_PATH")]
        model: PathBuf,
        /// Input PNG or JPEG page image.
        image: PathBuf,
        /// Confidence threshold (default: 0.25).
        #[arg(long, default_value_t = 0.25)]
        conf: f32,
        /// NMS IoU threshold (default: 0.45).
        #[arg(long, default_value_t = 0.45)]
        iou: f32,
        /// Target longest-edge inference resolution (default: 1024).
        #[arg(long, default_value_t = 1024)]
        imgsz: u32,
        /// Optional output JSON path (prints to stdout when omitted).
        #[arg(long, short)]
        output: Option<PathBuf>,
    },

    /// Analyze a PDF with DocLayout-YOLO and extract formula-protected translatable paragraphs as JSON.
    Extract {
        /// Path to doclayout_yolo_docstructbench_imgsz1024.onnx.
        #[arg(long, value_name = "ONNX_PATH")]
        model: PathBuf,
        /// Input PDF file.
        pdf: PathBuf,
        /// Optional 1-based page selection, e.g. "1,3-5".
        #[arg(long)]
        pages: Option<String>,
        /// Confidence threshold (default: 0.25).
        #[arg(long, default_value_t = 0.25)]
        conf: f32,
        /// NMS IoU threshold (default: 0.45).
        #[arg(long, default_value_t = 0.45)]
        iou: f32,
        /// Target longest-edge inference resolution (default: 1024).
        #[arg(long, default_value_t = 1024)]
        imgsz: u32,
        /// Optional output JSON plan path (prints to stdout when omitted).
        #[arg(long, short)]
        output: Option<PathBuf>,
    },

    /// Re-typeset translated paragraphs back onto the original PDF while preserving layout and formulas.
    Render {
        /// Original PDF file.
        pdf: PathBuf,
        /// Extraction plan JSON produced by `extract`.
        #[arg(long)]
        plan: PathBuf,
        /// Translations JSON mapping block IDs (e.g. "p1-b0") to translated strings.
        #[arg(long)]
        translations: PathBuf,
        /// Optional CJK TrueType/OpenType font file (auto-discovers a system CJK font when omitted).
        #[arg(long)]
        font: Option<PathBuf>,
        /// Font face index inside a `.ttc` / `.otc` collection (default: 0).
        #[arg(long, default_value_t = 0)]
        font_index: u32,
        /// Optional math/symbol fallback font file(s) (repeatable; auto-discovered when omitted).
        #[arg(long = "fallback-font", value_name = "PATH")]
        fallback_fonts: Vec<PathBuf>,
        /// Output path for the translated mono PDF.
        #[arg(long)]
        output_mono: Option<PathBuf>,
        /// Output path for the interleaved bilingual dual PDF.
        #[arg(long)]
        output_dual: Option<PathBuf>,
        /// Disable white masking of original text lines (debug overlay mode).
        #[arg(long, default_value_t = false)]
        no_mask: bool,
    },

    /// Keep DocLayout-YOLO loaded and exchange newline-delimited JSON over stdin/stdout.
    Serve {
        /// Path to doclayout_yolo_docstructbench_imgsz1024.onnx.
        #[arg(long, value_name = "ONNX_PATH")]
        model: PathBuf,
    },
}

#[derive(Serialize)]
struct DetectReport {
    image: String,
    width: u32,
    height: u32,
    load_ms: f64,
    inference_ms: f64,
    boxes: Vec<LayoutBox>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(threads) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(usize::from(threads))
            .build_global()
            .context("failed to configure Rayon thread pool")?;
    }

    match cli.command {
        Command::Detect {
            model,
            image,
            conf,
            iou,
            imgsz,
            output,
        } => {
            let t0 = Instant::now();
            let detector = DocLayoutModel::load(&model)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1_000.0;

            let rgb = image::open(&image)
                .with_context(|| format!("cannot open image {}", image.display()))?
                .to_rgb8();

            let t1 = Instant::now();
            let boxes = detector.detect(
                &rgb,
                DetectConfig {
                    imgsz,
                    conf_threshold: conf,
                    iou_threshold: iou,
                    ..DetectConfig::default()
                },
            )?;
            let inference_ms = t1.elapsed().as_secs_f64() * 1_000.0;

            let report = DetectReport {
                image: image.to_string_lossy().into_owned(),
                width: rgb.width(),
                height: rgb.height(),
                load_ms,
                inference_ms,
                boxes,
            };
            write_json_output(output.as_deref(), &report)
        }

        Command::Extract {
            model,
            pdf,
            pages,
            conf,
            iou,
            imgsz,
            output,
        } => {
            let detector = DocLayoutModel::load(&model)?;
            let plan = extract_pdf(
                &pdf,
                &detector,
                DetectConfig {
                    imgsz,
                    conf_threshold: conf,
                    iou_threshold: iou,
                    ..DetectConfig::default()
                },
                pages.as_deref(),
            )?;
            write_json_output(output.as_deref(), &plan)
        }

        Command::Render {
            pdf,
            plan,
            translations,
            font,
            font_index,
            fallback_fonts,
            output_mono,
            output_dual,
            no_mask,
        } => {
            let plan_raw = fs::read_to_string(&plan)
                .with_context(|| format!("cannot read plan {}", plan.display()))?;
            let parsed_plan: ExtractPlan =
                serde_json::from_str(&plan_raw).context("invalid extract plan JSON")?;

            let trans_raw = fs::read_to_string(&translations)
                .with_context(|| format!("cannot read translations {}", translations.display()))?;
            let trans_map = parse_translations_json(&trans_raw)?;

            let options = RebuildOptions {
                mask_original: !no_mask,
                output_mono,
                output_dual,
            };
            render_translated(
                &pdf,
                &parsed_plan,
                &trans_map,
                font.as_deref(),
                font_index,
                &fallback_fonts,
                &options,
            )
        }

        Command::Serve { model } => {
            let t0 = Instant::now();
            let detector = DocLayoutModel::load(&model)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            protocol::serve(&detector, load_ms)
        }
    }
}

fn write_json_output<T: Serialize>(output: Option<&Path>, value: &T) -> Result<()> {
    let json = serde_json::to_string_pretty(value)?;
    if let Some(path) = output {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, format!("{json}\n"))
            .with_context(|| format!("cannot write {}", path.display()))?;
    } else {
        println!("{json}");
    }
    Ok(())
}
