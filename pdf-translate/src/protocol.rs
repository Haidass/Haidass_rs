//! Newline-delimited JSON stdio protocol (`haidass-pdf-translate serve`), aligned with `haidass-asr`.
//!
//! Keeps the DocLayout-YOLO model loaded in memory across requests. Accepts no LLM credentials
//! and performs zero network I/O.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use haidass_pdf_translate::layout::{DetectConfig, DocLayoutModel, LayoutBox};
use haidass_pdf_translate::pdf::rebuild::RebuildOptions;
use haidass_pdf_translate::pdf::{ExtractPlan, extract_pdf, render_translated};

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Detect {
        id: String,
        image: PathBuf,
        #[serde(default)]
        conf: Option<f32>,
        #[serde(default)]
        iou: Option<f32>,
        #[serde(default)]
        imgsz: Option<u32>,
    },
    Extract {
        id: String,
        pdf: PathBuf,
        #[serde(default)]
        pages: Option<String>,
        #[serde(default)]
        conf: Option<f32>,
        #[serde(default)]
        iou: Option<f32>,
        #[serde(default)]
        imgsz: Option<u32>,
    },
    Render {
        id: String,
        pdf: PathBuf,
        plan: ExtractPlan,
        translations: HashMap<String, String>,
        #[serde(default)]
        font: Option<PathBuf>,
        #[serde(default)]
        font_index: u32,
        #[serde(default)]
        fallback_fonts: Vec<PathBuf>,
        #[serde(default)]
        output_mono: Option<PathBuf>,
        #[serde(default)]
        output_dual: Option<PathBuf>,
        #[serde(default = "default_true")]
        mask_original: bool,
    },
}

fn default_true() -> bool {
    true
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event<'a> {
    Ready {
        protocol: u32,
        load_ms: f64,
    },
    Detected {
        id: &'a str,
        elapsed_ms: f64,
        width: u32,
        height: u32,
        boxes: Vec<LayoutBox>,
    },
    Extracted {
        id: &'a str,
        elapsed_ms: f64,
        plan: ExtractPlan,
    },
    Rendered {
        id: &'a str,
        elapsed_ms: f64,
        output_mono: Option<String>,
        output_dual: Option<String>,
    },
    Error {
        id: Option<&'a str>,
        message: String,
    },
}

pub fn serve(model: &DocLayoutModel, load_ms: f64) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut writer = stdout.lock();

    emit(
        &mut writer,
        Event::Ready {
            protocol: 1,
            load_ms,
        },
    )?;

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let id_fallback = serde_json::from_str::<serde_json::Value>(trimmed)
                    .ok()
                    .and_then(|v| v.get("id")?.as_str().map(str::to_string));
                emit(
                    &mut writer,
                    Event::Error {
                        id: id_fallback.as_deref(),
                        message: format!("invalid request: {err}"),
                    },
                )?;
                continue;
            }
        };

        match req {
            Request::Detect {
                id,
                image,
                conf,
                iou,
                imgsz,
            } => {
                let start = Instant::now();
                let res = (|| -> Result<(u32, u32, Vec<LayoutBox>)> {
                    let img = image::open(&image)?.to_rgb8();
                    let cfg = DetectConfig {
                        imgsz: imgsz.unwrap_or_else(|| model.default_imgsz()),
                        conf_threshold: conf.unwrap_or(0.25),
                        iou_threshold: iou.unwrap_or(0.45),
                        ..DetectConfig::default()
                    };
                    let boxes = model.detect(&img, cfg)?;
                    Ok((img.width(), img.height(), boxes))
                })();
                match res {
                    Ok((width, height, boxes)) => emit(
                        &mut writer,
                        Event::Detected {
                            id: &id,
                            elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
                            width,
                            height,
                            boxes,
                        },
                    )?,
                    Err(err) => emit(
                        &mut writer,
                        Event::Error {
                            id: Some(&id),
                            message: format!("{err:#}"),
                        },
                    )?,
                }
            }
            Request::Extract {
                id,
                pdf,
                pages,
                conf,
                iou,
                imgsz,
            } => {
                let start = Instant::now();
                let cfg = DetectConfig {
                    imgsz: imgsz.unwrap_or_else(|| model.default_imgsz()),
                    conf_threshold: conf.unwrap_or(0.25),
                    iou_threshold: iou.unwrap_or(0.45),
                    ..DetectConfig::default()
                };
                match extract_pdf(&pdf, model, cfg, pages.as_deref()) {
                    Ok(plan) => emit(
                        &mut writer,
                        Event::Extracted {
                            id: &id,
                            elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
                            plan,
                        },
                    )?,
                    Err(err) => emit(
                        &mut writer,
                        Event::Error {
                            id: Some(&id),
                            message: format!("{err:#}"),
                        },
                    )?,
                }
            }
            Request::Render {
                id,
                pdf,
                plan,
                translations,
                font,
                font_index,
                fallback_fonts,
                output_mono,
                output_dual,
                mask_original,
            } => {
                let start = Instant::now();
                let opts = RebuildOptions {
                    mask_original,
                    output_mono: output_mono.clone(),
                    output_dual: output_dual.clone(),
                };
                match render_translated(
                    &pdf,
                    &plan,
                    &translations,
                    font.as_deref(),
                    font_index,
                    &fallback_fonts,
                    &opts,
                ) {
                    Ok(()) => emit(
                        &mut writer,
                        Event::Rendered {
                            id: &id,
                            elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
                            output_mono: output_mono.map(|p| p.to_string_lossy().into_owned()),
                            output_dual: output_dual.map(|p| p.to_string_lossy().into_owned()),
                        },
                    )?,
                    Err(err) => emit(
                        &mut writer,
                        Event::Error {
                            id: Some(&id),
                            message: format!("{err:#}"),
                        },
                    )?,
                }
            }
        }
    }

    Ok(())
}

fn emit(writer: &mut impl Write, event: Event<'_>) -> Result<()> {
    serde_json::to_writer(&mut *writer, &event)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}
