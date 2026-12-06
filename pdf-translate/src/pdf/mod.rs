//! Pure-Rust PDF rendering, text/formula extraction, paragraph grouping, and layout-preserving rebuild.

pub mod extract;
pub mod font;
pub mod formula;
pub mod paragraph;
pub mod raster;
pub mod rebuild;

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use hayro_syntax::Pdf;
use serde::{Deserialize, Serialize};

use crate::layout::{BBox, DetectConfig, DocLayoutModel, LayoutBox};
use crate::pdf::extract::extract_page_glyphs;
use crate::pdf::font::LoadedFont;
use crate::pdf::paragraph::{ParagraphBlock, build_page_paragraphs};
use crate::pdf::raster::render_page_rgb;
use crate::pdf::rebuild::{RebuildOptions, rebuild_pdf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageLayout {
    pub page: usize,
    pub width_pt: f32,
    pub height_pt: f32,
    pub layout_boxes: Vec<LayoutBox>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractPlan {
    pub schema: u32,
    pub source_pdf: String,
    pub page_count: usize,
    pub pages: Vec<PageLayout>,
    pub blocks: Vec<ParagraphBlock>,
}

/// Optional translation JSON formats accepted by `render` / `serve`:
/// - `{"p1-b0": "译文...", ...}` (flat map)
/// - `{"translations": {"p1-b0": "译文...", ...}}`
/// - `[{"id": "p1-b0", "translated_text": "译文..."}, ...]` (or `"text"` / `"translation"`)
pub fn parse_translations_json(raw: &str) -> Result<HashMap<String, String>> {
    let val: serde_json::Value =
        serde_json::from_str(raw).context("invalid translations JSON")?;

    if let Some(obj) = val.as_object() {
        if let Some(inner) = obj.get("translations").and_then(|v| v.as_object()) {
            let mut map = HashMap::with_capacity(inner.len());
            for (k, v) in inner {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_string());
                }
            }
            return Ok(map);
        }
        if let Some(arr) = obj.get("blocks").and_then(|v| v.as_array()) {
            return parse_translation_array(arr);
        }
        let mut map = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_string());
            }
        }
        return Ok(map);
    }

    if let Some(arr) = val.as_array() {
        return parse_translation_array(arr);
    }

    Err(anyhow!(
        "translations JSON must be an object mapping block IDs to text, or an array of {{id, translated_text}}"
    ))
}

fn parse_translation_array(arr: &[serde_json::Value]) -> Result<HashMap<String, String>> {
    let mut map = HashMap::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let text = obj
            .get("translated_text")
            .or_else(|| obj.get("translation"))
            .or_else(|| obj.get("text"))
            .and_then(|v| v.as_str());
        if let Some(t) = text {
            map.insert(id.to_string(), t.to_string());
        }
    }
    Ok(map)
}

/// Parse 1-based page specification like `"1,3-5"` into sorted 0-based page indices.
pub fn parse_page_selection(spec: Option<&str>, total_pages: usize) -> Result<Vec<usize>> {
    let Some(spec) = spec else {
        return Ok((0..total_pages).collect());
    };
    let mut selected = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            let start: usize = a
                .trim()
                .parse()
                .with_context(|| format!("invalid page start '{a}'"))?;
            let end: usize = b
                .trim()
                .parse()
                .with_context(|| format!("invalid page end '{b}'"))?;
            ensure!(
                start >= 1 && end >= start && end <= total_pages,
                "page range {start}-{end} out of bounds 1..={total_pages}"
            );
            for p in start..=end {
                if !selected.contains(&(p - 1)) {
                    selected.push(p - 1);
                }
            }
        } else {
            let p: usize = part
                .parse()
                .with_context(|| format!("invalid page number '{part}'"))?;
            ensure!(
                p >= 1 && p <= total_pages,
                "page {p} out of bounds 1..={total_pages}"
            );
            if !selected.contains(&(p - 1)) {
                selected.push(p - 1);
            }
        }
    }
    ensure!(!selected.is_empty(), "no pages selected");
    Ok(selected)
}

/// Run DocLayout-YOLO + pure-Rust PDF text & formula extraction on the selected pages.
pub fn extract_pdf(
    pdf_path: &Path,
    model: &DocLayoutModel,
    detect_cfg: DetectConfig,
    pages_spec: Option<&str>,
) -> Result<ExtractPlan> {
    let bytes =
        fs::read(pdf_path).with_context(|| format!("cannot read PDF {}", pdf_path.display()))?;
    let pdf = Pdf::new(Arc::new(bytes))
        .map_err(|e| anyhow!("cannot parse PDF {}: {e:?}", pdf_path.display()))?;
    let page_count = pdf.pages().len();
    let indices = parse_page_selection(pages_spec, page_count)?;

    let mut page_layouts = Vec::with_capacity(indices.len());
    let mut all_blocks = Vec::new();

    for page_idx in indices {
        let rendered = render_page_rgb(&pdf, page_idx, detect_cfg.imgsz)?;
        let pixel_boxes = model.detect(&rendered.image, detect_cfg)?;

        // Map detected boxes from raster pixel coordinates into PDF points (top-left origin).
        let inv_scale = 1.0 / rendered.scale;
        let pt_boxes: Vec<LayoutBox> = pixel_boxes
            .into_iter()
            .map(|mut b| {
                b.bbox = BBox {
                    x0: (b.bbox.x0 * inv_scale).clamp(0.0, rendered.width_pt),
                    y0: (b.bbox.y0 * inv_scale).clamp(0.0, rendered.height_pt),
                    x1: (b.bbox.x1 * inv_scale).clamp(0.0, rendered.width_pt),
                    y1: (b.bbox.y1 * inv_scale).clamp(0.0, rendered.height_pt),
                };
                b
            })
            .collect();

        let extracted = extract_page_glyphs(&pdf, page_idx)?;
        let blocks = build_page_paragraphs(
            page_idx + 1,
            rendered.width_pt,
            rendered.height_pt,
            &pt_boxes,
            &extracted.glyphs,
        );

        page_layouts.push(PageLayout {
            page: page_idx + 1,
            width_pt: rendered.width_pt,
            height_pt: rendered.height_pt,
            layout_boxes: pt_boxes,
        });
        all_blocks.extend(blocks);
    }

    Ok(ExtractPlan {
        schema: 1,
        source_pdf: pdf_path.to_string_lossy().into_owned(),
        page_count,
        pages: page_layouts,
        blocks: all_blocks,
    })
}

/// Rebuild translated PDF(s) from a previously extracted plan + translations map.
pub fn render_translated(
    pdf_path: &Path,
    plan: &ExtractPlan,
    translations: &HashMap<String, String>,
    font_path: Option<&Path>,
    font_index: u32,
    options: &RebuildOptions,
) -> Result<()> {
    let font = match font_path {
        Some(p) => LoadedFont::from_file(p, font_index)?,
        None => {
            let (auto_path, auto_idx) = LoadedFont::discover_system_cjk()?;
            LoadedFont::from_file(&auto_path, auto_idx)?
        }
    };
    rebuild_pdf(pdf_path, &plan.blocks, translations, &font, options)
}
