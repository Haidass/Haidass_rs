//! DocLayout-YOLO (DocStructBench) layout detection wrapper.

use std::path::Path;

use anyhow::{Result, ensure};
use image::{RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::onnx::{CompiledGraph, OnnxModel, Tensor};

/// The 10 DocStructBench document layout classes trained into DocLayout-YOLO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutClass {
    Title = 0,
    PlainText = 1,
    Abandon = 2,
    Figure = 3,
    FigureCaption = 4,
    Table = 5,
    TableCaption = 6,
    TableFootnote = 7,
    IsolateFormula = 8,
    FormulaCaption = 9,
}

impl LayoutClass {
    pub fn from_id(id: usize) -> Option<Self> {
        match id {
            0 => Some(Self::Title),
            1 => Some(Self::PlainText),
            2 => Some(Self::Abandon),
            3 => Some(Self::Figure),
            4 => Some(Self::FigureCaption),
            5 => Some(Self::Table),
            6 => Some(Self::TableCaption),
            7 => Some(Self::TableFootnote),
            8 => Some(Self::IsolateFormula),
            9 => Some(Self::FormulaCaption),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::PlainText => "plain text",
            Self::Abandon => "abandon",
            Self::Figure => "figure",
            Self::FigureCaption => "figure_caption",
            Self::Table => "table",
            Self::TableCaption => "table_caption",
            Self::TableFootnote => "table_footnote",
            Self::IsolateFormula => "isolate_formula",
            Self::FormulaCaption => "formula_caption",
        }
    }

    /// Whether blocks of this class contain translatable prose/captions by default
    /// (aligned with PDFMathTranslate / BabelDOC).
    pub fn is_translatable(self) -> bool {
        matches!(
            self,
            Self::Title
                | Self::PlainText
                | Self::FigureCaption
                | Self::TableCaption
                | Self::TableFootnote
        )
    }

    /// Whether blocks of this class are non-translatable regions whose pixels/vectors
    /// should be preserved verbatim.
    pub fn is_preserved(self) -> bool {
        matches!(
            self,
            Self::Abandon | Self::Figure | Self::Table | Self::IsolateFormula | Self::FormulaCaption
        )
    }
}

/// Axis-aligned bounding box in top-left-origin coordinates `[x0, y0, x1, y1]`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl BBox {
    pub fn width(self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    pub fn height(self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    pub fn area(self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(self) -> (f32, f32) {
        ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)
    }

    pub fn intersect_area(self, other: BBox) -> f32 {
        let ix0 = self.x0.max(other.x0);
        let iy0 = self.y0.max(other.y0);
        let ix1 = self.x1.min(other.x1);
        let iy1 = self.y1.min(other.y1);
        (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0)
    }

    pub fn iou(self, other: BBox) -> f32 {
        let inter = self.intersect_area(other);
        let union = self.area() + other.area() - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }

    pub fn contains_point(self, x: f32, y: f32) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }

    pub fn union(self, other: BBox) -> BBox {
        BBox {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutBox {
    pub class_id: usize,
    pub class: LayoutClass,
    pub label: String,
    pub score: f32,
    /// Coordinates in the caller's target coordinate system (pixel or PDF points, top-left origin).
    pub bbox: BBox,
}

#[derive(Debug, Clone, Copy)]
pub struct DetectConfig {
    pub imgsz: u32,
    pub stride: u32,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            imgsz: 1024,
            stride: 32,
            conf_threshold: 0.25,
            iou_threshold: 0.45,
        }
    }
}

pub struct DocLayoutModel {
    graph: CompiledGraph,
    stride: u32,
    default_imgsz: u32,
}

impl DocLayoutModel {
    pub fn load(path: &Path) -> Result<Self> {
        let model = OnnxModel::from_file(path)?;
        let stride = model
            .metadata
            .get("stride")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(32);
        let default_imgsz = model
            .metadata
            .get("imgsz")
            .and_then(|s| {
                s.trim_matches(|c| c == '[' || c == ']')
                    .split(',')
                    .next()
                    .and_then(|n| n.trim().parse::<u32>().ok())
            })
            .unwrap_or(1024);
        let graph = CompiledGraph::compile(model)?;
        Ok(Self {
            graph,
            stride,
            default_imgsz,
        })
    }

    pub fn default_imgsz(&self) -> u32 {
        self.default_imgsz
    }

    /// Detect document layout regions in an RGB image.
    /// Returned bounding boxes are in image pixel coordinates (`[0..width, 0..height]`, top-left origin).
    pub fn detect(&self, image: &RgbImage, cfg: DetectConfig) -> Result<Vec<LayoutBox>> {
        let orig_w = image.width();
        let orig_h = image.height();
        ensure!(orig_w > 0 && orig_h > 0, "input image is empty");

        let imgsz = if cfg.imgsz > 0 {
            cfg.imgsz
        } else {
            self.default_imgsz
        };
        let stride = if cfg.stride > 0 {
            cfg.stride
        } else {
            self.stride
        };

        let (input, scale, pad_x, pad_y) = letterbox_rgb(image, imgsz, stride)?;
        let output = self.graph.run(input)?;

        let mut boxes = decode_detections(
            &output,
            orig_w as f32,
            orig_h as f32,
            scale,
            pad_x,
            pad_y,
            cfg.conf_threshold,
        )?;

        if cfg.iou_threshold > 0.0 && cfg.iou_threshold < 1.0 {
            boxes = class_aware_nms(boxes, cfg.iou_threshold);
        }

        Ok(boxes)
    }
}

/// Ultralytics/DocLayout-YOLO stride-aligned letterbox preprocessing.
/// Pads with constant gray `114` and outputs NCHW `f32` normalized to `[0.0, 1.0]`.
fn letterbox_rgb(image: &RgbImage, imgsz: u32, stride: u32) -> Result<(Tensor, f32, f32, f32)> {
    let orig_w = image.width();
    let orig_h = image.height();

    let scale = (imgsz as f32 / orig_w as f32).min(imgsz as f32 / orig_h as f32);
    let new_w = ((orig_w as f32 * scale).round() as u32).max(1);
    let new_h = ((orig_h as f32 * scale).round() as u32).max(1);

    let pad_w_total = new_w.div_ceil(stride) * stride - new_w;
    let pad_h_total = new_h.div_ceil(stride) * stride - new_h;
    let pad_left = pad_w_total / 2;
    let pad_top = pad_h_total / 2;
    let dst_w = (new_w + pad_w_total) as usize;
    let dst_h = (new_h + pad_h_total) as usize;

    let resized = if new_w == orig_w && new_h == orig_h {
        image.clone()
    } else {
        image::imageops::resize(image, new_w, new_h, FilterType::Triangle)
    };

    let fill = 114.0f32 / 255.0;
    let plane = dst_h * dst_w;
    let mut data = vec![fill; 3 * plane];
    let raw = resized.as_raw();
    let nw = new_w as usize;
    let nh = new_h as usize;
    let pl = pad_left as usize;
    let pt = pad_top as usize;

    let (r_plane, rest) = data.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    for y in 0..nh {
        let dst_row = (y + pt) * dst_w + pl;
        let src_row = y * nw * 3;
        for x in 0..nw {
            let si = src_row + x * 3;
            let di = dst_row + x;
            r_plane[di] = raw[si] as f32 * (1.0 / 255.0);
            g_plane[di] = raw[si + 1] as f32 * (1.0 / 255.0);
            b_plane[di] = raw[si + 2] as f32 * (1.0 / 255.0);
        }
    }

    let tensor = Tensor::from_f32(vec![1, 3, dst_h, dst_w], data)?;
    Ok((tensor, scale, pad_left as f32, pad_top as f32))
}

fn decode_detections(
    output: &Tensor,
    orig_w: f32,
    orig_h: f32,
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    conf_threshold: f32,
) -> Result<Vec<LayoutBox>> {
    ensure!(
        output.shape.len() == 3 && output.shape[0] == 1 && output.shape[2] == 6,
        "expected YOLOv10 output shape [1, N, 6], got {:?}",
        output.shape
    );
    let rows = output.shape[1];
    let data = output.as_f32()?;
    let mut out = Vec::new();
    for i in 0..rows {
        let base = i * 6;
        let score = data[base + 4];
        if score < conf_threshold {
            continue;
        }
        let class_id = data[base + 5].round() as usize;
        let Some(class) = LayoutClass::from_id(class_id) else {
            continue;
        };
        let x0 = ((data[base] - pad_x) / scale).clamp(0.0, orig_w);
        let y0 = ((data[base + 1] - pad_y) / scale).clamp(0.0, orig_h);
        let x1 = ((data[base + 2] - pad_x) / scale).clamp(0.0, orig_w);
        let y1 = ((data[base + 3] - pad_y) / scale).clamp(0.0, orig_h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        out.push(LayoutBox {
            class_id,
            class,
            label: class.name().to_string(),
            score,
            bbox: BBox { x0, y0, x1, y1 },
        });
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(out)
}

fn class_aware_nms(boxes: Vec<LayoutBox>, iou_threshold: f32) -> Vec<LayoutBox> {
    let mut kept: Vec<LayoutBox> = Vec::with_capacity(boxes.len());
    for candidate in boxes {
        let suppressed = kept
            .iter()
            .any(|k| k.class_id == candidate.class_id && k.bbox.iou(candidate.bbox) > iou_threshold);
        if !suppressed {
            kept.push(candidate);
        }
    }
    kept
}
