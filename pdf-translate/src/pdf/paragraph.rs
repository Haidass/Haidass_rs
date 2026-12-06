//! Layout-aware paragraph grouping, XY-cut multi-column ordering, and formula placeholder extraction.

use serde::{Deserialize, Serialize};

use crate::layout::{BBox, LayoutBox, LayoutClass};
use crate::pdf::extract::ExtractedGlyph;
use crate::pdf::formula::{InlineFormula, is_formula_glyph};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    Left,
    Center,
    Justify,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParagraphBlock {
    /// Stable block identifier across extract -> translate -> render (e.g. "p1-b0").
    pub id: String,
    /// 1-based page number.
    pub page: usize,
    /// Detected semantic layout class.
    pub class: LayoutClass,
    /// Overall block bounding box in top-left-origin PDF points.
    pub bbox: BBox,
    /// Tight per-line erase rectangles so masking original text never clips nearby figures or formulas.
    pub erase_rects: Vec<BBox>,
    /// Median font size of prose glyphs in PDF points.
    pub font_size: f32,
    /// Estimated vertical line height in PDF points.
    pub line_height: f32,
    /// Whether the majority of glyphs in the block are bold (e.g. headings).
    pub is_bold: bool,
    /// Detected horizontal alignment.
    pub align: TextAlign,
    /// Translatable source text with inline formulas protected as `{v0}`, `{v1}`, ...
    pub source_text: String,
    /// Recorded inline formulas corresponding to `{vN}` placeholders in `source_text`.
    pub formulas: Vec<InlineFormula>,
}

/// Group extracted page glyphs into ordered, translatable paragraphs using DocLayout-YOLO boxes.
pub fn build_page_paragraphs(
    page_number: usize,
    page_w: f32,
    page_h: f32,
    layout_boxes: &[LayoutBox],
    glyphs: &[ExtractedGlyph],
) -> Vec<ParagraphBlock> {
    if glyphs.is_empty() {
        return Vec::new();
    }

    // Separate preserved non-translatable boxes (figures, tables, isolated formulas, abandon)
    // from translatable boxes. Preserved boxes take priority to avoid clobbering equations/figures.
    let preserved: Vec<&LayoutBox> = layout_boxes
        .iter()
        .filter(|b| b.class.is_preserved())
        .collect();
    let mut translatable: Vec<&LayoutBox> = layout_boxes
        .iter()
        .filter(|b| b.class.is_translatable())
        .collect();

    if translatable.is_empty() {
        return Vec::new();
    }

    // Sort translatable boxes in multi-column academic reading order via recursive XY-Cut.
    let ordered_indices = xy_cut_order(&translatable, page_w, page_h);
    translatable = ordered_indices.into_iter().map(|i| translatable[i]).collect();

    // Assign each glyph to at most one translatable box (skipping any glyph inside a preserved box).
    let mut buckets: Vec<Vec<&ExtractedGlyph>> = vec![Vec::new(); translatable.len()];

    for g in glyphs {
        let (cx, cy) = g.bbox.center();
        let inside_preserved = preserved.iter().any(|p| {
            // Only let a preserved box veto a glyph if no translatable caption box more tightly encloses it
            // with higher confidence, or if the preserved box is IsolateFormula / Figure / Table / Abandon.
            let in_p = p.bbox.contains_point(cx, cy) || overlap_ratio(g.bbox, p.bbox) > 0.5;
            if !in_p {
                return false;
            }
            if p.class == LayoutClass::IsolateFormula || p.class == LayoutClass::Abandon {
                return true;
            }
            // For Figure/Table, allow FigureCaption/TableCaption/TableFootnote that may slightly overlap border.
            let in_caption = translatable.iter().any(|t| {
                matches!(
                    t.class,
                    LayoutClass::FigureCaption
                        | LayoutClass::TableCaption
                        | LayoutClass::TableFootnote
                ) && t.bbox.contains_point(cx, cy)
            });
            !in_caption
        });
        if inside_preserved {
            continue;
        }

        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f32;
        for (idx, tbox) in translatable.iter().enumerate() {
            let ov = overlap_ratio(g.bbox, tbox.bbox);
            if ov > 0.35 || tbox.bbox.contains_point(cx, cy) {
                let score = ov + if tbox.bbox.contains_point(cx, cy) { 0.5 } else { 0.0 };
                if score > best_score {
                    best_score = score;
                    best_idx = Some(idx);
                }
            }
        }
        if let Some(idx) = best_idx {
            buckets[idx].push(g);
        }
    }

    let mut blocks = Vec::new();
    for (box_idx, (tbox, bucket)) in translatable.iter().zip(buckets.into_iter()).enumerate() {
        if bucket.is_empty() {
            continue;
        }
        if let Some(block) = build_block(page_number, page_w, box_idx, tbox, &bucket) {
            blocks.push(block);
        }
    }

    // Re-number IDs sequentially after skipping empty blocks.
    for (i, b) in blocks.iter_mut().enumerate() {
        b.id = format!("p{page_number}-b{i}");
    }
    blocks
}

fn overlap_ratio(inner: BBox, outer: BBox) -> f32 {
    let area = inner.area();
    if area <= 0.0 {
        return 0.0;
    }
    inner.intersect_area(outer) / area
}

fn build_block(
    page_number: usize,
    page_w: f32,
    temp_idx: usize,
    layout: &LayoutBox,
    glyphs: &[&ExtractedGlyph],
) -> Option<ParagraphBlock> {
    // 1. Cluster glyphs into visual text lines.
    let mut sorted: Vec<&ExtractedGlyph> = glyphs.to_vec();
    sorted.sort_by(|a, b| a.baseline_y.total_cmp(&b.baseline_y));

    let mut lines: Vec<Vec<&ExtractedGlyph>> = Vec::new();
    for g in sorted {
        let matched = lines.iter_mut().find(|line| {
            let ref_y = line[0].baseline_y;
            let ref_sz = line[0].font_size.max(g.font_size);
            (g.baseline_y - ref_y).abs() <= ref_sz * 0.55
        });
        if let Some(line) = matched {
            line.push(g);
        } else {
            lines.push(vec![g]);
        }
    }

    // Sort lines top-to-bottom by median baseline, and glyphs within each line left-to-right.
    lines.sort_by(|a, b| median_baseline(a).total_cmp(&median_baseline(b)));
    for line in &mut lines {
        line.sort_by(|a, b| a.bbox.x0.total_cmp(&b.bbox.x0));
    }

    // Compute overall prose font size, bold ratio, line height, tight bbox, and per-line erase rects.
    let mut sizes: Vec<f32> = glyphs.iter().map(|g| g.font_size).collect();
    sizes.sort_by(f32::total_cmp);
    let font_size = sizes[sizes.len() / 2].clamp(6.0, 48.0);

    let bold_count = glyphs.iter().filter(|g| g.is_bold).count();
    let is_bold =
        layout.class == LayoutClass::Title || (bold_count * 2 >= glyphs.len() && glyphs.len() >= 3);

    let line_baselines: Vec<f32> = lines.iter().map(|l| median_baseline(l)).collect();
    let mut diffs: Vec<f32> = line_baselines
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > font_size * 0.7 && d < font_size * 2.5)
        .collect();
    diffs.sort_by(f32::total_cmp);
    let line_height = if diffs.is_empty() {
        font_size * 1.25
    } else {
        diffs[diffs.len() / 2]
    };

    let mut erase_rects = Vec::with_capacity(lines.len());
    let mut union_box: Option<BBox> = None;
    for line in &lines {
        let mut lb = line[0].bbox;
        for g in &line[1..] {
            lb = lb.union(g.bbox);
        }
        // Slight padding so ascenders/descenders are cleanly covered without hitting neighbors.
        let padded = BBox {
            x0: (lb.x0 - 0.8).max(0.0),
            y0: (lb.y0 - 0.6).max(0.0),
            x1: lb.x1 + 0.8,
            y1: lb.y1 + 0.8,
        };
        erase_rects.push(padded);
        union_box = Some(match union_box {
            Some(u) => u.union(lb),
            None => lb,
        });
    }

    let text_bbox = union_box?;
    // Use the wider horizontal extent of layout box vs extracted glyphs so wrapped CJK text
    // has full column width while never exceeding the column bounds.
    let bbox = BBox {
        x0: layout.bbox.x0.min(text_bbox.x0),
        y0: text_bbox.y0.min(layout.bbox.y0),
        x1: layout.bbox.x1.max(text_bbox.x1),
        y1: text_bbox.y1.max(layout.bbox.y1),
    };

    // Detect alignment (centered titles / captions vs left/justified body).
    let align = detect_alignment(&lines, bbox, page_w, layout.class);

    // 2. Reconstruct text line-by-line with inline formula `{vN}` placeholder protection.
    let mut formulas: Vec<InlineFormula> = Vec::new();
    let mut line_strings: Vec<String> = Vec::with_capacity(lines.len());

    for line in &lines {
        let med_y = median_baseline(line);
        let mut line_sizes: Vec<f32> = line.iter().map(|g| g.font_size).collect();
        line_sizes.sort_by(f32::total_cmp);
        let med_sz = line_sizes[line_sizes.len() / 2];

        // Classify each glyph in the line as formula vs prose.
        let mut flags: Vec<bool> = line
            .iter()
            .map(|g| is_formula_glyph(g, med_sz, med_y))
            .collect();

        // Context expansion: operators/digits/brackets directly bridging two formula glyphs become formula too.
        for i in 1..flags.len().saturating_sub(1) {
            if !flags[i] && flags[i - 1] && flags[i + 1] {
                let t = line[i].text.trim();
                if t.len() <= 2
                    && t.chars().all(|c| {
                        c.is_ascii_digit()
                            || matches!(
                                c,
                                '=' | '+' | '-' | '/' | '*' | '(' | ')' | '[' | ']' | ',' | '.' | ':' | '|' | '^' | '_'
                            )
                    })
                {
                    flags[i] = true;
                }
            }
        }

        let mut line_out = String::new();
        let mut i = 0;
        while i < line.len() {
            if i > 0 {
                let gap = line[i].bbox.x0 - line[i - 1].bbox.x1;
                if gap > med_sz * 0.13 && !line_out.ends_with(' ') {
                    line_out.push(' ');
                }
            }

            if flags[i] {
                // Collect contiguous formula run (allowing small intra-formula spaces).
                let mut f_text = String::new();
                let mut f_box = line[i].bbox;
                let mut f_sz = line[i].font_size;
                let mut j = i;
                while j < line.len() && flags[j] {
                    if j > i {
                        let gap = line[j].bbox.x0 - line[j - 1].bbox.x1;
                        if gap > med_sz * 0.85 {
                            break;
                        }
                        if gap > med_sz * 0.14 && !f_text.ends_with(' ') {
                            f_text.push(' ');
                        }
                    }
                    f_text.push_str(&line[j].text);
                    f_box = f_box.union(line[j].bbox);
                    f_sz = f_sz.max(line[j].font_size);
                    j += 1;
                }
                let trimmed = f_text.trim().to_string();
                if trimmed.is_empty() {
                    i = j;
                    continue;
                }
                // Keep trivial single punctuation or plain ASCII word out of formula placeholders.
                let is_trivial = trimmed.chars().count() == 1
                    && trimmed
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_punctuation());
                if is_trivial {
                    line_out.push_str(&trimmed);
                } else {
                    let id = formulas.len();
                    let placeholder = format!("{{v{id}}}");
                    formulas.push(InlineFormula {
                        id,
                        placeholder: placeholder.clone(),
                        text: trimmed,
                        bbox: f_box,
                        font_size: f_sz,
                    });
                    line_out.push_str(&placeholder);
                }
                i = j;
            } else {
                line_out.push_str(&line[i].text);
                i += 1;
            }
        }

        let cleaned = collapse_spaces(&line_out);
        if !cleaned.is_empty() {
            line_strings.push(cleaned);
        }
    }

    // Merge lines with hyphenation handling ("algo-" + "rithm" -> "algorithm").
    let mut source_text = String::new();
    for line_str in line_strings {
        if source_text.is_empty() {
            source_text.push_str(&line_str);
        } else if source_text.ends_with('-')
            && !source_text.ends_with("--")
            && line_str
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_lowercase())
        {
            source_text.pop();
            source_text.push_str(&line_str);
        } else {
            source_text.push(' ');
            source_text.push_str(&line_str);
        }
    }

    let source_text = source_text.trim().to_string();
    if source_text.is_empty() || source_text.chars().all(|c| c.is_whitespace()) {
        return None;
    }

    Some(ParagraphBlock {
        id: format!("p{page_number}-b{temp_idx}"),
        page: page_number,
        class: layout.class,
        bbox,
        erase_rects,
        font_size,
        line_height,
        is_bold,
        align,
        source_text,
        formulas,
    })
}

fn median_baseline(line: &[&ExtractedGlyph]) -> f32 {
    let mut ys: Vec<f32> = line.iter().map(|g| g.baseline_y).collect();
    ys.sort_by(f32::total_cmp);
    ys[ys.len() / 2]
}

fn detect_alignment(
    lines: &[Vec<&ExtractedGlyph>],
    bbox: BBox,
    page_w: f32,
    class: LayoutClass,
) -> TextAlign {
    if class == LayoutClass::Title && lines.len() <= 3 {
        let box_center = (bbox.x0 + bbox.x1) * 0.5;
        let page_center = page_w * 0.5;
        if (box_center - page_center).abs() < 24.0 && bbox.width() < page_w * 0.72 {
            return TextAlign::Center;
        }
        let mut centered = 0usize;
        for line in lines {
            let lx0 = line.first().map_or(bbox.x0, |g| g.bbox.x0);
            let lx1 = line.last().map_or(bbox.x1, |g| g.bbox.x1);
            let left_margin = (lx0 - bbox.x0).max(0.0);
            let right_margin = (bbox.x1 - lx1).max(0.0);
            if left_margin > 8.0 && (left_margin - right_margin).abs() < 12.0 {
                centered += 1;
            }
        }
        if centered == lines.len() {
            return TextAlign::Center;
        }
    }
    TextAlign::Left
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Recursive XY-Cut ordering for multi-column academic papers.
fn xy_cut_order(boxes: &[&LayoutBox], page_w: f32, page_h: f32) -> Vec<usize> {
    let all: Vec<usize> = (0..boxes.len()).collect();
    xy_cut_recurse(boxes, all, page_w, page_h, 0)
}

fn xy_cut_recurse(
    boxes: &[&LayoutBox],
    mut indices: Vec<usize>,
    page_w: f32,
    page_h: f32,
    depth: usize,
) -> Vec<usize> {
    if indices.len() <= 1 || depth > 12 {
        return indices;
    }

    // Try vertical column cut first when there is a clean gutter (no full-width block spans across it),
    // so multi-column bodies are read top-to-bottom per column rather than across columns row-by-row.
    if let Some(cols) = split_by_axis(boxes, &indices, false, page_w * 0.015) {
        let mut out = Vec::with_capacity(indices.len());
        for col in cols {
            out.extend(xy_cut_recurse(boxes, col, page_w, page_h, depth + 1));
        }
        return out;
    }

    // Otherwise cut horizontally (peeling off full-width headers/abstracts/tables), while merging
    // consecutive bands that belong to the same multi-column section so columns are read top-to-bottom.
    if let Some(raw_bands) = split_by_axis(boxes, &indices, true, page_h * 0.008) {
        let mut merged_bands: Vec<Vec<usize>> = Vec::with_capacity(raw_bands.len());
        for band in raw_bands {
            if let Some(prev) = merged_bands.last_mut() {
                let mut combined = prev.clone();
                combined.extend_from_slice(&band);
                if split_by_axis(boxes, &combined, false, page_w * 0.015).is_some() {
                    *prev = combined;
                    continue;
                }
            }
            merged_bands.push(band);
        }
        if merged_bands.len() > 1 {
            let mut out = Vec::with_capacity(indices.len());
            for band in merged_bands {
                out.extend(xy_cut_recurse(boxes, band, page_w, page_h, depth + 1));
            }
            return out;
        }
    }

    // Fallback: top-to-bottom, then left-to-right.
    indices.sort_by(|&a, &b| {
        boxes[a]
            .bbox
            .y0
            .total_cmp(&boxes[b].bbox.y0)
            .then_with(|| boxes[a].bbox.x0.total_cmp(&boxes[b].bbox.x0))
    });
    indices
}

fn split_by_axis(
    boxes: &[&LayoutBox],
    indices: &[usize],
    horizontal: bool,
    min_gap: f32,
) -> Option<Vec<Vec<usize>>> {
    let mut items: Vec<(usize, f32, f32)> = indices
        .iter()
        .map(|&i| {
            let b = boxes[i].bbox;
            if horizontal {
                (i, b.y0, b.y1)
            } else {
                (i, b.x0, b.x1)
            }
        })
        .collect();
    items.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut cur_group = vec![items[0].0];
    let mut cur_end = items[0].2;

    for &(idx, start, end) in &items[1..] {
        if start > cur_end + min_gap {
            groups.push(cur_group);
            cur_group = vec![idx];
            cur_end = end;
        } else {
            cur_group.push(idx);
            cur_end = cur_end.max(end);
        }
    }
    groups.push(cur_group);

    if groups.len() > 1 { Some(groups) } else { None }
}
