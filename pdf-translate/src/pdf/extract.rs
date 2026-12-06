//! Pure-Rust PDF positioned glyph extraction via `hayro-interpret`.

use anyhow::{Result, anyhow};
use hayro_interpret::font::{Glyph, GlyphRun};
use hayro_interpret::hayro_cmap::BfString;
use hayro_interpret::hayro_syntax::Pdf;
use hayro_interpret::util::TransformExt;
use hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask, interpret_page,
};
use hayro_interpret::kurbo::{Affine, BezPath, Rect};

use crate::layout::BBox;

#[derive(Debug, Clone)]
pub struct ExtractedGlyph {
    pub text: String,
    pub bbox: BBox,
    pub baseline_x: f32,
    pub baseline_y: f32,
    pub font_size: f32,
    pub advance: f32,
    pub font_name: String,
    pub is_italic: bool,
    pub is_bold: bool,
    pub is_monospace: bool,
}

#[derive(Debug, Clone)]
pub struct ExtractedPageChars {
    pub page_number: usize,
    pub width_pt: f32,
    pub height_pt: f32,
    pub glyphs: Vec<ExtractedGlyph>,
}

struct TextExtractDevice {
    page_w: f32,
    page_h: f32,
    glyphs: Vec<ExtractedGlyph>,
}

impl TextExtractDevice {
    fn new(page_w: f32, page_h: f32) -> Self {
        Self {
            page_w,
            page_h,
            glyphs: Vec::new(),
        }
    }
}

impl<'a> Device<'a> for TextExtractDevice {
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(&mut self, _: f32, _: Option<SoftMask<'a>>, _: BlendMode) {}
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}

    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        _draw_mode: &DrawMode,
    ) {
        for pos_glyph in glyph_run.glyphs() {
            let full: Affine = props.transform * pos_glyph.transform();
            let [a, b, c, d, e, f] = full.as_coeffs();

            // `hayro-interpret` scales outline glyphs by 1/1000 in glyph transform.
            let scale_x = a.hypot(b) as f32;
            let scale_y = c.hypot(d) as f32;
            let font_size = (scale_y * 1000.0).max(scale_x * 1000.0);
            if !font_size.is_finite() || font_size < 1.0 || font_size > 200.0 {
                continue;
            }

            let (unicode_opt, char_code, adv_units, font_name, is_italic, is_bold, is_monospace) =
                match &**pos_glyph {
                    Glyph::Outline(og) => {
                        let fd = og.font_data();
                        let (fname, ital, bold, mono) = match fd {
                            Some(meta) => {
                                let name = meta.postscript_name.unwrap_or_default();
                                let bold = meta.weight.is_some_and(|w| w >= 600)
                                    || name.to_ascii_lowercase().contains("bold")
                                    || name.contains("BX");
                                let ital = meta.is_italic
                                    || name.to_ascii_lowercase().contains("italic")
                                    || name.to_ascii_lowercase().contains("oblique")
                                    || name.contains("TI")
                                    || name.contains("MI");
                                (name, ital, bold, meta.is_monospace)
                            }
                            None => (String::new(), false, false, false),
                        };
                        (
                            og.as_unicode(),
                            og.char_code(),
                            og.advance_width().unwrap_or(500.0),
                            fname,
                            ital,
                            bold,
                            mono,
                        )
                    }
                    Glyph::Type3(t3) => (
                        t3.as_unicode(),
                        t3.char_code(),
                        t3.advance_width().unwrap_or(500.0),
                        "Type3".to_string(),
                        false,
                        false,
                        false,
                    ),
                };

            let text = match unicode_opt {
                Some(BfString::Char(ch)) => ch.to_string(),
                Some(BfString::String(s)) => s,
                None => {
                    if (0x20..=0x7E).contains(&char_code) {
                        char::from_u32(char_code).unwrap().to_string()
                    } else {
                        continue;
                    }
                }
            };

            if text.is_empty() || text.chars().all(|ch| ch.is_control()) {
                continue;
            }

            let bx = e as f32;
            let by = f as f32;
            let adv = (adv_units * scale_x).max(font_size * 0.2);

            let x0 = bx.clamp(0.0, self.page_w);
            let x1 = (bx + adv).clamp(0.0, self.page_w);
            let y0 = (by - font_size * 0.85).clamp(0.0, self.page_h);
            let y1 = (by + font_size * 0.25).clamp(0.0, self.page_h);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }

            self.glyphs.push(ExtractedGlyph {
                text,
                bbox: BBox { x0, y0, x1, y1 },
                baseline_x: bx,
                baseline_y: by,
                font_size,
                advance: adv,
                font_name,
                is_italic,
                is_bold,
                is_monospace,
            });
        }
    }
}

/// Extract all positioned glyphs from a PDF page in top-left-origin PDF point coordinates.
pub fn extract_page_glyphs(pdf: &Pdf, page_index: usize) -> Result<ExtractedPageChars> {
    let page = pdf
        .pages()
        .get(page_index)
        .ok_or_else(|| anyhow!("page index {} out of range", page_index + 1))?;

    let (width_pt, height_pt) = page.render_dimensions();
    let initial = page.initial_transform(true).to_kurbo();
    let target = Rect::new(0.0, 0.0, f64::from(width_pt), f64::from(height_pt));
    let cache = InterpreterCache::new();
    let mut ctx = Context::new(
        initial,
        target,
        &cache,
        page.xref(),
        InterpreterSettings::default(),
    );
    let mut device = TextExtractDevice::new(width_pt, height_pt);
    interpret_page(page, &mut ctx, &mut device);

    Ok(ExtractedPageChars {
        page_number: page_index + 1,
        width_pt,
        height_pt,
        glyphs: device.glyphs,
    })
}
