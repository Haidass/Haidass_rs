//! Pure-Rust PDF page rasterization using `hayro`.

use anyhow::{Result, anyhow};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings, render};
use hayro_interpret::InterpreterSettings;
use hayro_syntax::Pdf;
use image::RgbImage;

#[derive(Debug, Clone)]
pub struct RenderedPage {
    /// 1-based page number.
    pub page_number: usize,
    /// Page width in PDF points (1/72 inch).
    pub width_pt: f32,
    /// Page height in PDF points (1/72 inch).
    pub height_pt: f32,
    /// Scale factor from PDF points to rendered pixels (`px = pt * scale`).
    pub scale: f32,
    /// Rendered opaque RGB image (white background).
    pub image: RgbImage,
}

/// Render a single `hayro` page into an RGB image whose longest edge targets `target_long_edge` px.
pub fn render_page_rgb(
    pdf: &Pdf,
    page_index: usize,
    target_long_edge: u32,
) -> Result<RenderedPage> {
    let page = pdf
        .pages()
        .get(page_index)
        .ok_or_else(|| anyhow!("page index {} out of range", page_index + 1))?;

    let (width_pt, height_pt) = page.render_dimensions();
    let max_dim = width_pt.max(height_pt).max(1.0);
    let scale = (target_long_edge as f32 / max_dim).clamp(0.5, 4.0);

    let cache = RenderCache::new();
    let interpreter_settings = InterpreterSettings::default();
    let render_settings = RenderSettings::default();
    let pixmap_settings = PixmapSettings {
        x_scale: scale,
        y_scale: scale,
        bg_color: WHITE,
    };

    let pixmap = render(
        page,
        &cache,
        &interpreter_settings,
        &render_settings,
        &pixmap_settings,
    );

    let w = u32::from(pixmap.width());
    let h = u32::from(pixmap.height());
    let rgba = pixmap.data_as_u8_slice();
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }

    let image = RgbImage::from_raw(w, h, rgb)
        .ok_or_else(|| anyhow!("failed to construct RGB image {w}x{h}"))?;

    Ok(RenderedPage {
        page_number: page_index + 1,
        width_pt,
        height_pt,
        scale,
        image,
    })
}
