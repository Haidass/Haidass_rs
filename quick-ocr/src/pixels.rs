use std::{
    fs::File,
    io::{BufReader, Cursor, Read},
    path::Path,
};

use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage,
    codecs::{png::PngDecoder, webp::WebPDecoder},
    imageops,
};

const MAX_BYTES: u64 = 40 * 1024 * 1024;
const MAX_EDGE: u32 = 10_000;
const MAX_PIXELS: u64 = 20_000_000;

pub fn read_image(path: &Path) -> Result<RgbImage, &'static str> {
    let metadata = path.metadata().map_err(|_| "image_size")?;
    if !metadata.is_file() || metadata.len() > MAX_BYTES {
        return Err("image_size");
    }
    let file = File::open(path).map_err(|_| "image_size")?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "decode")?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("image_size");
    }
    let format = image::guess_format(&bytes).map_err(|_| "format")?;
    match format {
        ImageFormat::Png => {
            if PngDecoder::new(Cursor::new(&bytes))
                .and_then(|decoder| decoder.is_apng())
                .map_err(|_| "decode")?
            {
                return Err("format");
            }
        }
        ImageFormat::WebP => {
            if WebPDecoder::new(Cursor::new(&bytes))
                .map_err(|_| "decode")?
                .has_animation()
            {
                return Err("format");
            }
        }
        ImageFormat::Tiff => {
            if tiff::decoder::Decoder::new(Cursor::new(&bytes))
                .map_err(|_| "decode")?
                .more_images()
            {
                return Err("format");
            }
        }
        ImageFormat::Jpeg | ImageFormat::Bmp => {}
        _ => return Err("format"),
    }

    let mut reader = ImageReader::with_format(BufReader::new(Cursor::new(&bytes)), format);
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_PIXELS * 16);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|_| "decode")?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || w.max(h) > MAX_EDGE || u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err("image_size");
    }
    let orientation = decoder.orientation().map_err(|_| "decode")?;
    let mut decoded = DynamicImage::from_decoder(decoder).map_err(|_| "decode")?;
    decoded.apply_orientation(orientation);
    if !decoded.color().has_alpha() {
        return Ok(decoded.into_rgb8());
    }
    let rgba = decoded.into_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0.map(u16::from);
        let white = |channel| ((channel * a + 255 * (255 - a) + 127) / 255) as u8;
        Rgb([white(r), white(g), white(b)])
    }))
}

pub fn nearest_stride(size: f64) -> u32 {
    ((size.floor() / 32.0).round_ties_even() as u32 * 32).max(32)
}

pub fn prepare_detection(mut image: RgbImage) -> RgbImage {
    let (w, h) = (f64::from(image.width()), f64::from(image.height()));
    let ratio = (2000.0 / w.max(h)).min(1.0);
    if ratio < 1.0 {
        image = resize(&image, nearest_stride(w * ratio), nearest_stride(h * ratio));
    }
    let (w, h) = (f64::from(image.width()), f64::from(image.height()));
    let ratio = (30.0 / w.min(h)).min(4096.0 / w.max(h));
    if ratio > 1.0 {
        image = resize(&image, nearest_stride(w * ratio), nearest_stride(h * ratio));
    }
    let (w, h) = image.dimensions();
    if h <= 30 || w > 8 * h {
        let goal = (w / 8).max(30) * 2;
        let padding = goal.abs_diff(h) / 2;
        let mut padded = RgbImage::new(w, h + 2 * padding);
        imageops::replace(&mut padded, &image, 0, i64::from(padding));
        image = padded;
    }
    image
}

pub fn resize(image: &RgbImage, w: u32, h: u32) -> RgbImage {
    if image.dimensions() == (w, h) {
        return image.clone();
    }
    let (sx, sy) = (
        image.width() as f32 / w as f32,
        image.height() as f32 / h as f32,
    );
    RgbImage::from_fn(w, h, |x, y| {
        bilinear(
            image,
            (x as f32 + 0.5) * sx - 0.5,
            (y as f32 + 0.5) * sy - 0.5,
        )
    })
}

fn bilinear(image: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let x = x.clamp(0.0, (image.width() - 1) as f32);
    let y = y.clamp(0.0, (image.height() - 1) as f32);
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = (
        (x0 + 1).min(image.width() - 1),
        (y0 + 1).min(image.height() - 1),
    );
    let (rx, ry) = (x - x0 as f32, y - y0 as f32);
    let weights = [
        (1.0 - rx) * (1.0 - ry),
        rx * (1.0 - ry),
        (1.0 - rx) * ry,
        rx * ry,
    ];
    let corners = [
        image.get_pixel(x0, y0),
        image.get_pixel(x1, y0),
        image.get_pixel(x0, y1),
        image.get_pixel(x1, y1),
    ];
    Rgb(std::array::from_fn(|c| {
        (f32::from(corners[0][c]) * weights[0]
            + f32::from(corners[1][c]) * weights[1]
            + f32::from(corners[2][c]) * weights[2]
            + f32::from(corners[3][c]) * weights[3])
            .round() as u8
    }))
}

pub fn bicubic(image: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let (left, horizontal) = cubic_coefficients(x);
    let (top, vertical) = cubic_coefficients(y);
    let mut channels = [0.0; 3];
    for (row, wy) in vertical.into_iter().enumerate() {
        let y = (top + row as i32).clamp(0, image.height() as i32 - 1) as u32;
        for (col, wx) in horizontal.into_iter().enumerate() {
            let x = (left + col as i32).clamp(0, image.width() as i32 - 1) as u32;
            for (channel, &v) in channels.iter_mut().zip(&image.get_pixel(x, y).0) {
                *channel += wx * wy * f32::from(v);
            }
        }
    }
    Rgb(channels.map(|v| v.round().clamp(0.0, 255.0) as u8))
}

fn cubic_coefficients(position: f32) -> (i32, [f32; 4]) {
    // OpenCV's cubic warp uses a 32-entry fraction table and cubic parameter A = -0.75.
    let position = (position * 32.0).round_ties_even() / 32.0;
    let base = position.floor() as i32 - 1;
    let coeffs = std::array::from_fn(|i| {
        let x = (position - (base + i as i32) as f32).abs();
        if x <= 1.0 {
            ((1.25 * x - 2.25) * x) * x + 1.0
        } else {
            ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0
        }
    });
    (base, coeffs)
}

pub fn write_bgr_tensor(image: &RgbImage, width: usize, output: &mut [f32]) {
    let plane = width * image.height() as usize;
    for (x, y, rgb) in image.enumerate_pixels() {
        let offset = y as usize * width + x as usize;
        for c in 0..3 {
            output[c * plane + offset] = (f32::from(rgb[2 - c]) / 255.0 - 0.5) * 2.0;
        }
    }
}
