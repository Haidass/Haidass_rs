use image::{GrayImage, Luma, RgbImage, imageops};
use imageproc::{
    contours::find_contours, geometric_transformations::Projection, geometry::convex_hull,
    point::Point as PixelPoint,
};

use crate::pixels::bicubic;

type Point = (f32, f32);
type Quad = [Point; 4];

pub fn boxes(scores: &[f32], w: u32, h: u32, original: (u32, u32)) -> Vec<Quad> {
    let active = |x: u32, y: u32| scores[(y * w + x) as usize] > 0.3;
    // OpenCV's default anchor for a 2 × 2 dilation is the lower right pixel.
    let mask = GrayImage::from_fn(w, h, |x, y| {
        let left = x.saturating_sub(1);
        let up = y.saturating_sub(1);
        Luma([u8::from(
            active(x, y) || active(x, up) || active(left, y) || active(left, up),
        )])
    });
    let mut regions = Vec::new();
    for contour in find_contours::<i32>(&mask).into_iter().rev().take(1000) {
        let Some(rect) = minimum_rectangle(contour.points) else {
            continue;
        };
        let width = distance(rect[0], rect[1]);
        let height = distance(rect[0], rect[3]);
        if width.min(height) < 3.0 || box_score(scores, w, h, rect) < 0.5 {
            continue;
        }
        let margin = width * height * 1.6 / (2.0 * (width + height));
        if width.min(height) + 2.0 * margin < 5.0 {
            continue;
        }
        let u = (
            (rect[1].0 - rect[0].0) / width,
            (rect[1].1 - rect[0].1) / width,
        );
        let v = (
            (rect[3].0 - rect[0].0) / height,
            (rect[3].1 - rect[0].1) / height,
        );
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        regions.push(std::array::from_fn(|i| {
            let (x, y) = rect[i];
            let (a, b) = corners[i];
            // The reference DB offset uses integer coordinates in the detection map.
            let x = (x + margin * (a * u.0 + b * v.0)).round() * original.0 as f32 / w as f32;
            let y = (y + margin * (a * u.1 + b * v.1)).round() * original.1 as f32 / h as f32;
            (
                x.round_ties_even().clamp(0.0, (original.0 - 1) as f32),
                y.round_ties_even().clamp(0.0, (original.1 - 1) as f32),
            )
        }));
    }
    regions.sort_by(|a, b| a[0].1.total_cmp(&b[0].1));
    let mut start = 0;
    for index in 1..=regions.len() {
        if index == regions.len() || regions[index][0].1 - regions[index - 1][0].1 >= 10.0 {
            regions[start..index].sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
            start = index;
        }
    }
    regions
}

fn minimum_rectangle(contour: Vec<PixelPoint<i32>>) -> Option<Quad> {
    if contour.len() < 3 {
        return None;
    }
    let hull = convex_hull(contour);
    if hull.len() < 3 {
        return None;
    }
    let mut best_area = f64::INFINITY;
    let mut rect = [(0.0, 0.0); 4];
    for (a, b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
        let (dx, dy) = (f64::from(b.x - a.x), f64::from(b.y - a.y));
        let length = dx.hypot(dy);
        if length == 0.0 {
            continue;
        }
        let (ux, uy) = (dx / length, dy / length);
        let mut bounds = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for p in &hull {
            let (x, y) = (f64::from(p.x), f64::from(p.y));
            let (u, v) = (x * ux + y * uy, -x * uy + y * ux);
            bounds = [
                bounds[0].min(u),
                bounds[1].max(u),
                bounds[2].min(v),
                bounds[3].max(v),
            ];
        }
        let [left, right, top, bottom] = bounds;
        let area = (right - left) * (bottom - top);
        if area < best_area {
            best_area = area;
            rect = [(left, top), (right, top), (right, bottom), (left, bottom)]
                .map(|(u, v)| ((u * ux - v * uy) as f32, (u * uy + v * ux) as f32));
        }
    }
    rect.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let [a, b, c, d] = rect;
    let (tl, bl) = if a.1 < b.1 { (a, b) } else { (b, a) };
    let (tr, br) = if c.1 < d.1 { (c, d) } else { (d, c) };
    Some([tl, tr, br, bl])
}

fn box_score(scores: &[f32], w: u32, h: u32, corners: Quad) -> f32 {
    let corners = corners.map(|(x, y)| (x.floor(), y.floor()));
    let xmin = corners.iter().map(|p| p.0 as i32).min().unwrap().max(0);
    let xmax = corners
        .iter()
        .map(|p| p.0 as i32)
        .max()
        .unwrap()
        .min(w as i32 - 1);
    let ymin = corners.iter().map(|p| p.1 as i32).min().unwrap().max(0);
    let ymax = corners
        .iter()
        .map(|p| p.1 as i32)
        .max()
        .unwrap()
        .min(h as i32 - 1);
    let edges = std::array::from_fn::<_, 4, _>(|i| (corners[i], corners[(i + 1) % 4]));
    let mut sum = 0.0;
    let mut count = 0;
    for y in ymin..=ymax {
        for x in xmin..=xmax {
            if edges
                .iter()
                .all(|&(a, b)| (b.0 - a.0) * (y as f32 - a.1) >= (b.1 - a.1) * (x as f32 - a.0))
            {
                sum += scores[y as usize * w as usize + x as usize];
                count += 1;
            }
        }
    }
    sum / count.max(1) as f32
}

fn distance(a: Point, b: Point) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn dimensions(corners: Quad) -> (f32, f32) {
    let width = distance(corners[0], corners[1]).max(distance(corners[3], corners[2]));
    let height = distance(corners[0], corners[3]).max(distance(corners[1], corners[2]));
    (width.floor(), height.floor())
}

pub fn aspect_ratio(corners: Quad) -> f32 {
    let (w, h) = dimensions(corners);
    if h >= 1.5 * w {
        h / w.max(1.0)
    } else {
        w / h.max(1.0)
    }
}

pub fn crop(image: &RgbImage, corners: Quad) -> Option<RgbImage> {
    let (width, height) = dimensions(corners);
    if width < 1.0 || height < 1.0 {
        return None;
    }
    let (w, h) = (width, height);
    let projection =
        Projection::from_control_points([(0., 0.), (w, 0.), (w, h), (0., h)], corners)?;
    let crop = RgbImage::from_fn(w as u32, h as u32, |x, y| {
        let (x, y) = projection * (x as f32, y as f32);
        bicubic(image, x, y)
    });
    if height >= 1.5 * width {
        return Some(imageops::rotate270(&crop));
    }
    Some(crop)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_text_boxes_in_reading_order() {
        let (w, h) = (64, 64);
        let mut scores = vec![0.0; (w * h) as usize];
        for (left, top) in [(33, 9), (8, 11), (12, 38)] {
            for y in top..top + 7 {
                for x in left..left + 15 {
                    scores[(y * w + x) as usize] = 0.9;
                }
            }
        }
        let result = boxes(&scores, w, h, (w, h));
        assert_eq!(result.len(), 3);
        assert!(result[0][0].0 < result[1][0].0);
        assert!(result[0][0].1 > result[1][0].1);
        assert!(result[1][0].1 < result[2][0].1);
    }
}
