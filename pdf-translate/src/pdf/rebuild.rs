//! Layout-preserving PDF rebuilder (`-mono.pdf` and `-dual.pdf`) using pure-Rust `lopdf`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

use crate::pdf::font::{EmbeddedSubsetFont, LoadedFont, fit_wrapped_text};
use crate::pdf::formula::restore_placeholders;
use crate::pdf::paragraph::{ParagraphBlock, TextAlign};

const FONT_RESOURCE_NAME: &[u8] = b"FHD0";

#[derive(Debug, Clone)]
pub struct RebuildOptions {
    /// Erase original text lines with white rectangles before typesetting translations.
    pub mask_original: bool,
    /// Optional mono output path (translated pages only).
    pub output_mono: Option<std::path::PathBuf>,
    /// Optional dual output path (interleaved original + translated pages).
    pub output_dual: Option<std::path::PathBuf>,
}

/// Apply translated text blocks onto the original PDF while preserving original layout,
/// figures, tables, vector graphics, and isolated/inline formulas.
pub fn rebuild_pdf(
    input_pdf: &Path,
    blocks: &[ParagraphBlock],
    translations: &HashMap<String, String>,
    font: &LoadedFont,
    options: &RebuildOptions,
) -> Result<()> {
    ensure!(
        options.output_mono.is_some() || options.output_dual.is_some(),
        "at least one of --output-mono or --output-dual must be specified"
    );

    // Pair each block with its restored translated text (replacing `{vN}` placeholders).
    let mut by_page: BTreeMap<usize, Vec<(&ParagraphBlock, String)>> = BTreeMap::new();
    let mut used_chars: BTreeSet<char> = BTreeSet::new();
    used_chars.insert(' ');

    for block in blocks {
        let Some(raw_trans) = translations.get(&block.id) else {
            continue;
        };
        let restored = restore_placeholders(raw_trans, &block.formulas);
        if restored.trim().is_empty() {
            continue;
        }
        for ch in restored.chars() {
            if !ch.is_control() {
                used_chars.insert(ch);
            }
        }
        by_page.entry(block.page).or_default().push((block, restored));
    }

    let used_vec: Vec<char> = used_chars.into_iter().collect();

    if let Some(mono_path) = &options.output_mono {
        let mut doc = Document::load(input_pdf)
            .with_context(|| format!("cannot open PDF {} with lopdf", input_pdf.display()))?;
        let embedded = EmbeddedSubsetFont::embed_into(&mut doc, font, &used_vec)?;
        apply_overlays(&mut doc, &by_page, font, &embedded, options.mask_original, false)?;
        if let Some(parent) = mono_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        doc.save(mono_path)
            .with_context(|| format!("cannot write mono PDF {}", mono_path.display()))?;
    }

    if let Some(dual_path) = &options.output_dual {
        let mut doc = Document::load(input_pdf)
            .with_context(|| format!("cannot open PDF {} with lopdf", input_pdf.display()))?;
        let embedded = EmbeddedSubsetFont::embed_into(&mut doc, font, &used_vec)?;
        apply_overlays(&mut doc, &by_page, font, &embedded, options.mask_original, true)?;
        if let Some(parent) = dual_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        doc.save(dual_path)
            .with_context(|| format!("cannot write dual PDF {}", dual_path.display()))?;
    }

    Ok(())
}

fn apply_overlays(
    doc: &mut Document,
    by_page: &BTreeMap<usize, Vec<(&ParagraphBlock, String)>>,
    font: &LoadedFont,
    embedded: &EmbeddedSubsetFont,
    mask_original: bool,
    interleave_original: bool,
) -> Result<()> {
    let pages = doc.get_pages(); // BTreeMap<u32, ObjectId>, 1-based page numbers
    let mut final_kids: Vec<ObjectId> = Vec::with_capacity(pages.len() * if interleave_original { 2 } else { 1 });

    // Shared `q\n` prefix stream so original page state never leaks into our overlay.
    let prefix_q_id = doc.add_object(Stream::new(Dictionary::new(), b"q\n".to_vec()));

    for (&page_num_u32, &page_id) in &pages {
        let page_num = page_num_u32 as usize;

        if interleave_original {
            // Clone original page dictionary before mutating it so original page stays verbatim.
            let orig_dict = doc
                .get_dictionary(page_id)
                .with_context(|| format!("missing page dictionary for page {page_num}"))?
                .clone();
            let orig_clone_id = doc.add_object(Object::Dictionary(orig_dict));
            final_kids.push(orig_clone_id);
        }

        if let Some(page_blocks) = by_page.get(&page_num) {
            let page_box = resolve_page_box(doc, page_id)?;
            ensure_page_font_resource(doc, page_id, embedded.font_obj_id)?;

            let overlay_bytes =
                build_overlay_stream(page_box, page_blocks, font, embedded, mask_original);
            let compressed = zlib_compress(&overlay_bytes)?;
            let mut ov_dict = Dictionary::new();
            ov_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
            let overlay_id = doc.add_object(Stream::new(ov_dict, compressed));

            wrap_page_contents(doc, page_id, prefix_q_id, overlay_id)?;
        }

        final_kids.push(page_id);
    }

    if interleave_original {
        rebuild_pages_tree(doc, &final_kids)?;
    }

    Ok(())
}

fn rebuild_pages_tree(doc: &mut Document, ordered_pages: &[ObjectId]) -> Result<()> {
    let catalog_id = doc
        .trailer
        .get(b"Root")
        .ok()
        .and_then(|o| o.as_reference().ok())
        .ok_or_else(|| anyhow!("PDF trailer missing /Root catalog"))?;
    let pages_root_id = doc
        .get_dictionary(catalog_id)?
        .get(b"Pages")?
        .as_reference()?;

    for &pid in ordered_pages {
        if let Ok(dict) = doc.get_dictionary_mut(pid) {
            dict.set("Parent", Object::Reference(pages_root_id));
        }
    }

    let kids_arr: Vec<Object> = ordered_pages.iter().map(|&id| Object::Reference(id)).collect();
    let root_pages = doc.get_dictionary_mut(pages_root_id)?;
    root_pages.set("Kids", Object::Array(kids_arr));
    root_pages.set("Count", Object::Integer(ordered_pages.len() as i64));
    Ok(())
}

/// Resolve effective `[x0, y0, x1, y1]` (CropBox if present, else MediaBox), walking parent `/Pages` if inherited.
fn resolve_page_box(doc: &Document, page_id: ObjectId) -> Result<[f32; 4]> {
    let mut cur = Some(page_id);
    while let Some(id) = cur {
        let dict = doc.get_dictionary(id)?;
        for key in [b"CropBox".as_slice(), b"MediaBox".as_slice()] {
            if let Ok(obj) = dict.get(key) {
                let resolved = match obj {
                    Object::Reference(r) => doc.get_object(*r)?,
                    other => other,
                };
                if let Ok(arr) = resolved.as_array()
                    && arr.len() == 4
                {
                    let vals: Vec<f32> = arr.iter().map(obj_as_f32).collect::<Result<_>>()?;
                    return Ok([vals[0], vals[1], vals[2], vals[3]]);
                }
            }
        }
        cur = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
    }
    Ok([0.0, 0.0, 595.0, 842.0])
}

fn obj_as_f32(obj: &Object) -> Result<f32> {
    match obj {
        Object::Real(v) => Ok(*v as f32),
        Object::Integer(v) => Ok(*v as f32),
        other => bail!("expected PDF number in page box, got {other:?}"),
    }
}

/// Attach `/FHD0 -> font_obj_id` into `page_id`'s `/Resources /Font` dictionary without mutating shared parents.
fn ensure_page_font_resource(
    doc: &mut Document,
    page_id: ObjectId,
    font_obj_id: ObjectId,
) -> Result<()> {
    // Walk up to find existing Resources (page-level or inherited from parent).
    let existing_res = find_inherited_resources(doc, page_id)?;
    let mut res_dict = existing_res.unwrap_or_default();

    let mut font_dict = match res_dict.get(b"Font") {
        Ok(Object::Dictionary(d)) => d.clone(),
        Ok(Object::Reference(r)) => doc.get_dictionary(*r)?.clone(),
        _ => Dictionary::new(),
    };
    font_dict.set(FONT_RESOURCE_NAME, Object::Reference(font_obj_id));
    let new_font_dict_id = doc.add_object(Object::Dictionary(font_dict));
    res_dict.set("Font", Object::Reference(new_font_dict_id));

    let page_dict = doc.get_dictionary_mut(page_id)?;
    page_dict.set("Resources", Object::Dictionary(res_dict));
    Ok(())
}

fn find_inherited_resources(doc: &Document, page_id: ObjectId) -> Result<Option<Dictionary>> {
    let mut cur = Some(page_id);
    while let Some(id) = cur {
        let dict = doc.get_dictionary(id)?;
        if let Ok(obj) = dict.get(b"Resources") {
            let resolved = match obj {
                Object::Reference(r) => doc.get_dictionary(*r)?.clone(),
                Object::Dictionary(d) => d.clone(),
                _ => Dictionary::new(),
            };
            return Ok(Some(resolved));
        }
        cur = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
    }
    Ok(None)
}

fn wrap_page_contents(
    doc: &mut Document,
    page_id: ObjectId,
    prefix_q_id: ObjectId,
    overlay_id: ObjectId,
) -> Result<()> {
    let existing = doc
        .get_dictionary(page_id)?
        .get(b"Contents")
        .ok()
        .cloned();

    let mut refs: Vec<Object> = vec![Object::Reference(prefix_q_id)];
    match existing {
        Some(Object::Reference(r)) => match doc.get_object(r) {
            Ok(Object::Array(arr)) => refs.extend(arr.clone()),
            _ => refs.push(Object::Reference(r)),
        },
        Some(Object::Array(arr)) => refs.extend(arr),
        _ => {}
    }
    refs.push(Object::Reference(overlay_id));

    let page_dict = doc.get_dictionary_mut(page_id)?;
    page_dict.set("Contents", Object::Array(refs));
    Ok(())
}

fn build_overlay_stream(
    page_box: [f32; 4],
    blocks: &[(&ParagraphBlock, String)],
    font: &LoadedFont,
    embedded: &EmbeddedSubsetFont,
    mask_original: bool,
) -> Vec<u8> {
    let [mb_x0, _mb_y0, _mb_x1, mb_y1] = page_box;
    let mut s = String::with_capacity(4096);

    // Pop the graphics state pushed by `prefix_q_id`, then open a fresh state.
    s.push_str("Q\nq\n");

    // 1. Paint white masks over tight original text line boxes so vector art, tables, and formulas stay intact.
    if mask_original {
        s.push_str("1 1 1 rg\n");
        for (block, _) in blocks {
            for rect in &block.erase_rects {
                let x = mb_x0 + rect.x0;
                let y = mb_y1 - rect.y1;
                let w = rect.width();
                let h = rect.height();
                if w > 0.1 && h > 0.1 {
                    s.push_str(&format!("{x:.2} {y:.2} {w:.2} {h:.2} re f\n"));
                }
            }
        }
    }

    // 2. Render translated paragraphs with auto-fit wrapping and exact CID hex encoding.
    s.push_str("0 0 0 rg\n");
    for (block, translated) in blocks {
        let box_w = block.bbox.width().max(block.font_size * 3.0);
        let box_h = block.bbox.height().max(block.font_size * 1.2);
        let (size, line_h, lines) = fit_wrapped_text(
            font,
            translated,
            block.font_size,
            block.line_height,
            box_w,
            box_h,
        );

        let asc_ratio = (f32::from(font.ascender) / f32::from(font.units_per_em)).clamp(0.7, 0.95);
        let first_baseline_top = block.bbox.y0 + size * asc_ratio;

        // Subtle synthetic bold for headings via thin stroke + fill (`2 Tr`).
        if block.is_bold {
            let stroke_w = (size * 0.025).clamp(0.15, 0.6);
            s.push_str(&format!("0 0 0 RG {stroke_w:.3} w\n"));
        }

        for (line_idx, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let line_w = font.text_width_pt(line, size);
            let x_top = match block.align {
                TextAlign::Center => block.bbox.x0 + ((box_w - line_w) * 0.5).max(0.0),
                TextAlign::Left | TextAlign::Justify => block.bbox.x0,
            };
            let pdf_x = mb_x0 + x_top;
            let pdf_y = mb_y1 - (first_baseline_top + line_idx as f32 * line_h);

            let cid_bytes = embedded.encode_cid_bytes(line);
            let hex = bytes_to_upper_hex(&cid_bytes);

            s.push_str("BT\n");
            if block.is_bold {
                s.push_str("2 Tr\n");
            } else {
                s.push_str("0 Tr\n");
            }
            s.push_str(&format!("/FHD0 {size:.2} Tf\n"));
            s.push_str(&format!("1 0 0 1 {pdf_x:.2} {pdf_y:.2} Tm\n"));
            s.push_str(&format!("<{hex}> Tj\n"));
            s.push_str("ET\n");
        }
    }

    s.push_str("Q\n");
    s.into_bytes()
}

fn bytes_to_upper_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn zlib_compress(data: &[u8]) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data)?;
    Ok(enc.finish()?)
}
