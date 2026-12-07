use std::collections::HashMap;
use std::sync::Arc;

use haidass_pdf_translate::layout::{BBox, LayoutBox, LayoutClass};
use haidass_pdf_translate::onnx::tensor::{Tensor, binary_f32, broadcast_shape};
use haidass_pdf_translate::pdf::extract::ExtractedGlyph;
use haidass_pdf_translate::pdf::font::{FontChain, LoadedFont, safe_ascii_fallback};
use haidass_pdf_translate::pdf::paragraph::{ParagraphBlock, TextAlign, build_page_paragraphs};
use haidass_pdf_translate::pdf::raster::render_page_rgb;
use haidass_pdf_translate::pdf::rebuild::{RebuildOptions, rebuild_pdf};
use haidass_pdf_translate::pdf::{parse_page_selection, parse_translations_json};
use hayro_syntax::Pdf;
use lopdf::{Dictionary, Document, Object, Stream};

#[test]
fn tensor_broadcasting_matches_numpy() {
    let shape = broadcast_shape(&[1, 3, 1, 4], &[2, 1, 5, 4]).unwrap();
    assert_eq!(shape, vec![2, 3, 5, 4]);

    let a = Tensor::from_f32(vec![1, 3], vec![1.0, 2.0, 3.0]).unwrap();
    let b = Tensor::from_f32(vec![2, 1], vec![10.0, 20.0]).unwrap();
    let c = binary_f32(&a, &b, |x, y| x + y).unwrap();
    assert_eq!(c.shape, vec![2, 3]);
    assert_eq!(c.as_f32().unwrap(), &[11.0, 12.0, 13.0, 21.0, 22.0, 23.0]);
}

#[test]
fn parses_page_selections() {
    assert_eq!(parse_page_selection(None, 3).unwrap(), vec![0, 1, 2]);
    assert_eq!(parse_page_selection(Some("1,3-5"), 6).unwrap(), vec![0, 2, 3, 4]);
    assert!(parse_page_selection(Some("0"), 5).is_err());
    assert!(parse_page_selection(Some("4-2"), 5).is_err());
    assert!(parse_page_selection(Some("7"), 5).is_err());
}

#[test]
fn parses_all_translation_json_shapes() {
    let flat = parse_translations_json(r#"{"p1-b0": "标题", "p1-b1": "正文"}"#).unwrap();
    assert_eq!(flat.get("p1-b0").map(String::as_str), Some("标题"));

    let wrapped =
        parse_translations_json(r#"{"translations": {"p1-b0": "标题2"}}"#).unwrap();
    assert_eq!(wrapped.get("p1-b0").map(String::as_str), Some("标题2"));

    let arr = parse_translations_json(
        r#"[{"id":"p1-b0","translated_text":"标题3"},{"id":"p1-b1","text":"正文3"}]"#,
    )
    .unwrap();
    assert_eq!(arr.get("p1-b0").map(String::as_str), Some("标题3"));
    assert_eq!(arr.get("p1-b1").map(String::as_str), Some("正文3"));
}

#[test]
fn xy_cut_orders_two_column_academic_layout() {
    let mk_box = |class: LayoutClass, x0, y0, x1, y1| LayoutBox {
        class_id: class as usize,
        class,
        label: class.name().to_string(),
        score: 0.95,
        bbox: BBox { x0, y0, x1, y1 },
    };
    let mk_glyph = |text: &str, x0, y0, sz| ExtractedGlyph {
        text: text.to_string(),
        bbox: BBox {
            x0,
            y0,
            x1: x0 + sz * 0.6 * text.len() as f32,
            y1: y0 + sz,
        },
        baseline_x: x0,
        baseline_y: y0 + sz * 0.8,
        font_size: sz,
        advance: sz * 0.6 * text.len() as f32,
        font_name: "Times-Roman".to_string(),
        is_italic: false,
        is_bold: false,
        is_monospace: false,
    };

    // Full-width centered title on top, then left column (2 blocks) and right column (1 block),
    // plus an isolated formula that must NOT be extracted.
    let layout_boxes = vec![
        mk_box(LayoutClass::PlainText, 320.0, 150.0, 560.0, 220.0), // Right col
        mk_box(LayoutClass::Title, 150.0, 50.0, 450.0, 90.0),       // Centered title
        mk_box(LayoutClass::PlainText, 50.0, 260.0, 280.0, 320.0),  // Left col bottom
        mk_box(LayoutClass::PlainText, 50.0, 150.0, 280.0, 220.0),  // Left col top
        mk_box(LayoutClass::IsolateFormula, 320.0, 250.0, 520.0, 290.0),
    ];

    let glyphs = vec![
        mk_glyph("PaperTitle", 200.0, 60.0, 16.0),
        mk_glyph("LeftTop", 60.0, 165.0, 10.0),
        mk_glyph("LeftBottom", 60.0, 275.0, 10.0),
        mk_glyph("RightCol", 330.0, 165.0, 10.0),
        mk_glyph("E=mc2", 340.0, 260.0, 10.0),
    ];

    let blocks = build_page_paragraphs(1, 600.0, 800.0, &layout_boxes, &glyphs);
    assert_eq!(blocks.len(), 4);
    assert_eq!(blocks[0].source_text, "PaperTitle");
    assert_eq!(blocks[0].align, TextAlign::Center);
    assert_eq!(blocks[1].source_text, "LeftTop");
    assert_eq!(blocks[2].source_text, "LeftBottom");
    assert_eq!(blocks[3].source_text, "RightCol");
}

fn create_minimal_pdf_with_links(path: &std::path::Path) {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let content_id = doc.add_object(Stream::new(Dictionary::new(), b"q Q\n".to_vec()));

    // Link 1: overlaps translated block (top-left y=[100..160] -> PDF y=[682..742], x=[50..450]).
    let mut overlap_link = Dictionary::new();
    overlap_link.set("Type", Object::Name(b"Annot".to_vec()));
    overlap_link.set("Subtype", Object::Name(b"Link".to_vec()));
    overlap_link.set(
        "Rect",
        Object::Array(vec![
            Object::Real(80.0),
            Object::Real(700.0),
            Object::Real(160.0),
            Object::Real(720.0),
        ]),
    );
    let overlap_link_id = doc.add_object(overlap_link);

    // Link 2: far below the translated block (PDF y=[50..70]), must be preserved.
    let mut keep_link = Dictionary::new();
    keep_link.set("Type", Object::Name(b"Annot".to_vec()));
    keep_link.set("Subtype", Object::Name(b"Link".to_vec()));
    keep_link.set(
        "Rect",
        Object::Array(vec![
            Object::Real(80.0),
            Object::Real(50.0),
            Object::Real(160.0),
            Object::Real(70.0),
        ]),
    );
    let keep_link_id = doc.add_object(keep_link);

    let mut page = Dictionary::new();
    page.set("Type", Object::Name(b"Page".to_vec()));
    page.set("Parent", Object::Reference(pages_id));
    page.set(
        "MediaBox",
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(595),
            Object::Integer(842),
        ]),
    );
    page.set("Resources", Object::Dictionary(Dictionary::new()));
    page.set("Contents", Object::Reference(content_id));
    page.set(
        "Annots",
        Object::Array(vec![
            Object::Reference(overlap_link_id),
            Object::Reference(keep_link_id),
        ]),
    );
    let page_id = doc.add_object(page);

    let mut pages = Dictionary::new();
    pages.set("Type", Object::Name(b"Pages".to_vec()));
    pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
    pages.set("Count", Object::Integer(1));
    doc.objects.insert(pages_id, Object::Dictionary(pages));

    let mut catalog = Dictionary::new();
    catalog.set("Type", Object::Name(b"Catalog".to_vec()));
    catalog.set("Pages", Object::Reference(pages_id));
    let catalog_id = doc.add_object(catalog);
    doc.trailer.set("Root", Object::Reference(catalog_id));
    doc.save(path).unwrap();
}

#[test]
fn safe_ascii_fallback_maps_common_math_symbols() {
    assert_eq!(safe_ascii_fallback('\u{2217}'), Some("*"));
    assert_eq!(safe_ascii_fallback('\u{2212}'), Some("-"));
    assert_eq!(safe_ascii_fallback('\u{22BA}'), Some("T"));
    assert_eq!(safe_ascii_fallback('\u{22A4}'), Some("T"));
    assert_eq!(safe_ascii_fallback('\u{211D}'), Some("R"));
    assert_eq!(safe_ascii_fallback('\u{2115}'), Some("N"));
    assert_eq!(safe_ascii_fallback('\u{2124}'), Some("Z"));
    assert_eq!(safe_ascii_fallback('\u{27E8}'), Some("<"));
    assert_eq!(safe_ascii_fallback('\u{27E9}'), Some(">"));
    assert_eq!(safe_ascii_fallback('\u{00B7}'), Some("."));
}

#[test]
fn font_chain_routes_missing_math_glyphs_and_degrades_without_fallbacks() {
    let Ok((cjk_path, cjk_idx)) = LoadedFont::discover_system_cjk() else {
        return;
    };
    let primary = LoadedFont::from_file(&cjk_path, cjk_idx).unwrap();
    let sample = "我们考虑 q\u{22BA} k 与 (W x)\u{2217}，其中 x \u{2208} \u{211D}";

    // 1. With no fallback fonts: any char missing from primary degrades via safe_ascii_fallback
    //    so every resulting character maps to a real glyph (gid != 0, no .notdef).
    let no_fb = FontChain::from_primary(primary.clone());
    let degraded_runs = no_fb.shape_runs(sample);
    assert_eq!(degraded_runs.len(), 1);
    assert_eq!(degraded_runs[0].font_id, 0);
    for ch in degraded_runs[0].text.chars() {
        assert!(
            primary.has_glyph(ch),
            "degraded char U+{:04X} ({ch}) must not be .notdef in primary font",
            ch as u32
        );
    }
    if !primary.has_glyph('\u{22BA}') {
        assert!(degraded_runs[0].text.contains("qT k"));
    }
    if !primary.has_glyph('\u{2217}') {
        assert!(degraded_runs[0].text.contains("(W x)*"));
    }

    // 2. With auto-discovered system fallback fonts: characters missing from primary
    //    split into multi-font runs targeting a fallback font (font_id >= 1).
    let chain = FontChain::load(Some(&cjk_path), cjk_idx, &[]).unwrap();
    if !chain.fallbacks().is_empty() {
        let runs = chain.shape_runs(sample);
        let missing_in_primary = ['\u{22BA}', '\u{2217}', '\u{211D}', '\u{2208}']
            .into_iter()
            .filter(|&c| !primary.has_glyph(c))
            .collect::<Vec<_>>();
        if !missing_in_primary.is_empty() {
            assert!(
                runs.iter().any(|r| r.font_id >= 1),
                "expected at least one fallback StyledRun, got {runs:?}"
            );
            for run in &runs {
                let font = chain.font(run.font_id);
                for ch in run.text.chars() {
                    assert!(
                        font.has_glyph(ch),
                        "run font {} missing glyph for U+{:04X} ({ch})",
                        run.font_id,
                        ch as u32
                    );
                }
            }
        }
    }
}

#[test]
fn rebuild_pdf_embeds_only_used_fallbacks_produces_valid_pdf_and_prunes_overlap_links() {
    let Ok(chain) = FontChain::load(None, 0, &[]) else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!(
        "haidass_pdf_translate_fb_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let src_pdf = tmp.join("input.pdf");
    create_minimal_pdf_with_links(&src_pdf);

    let block = ParagraphBlock {
        id: "p1-b0".to_string(),
        page: 1,
        class: LayoutClass::PlainText,
        bbox: BBox {
            x0: 50.0,
            y0: 100.0,
            x1: 450.0,
            y1: 160.0,
        },
        erase_rects: vec![BBox {
            x0: 50.0,
            y0: 100.0,
            x1: 450.0,
            y1: 160.0,
        }],
        font_size: 11.0,
        line_height: 15.0,
        align: TextAlign::Left,
        is_bold: false,
        source_text: "Original text".to_string(),
        formulas: vec![],
    };

    // Case A: Mixed CJK + math symbols requiring fallback.
    let math_pdf = tmp.join("out_math.pdf");
    let mut trans_math = HashMap::new();
    trans_math.insert(
        "p1-b0".to_string(),
        "内积 q\u{22BA} k 与共轭 (W x)\u{2217} 满足 x \u{2208} \u{211D} 且 \u{2211}\u{2202}\u{2207}\u{27E8}u,v\u{27E9} \u{2212} \u{221A}d \u{221E}".to_string(),
    );
    rebuild_pdf(
        &src_pdf,
        std::slice::from_ref(&block),
        &trans_math,
        &chain,
        &RebuildOptions {
            mask_original: true,
            output_mono: Some(math_pdf.clone()),
            output_dual: None,
        },
    )
    .unwrap();

    // Verify valid PDF with both lopdf and hayro + rasterization.
    let doc = Document::load(&math_pdf).unwrap();
    let page_id = *doc.get_pages().get(&1).unwrap();
    let page_dict = doc.get_dictionary(page_id).unwrap();
    let res = page_dict.get(b"Resources").unwrap().as_dict().unwrap();
    let font_ref = res.get(b"Font").unwrap().as_reference().unwrap();
    let font_dict = doc.get_dictionary(font_ref).unwrap();
    assert!(font_dict.has(b"F_CJK"), "primary /F_CJK must be registered");
    let needs_fb = trans_math["p1-b0"]
        .chars()
        .any(|c| !chain.primary().has_glyph(c))
        && !chain.fallbacks().is_empty();
    if needs_fb {
        assert!(
            font_dict.has(b"F_FB0"),
            "fallback /F_FB0 must be registered when math fallback is used"
        );
    }

    // Verify overlapping /Link annotation was removed while non-overlapping /Link stayed.
    let annots = page_dict.get(b"Annots").unwrap().as_array().unwrap();
    assert_eq!(annots.len(), 1, "expected only the non-overlapping link to remain");

    // Verify hayro parses and rasterizes the rebuilt PDF without errors.
    let raw_bytes = std::fs::read(&math_pdf).unwrap();
    let parsed = Pdf::new(Arc::new(raw_bytes)).expect("hayro must parse rebuilt PDF");
    let rendered = render_page_rgb(&parsed, 0, 512).expect("hayro must rasterize rebuilt PDF");
    assert!(rendered.image.width() > 0 && rendered.image.height() > 0);

    // Case B: Plain CJK-only PDF must NOT embed unused fallback fonts.
    let plain_pdf = tmp.join("out_plain.pdf");
    let mut trans_plain = HashMap::new();
    trans_plain.insert("p1-b0".to_string(), "这是一段纯中文与英文混合测试。".to_string());
    rebuild_pdf(
        &src_pdf,
        std::slice::from_ref(&block),
        &trans_plain,
        &chain,
        &RebuildOptions {
            mask_original: true,
            output_mono: Some(plain_pdf.clone()),
            output_dual: None,
        },
    )
    .unwrap();
    let plain_doc = Document::load(&plain_pdf).unwrap();
    let plain_page = plain_doc.get_dictionary(*plain_doc.get_pages().get(&1).unwrap()).unwrap();
    let plain_res = plain_page.get(b"Resources").unwrap().as_dict().unwrap();
    let plain_font_dict = plain_doc
        .get_dictionary(plain_res.get(b"Font").unwrap().as_reference().unwrap())
        .unwrap();
    assert!(plain_font_dict.has(b"F_CJK"));
    assert!(
        !plain_font_dict.has(b"F_FB0"),
        "unused fallback font must NOT be embedded in plain CJK PDF"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
