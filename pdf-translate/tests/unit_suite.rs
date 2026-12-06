use haidass_pdf_translate::layout::{BBox, LayoutBox, LayoutClass};
use haidass_pdf_translate::onnx::tensor::{Tensor, binary_f32, broadcast_shape};
use haidass_pdf_translate::pdf::extract::ExtractedGlyph;
use haidass_pdf_translate::pdf::paragraph::{TextAlign, build_page_paragraphs};
use haidass_pdf_translate::pdf::{parse_page_selection, parse_translations_json};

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
