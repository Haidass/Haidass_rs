//! Inline mathematical formula detection and `{vN}` placeholder protection.
//!
//! Aligned with PDFMathTranslate / BabelDOC conventions: glyphs rendered in
//! TeX/STIX/Cambria math fonts, Unicode math symbols, or script-shifted math
//! expressions inside prose paragraphs are replaced with `{v0}`, `{v1}`, ...
//! placeholders before translation and restored verbatim during PDF rebuild.

use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::layout::BBox;
use crate::pdf::extract::ExtractedGlyph;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InlineFormula {
    pub id: usize,
    pub placeholder: String,
    pub text: String,
    pub bbox: BBox,
    pub font_size: f32,
}

fn math_font_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(^|[-+_])(CMMI|CMSY|CMEX|MSBM|MSAM|EUFM|EUSM|EURM|CMBSY|CMMIB|LMMath|STIX|CambriaMath|Asana-Math|XITS-Math|TeXGyre.*Math|MTMI|MTSY|MTEX|Symbol|Math|Mathematica|MarVoSym|txsy|pxsy|rtxmi)",
        )
        .unwrap()
    })
}

pub fn is_math_font(font_name: &str) -> bool {
    !font_name.is_empty() && math_font_regex().is_match(font_name)
}

pub fn is_math_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        // Greek & Coptic
        0x0370..=0x03FF
        // Superscripts and Subscripts
        | 0x2070..=0x209F
        // Letterlike Symbols (ℝ, ℂ, ℕ, ℤ, ℓ, ℏ, ...)
        | 0x2100..=0x214F
        // Arrows
        | 0x2190..=0x21FF
        // Mathematical Operators (∀, ∂, ∃, ∑, ∏, √, ∞, ∫, ≈, ≠, ≤, ≥, ...)
        | 0x2200..=0x22FF
        // Miscellaneous Technical / Math Symbols A & B
        | 0x27C0..=0x27EF
        | 0x2980..=0x29FF
        | 0x2A00..=0x2AFF
        // Mathematical Alphanumeric Symbols
        | 0x1D400..=0x1D7FF
    ) || matches!(ch, '±' | '×' | '÷' | '¬' | '·')
}

/// Returns true if a glyph is clearly a mathematical symbol/variable inside a line.
pub fn is_formula_glyph(
    glyph: &ExtractedGlyph,
    line_median_size: f32,
    line_median_baseline: f32,
) -> bool {
    if is_math_font(&glyph.font_name) {
        return true;
    }
    if glyph.text.chars().any(is_math_char) {
        return true;
    }
    // Detect sub/superscript tokens shifted away from baseline at smaller font size.
    let size_ratio = glyph.font_size / line_median_size.max(1.0);
    let baseline_shift = (glyph.baseline_y - line_median_baseline).abs();
    if size_ratio < 0.78 && baseline_shift > line_median_size * 0.22 {
        // Avoid treating standalone footnote citation digits at end of sentence as formulas
        // unless they contain math chars or sit next to math glyphs (handled in context pass).
        let is_plain_digits = glyph.text.chars().all(|c| c.is_ascii_digit());
        if !is_plain_digits {
            return true;
        }
    }
    false
}

/// Restore `{v0}`, `{v1}`, ... placeholders inside translated text using the recorded formulas.
/// Also handles common LLM formatting drift like `{ v0 }` or `｛v0｝`.
pub fn restore_placeholders(translated: &str, formulas: &[InlineFormula]) -> String {
    if formulas.is_empty() {
        return translated.to_string();
    }
    let mut out = translated.to_string();
    for f in formulas {
        out = out.replace(&f.placeholder, &f.text);
        let spaced = format!("{{ v{} }}", f.id);
        if out.contains(&spaced) {
            out = out.replace(&spaced, &f.text);
        }
        let fullwidth = format!("｛v{}｝", f.id);
        if out.contains(&fullwidth) {
            out = out.replace(&fullwidth, &f.text);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_tex_math_fonts_and_unicode() {
        assert!(is_math_font("ABCDEF+CMMI10"));
        assert!(is_math_font("CMSY8"));
        assert!(is_math_font("STIXGeneral-Italic"));
        assert!(!is_math_font("TimesNewRomanPSMT"));
        assert!(is_math_char('∑'));
        assert!(is_math_char('α'));
        assert!(!is_math_char('a'));
    }

    #[test]
    fn restores_formula_placeholders() {
        let formulas = vec![InlineFormula {
            id: 0,
            placeholder: "{v0}".to_string(),
            text: "x_i + α".to_string(),
            bbox: BBox {
                x0: 0.0,
                y0: 0.0,
                x1: 10.0,
                y1: 10.0,
            },
            font_size: 10.0,
        }];
        assert_eq!(
            restore_placeholders("公式 {v0} 表示输入。", &formulas),
            "公式 x_i + α 表示输入。"
        );
        assert_eq!(
            restore_placeholders("公式｛v0｝表示输入。", &formulas),
            "公式x_i + α表示输入。"
        );
    }
}
