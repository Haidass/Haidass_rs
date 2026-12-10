//! Exact Rust port of Haidass-Image-Instruct 0.2.0 `runtime/prompt_routing.py`
//! (`display_text_routing` + v1/v2 spelling annotations).

use regex::Regex;
use std::sync::OnceLock;

fn annotation_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*\(spelled:\s*[^)\n]*\)").unwrap())
}

fn non_display_before_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)(?:",
            r"\b(?:in the style of|inspired by|reminiscent of|reimagined version of|",
            r"evoking|aesthetics? of|atmosphere of|mood of)\b[^.!?\x22\u{201c}\n]{0,55}",
            r"|\b(?:from|of)\s+the\s+(?:film|movie|game|series|anime|novel|show|franchise|play)\b[^.!?\x22\u{201c}\n]{0,25}",
            r"|\bthe\s+(?:film|movie|game|series|anime|novel|play)\s*$",
            r"|\b(?:concept art|artwork|art piece|illustration|sculpture|portrait|",
            r"painting|photograph|photo|scene|character concept)(?:\s+piece)?\s+",
            r"(?:entitled|dubbed|titled|called|named)\s*$",
            r"|\b(?:portraying|capturing|embodying|representing|encapsulating|",
            r"highlighting|symbolizing|depicting|depict|illustrating)\s+(?:the\s+|a\s+|an\s+)?",
            r"(?:concept\s+of|theme\s+of|essence\s+of|idea\s+of|notion\s+of|",
            r"feeling\s+of|sense\s+of|mood\s+of)?\s*$",
            r"|\b(?:appears?\s+to\s+be|seems?\s+to\s+be|so-called|",
            r"like\s+(?:a|an|the))\s*$",
            r")\s*$"
        ))
        .unwrap()
    })
}

fn non_display_after_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)^\s*(?:",
            r"patterns?|motifs?|concept|theme|style|aesthetics?|",
            r"vibe|metaphor|mood|atmosphere|",
            r"from\s+the\s+(?:legend|series|film|movie|game)",
            r")\b"
        ))
        .unwrap()
    })
}

fn strong_text_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)\b(?:",
            r"says|saying|said|reads|reading|read|",
            r"written|write|writes|writing|handwritten|scrawled|inscribed|inscription|",
            r"spell|spells|spelled|spelling|",
            r"engraved|etched|embossed|printed|stamped|stenciled|",
            r"emblazoned|stitched|embroidered|carved|",
            r"proclaim|proclaims|proclaiming|declare|declares|declaring|",
            r"announces|announcing|announced|advertises|advertising|advertised|lists|listing|",
            r"labeled|labelled|marked|captioned|",
            r"word|words|text|letter|letters|lettering|phrase|slogan|motto|caption|",
            r"headline|subheading|subtitle|tagline|heading|acronym|",
            r"font|script|typography|calligraphy|graffiti|chalk|marker|",
            r"number|message|watermark|monogram|initials",
            r")\b"
        ))
        .unwrap()
    })
}

fn dedicated_text_surface_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)\b(?:",
            r"sign|signs|signboard|signpost|signage|billboard|banner|placard|marquee|",
            r"chalkboard|whiteboard|blackboard|scoreboard|",
            r"speech\s+bubble|thought\s+bubble|",
            r"plaque|nameplate|license\s+plate|tombstone|gravestone|",
            r"storefront|store\s+front|shopfront|",
            r"book|books|book\s+cover|notebook|diary|journal|page|pages|spine|",
            r"magazine|newspaper|poster|flyer|brochure|menu|business\s+card|postcard|",
            r"invitation|ticket|receipt|certificate|diploma|album\s+cover|slide|presentation|",
            r"advertisement|logo|",
            r"label|labels|tag|tags|sticker|stickers|badge|patch|stamp",
            r")\b"
        ))
        .unwrap()
    })
}

fn print_design_media_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)\b(?:",
            r"poster|flyer|brochure|menu|business\s+card|album\s+cover|book\s+cover|",
            r"magazine\s+cover|newspaper|billboard|banner|signpost|placard|marquee|",
            r"invitation|postcard|certificate|diploma|ticket|receipt|",
            r"ppt|slide|presentation|advertisement|logo",
            r")\b"
        ))
        .unwrap()
    })
}

fn general_surface_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)\b(?:",
            r"cover|card|envelope|tattoo|bubble|screen|monitor|board|kiosk|booth|backdrop|",
            r"mural|sidewalk|pavement|plate|",
            r"jersey|shirt|t-shirt|hoodie|jacket|cap|hat|apron|",
            r"mug|cup|bottle|jar|can|box|bag|package|packaging|",
            r"cake|curtain|cloth|",
            r"boat|truck|car|bus|train|plane|window|door|wall|canvas|paper|",
            r"clock|calendar|flag|ribbon|trophy|medal",
            r")\b"
        ))
        .unwrap()
    })
}

fn explicit_render_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)\b(?:",
            r"display|displays|displaying|displayed|",
            r"show|shows|showing|shown|showcasing|showcase|",
            r"featuring|features|feature|featured|bearing|bears|",
            r"painted|drawn|forming|formed|shaped|arranged|",
            r"wrapped\s+with|",
            r"across\s+(?:the|its)\s+(?:chest|front|back|side|top|sky|wall|window)|",
            r"on\s+(?:the|its)\s+(?:front|back|side|chest|top|cover|spine|page|surface|wall|window|door)",
            r")\b"
        ))
        .unwrap()
    })
}

fn zh_text_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:写着|写有|字样|文字|标语|招牌|横幅|海报|标题|书名|印着|印有|刻着|刻有|题字|书法|霓虹|灯牌|牌子|标签|字幕|广告牌|黑板|白板|纸条|信封|书皮|封面|名片|徽章|车牌|路牌|字体|大字|小字)",
        )
        .unwrap()
    })
}

fn zh_non_display_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:名为|模仿|致敬)\s*$").unwrap())
}

fn abbrev_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|Est|No|Co|Inc|Ltd|vs|eg|ie|etc)\.$")
            .unwrap()
    })
}

fn sent_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[.!?。！？\n](?:\s+|$)").unwrap())
}

fn colon_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r":\s*$").unwrap())
}

fn escaped_char_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"\\(["'\\])"#).unwrap())
}

fn closer_for(c: char) -> Option<char> {
    match c {
        '"' => Some('"'),
        '\u{201c}' => Some('\u{201d}'),
        '「' => Some('」'),
        '『' => Some('』'),
        '\'' => Some('\''),
        '\u{2018}' => Some('\u{2019}'),
        _ => None,
    }
}

fn is_escaped(chars: &[char], pos: usize) -> bool {
    let mut start = pos;
    while start > 0 && chars[start - 1] == '\\' {
        start -= 1;
    }
    (pos - start) % 2 == 1
}

fn is_word_apostrophe(chars: &[char], pos: usize) -> bool {
    pos > 0
        && pos + 1 < chars.len()
        && chars[pos - 1].is_alphanumeric()
        && chars[pos + 1].is_alphanumeric()
}

/// Match colloquial `'n'` (e.g. `rock 'n' roll`).
fn match_colloquial_n(chars: &[char], pos: usize) -> Option<usize> {
    if pos < 2 || pos + 4 >= chars.len() {
        return None;
    }
    if !(chars[pos - 1].is_whitespace() && chars[pos - 2].is_ascii_lowercase()) {
        return None;
    }
    if !matches!(chars[pos], '\'' | '\u{2018}') {
        return None;
    }
    if chars[pos + 1] != 'n' {
        return None;
    }
    if !matches!(chars[pos + 2], '\'' | '\u{2019}') {
        return None;
    }
    let mut k = pos + 3;
    let mut saw_ws = false;
    while k < chars.len() && chars[k].is_whitespace() {
        saw_ws = true;
        k += 1;
    }
    if saw_ws && k < chars.len() && chars[k].is_ascii_lowercase() {
        Some(pos + 3)
    } else {
        None
    }
}

pub fn normalize_single_quotes(prompt: &str) -> String {
    let chars: Vec<char> = prompt.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(prompt.len());
    let mut pos = 0;

    while pos < n {
        if chars[pos..].starts_with(&['(', 's', 'p', 'e', 'l', 'l', 'e', 'd', ':']) {
            if let Some(rel) = chars[pos + 8..].iter().position(|&c| c == ')') {
                let end = pos + 8 + rel;
                out.extend(&chars[pos..=end]);
                pos = end + 1;
                continue;
            }
        }

        let ch = chars[pos];
        if matches!(ch, '"' | '\u{201c}' | '「' | '『') && !is_escaped(&chars, pos) {
            let closer = closer_for(ch).unwrap();
            let mut end = pos + 1;
            let mut found = false;
            while end < n && chars[end] != '\r' && chars[end] != '\n' {
                if chars[end] == closer && !is_escaped(&chars, end) {
                    out.extend(&chars[pos..=end]);
                    pos = end + 1;
                    found = true;
                    break;
                }
                end += 1;
            }
            if !found {
                out.push(ch);
                pos += 1;
            }
            continue;
        }

        if matches!(ch, '\'' | '\u{2018}') && !is_escaped(&chars, pos) {
            if let Some(cn_end) = match_colloquial_n(&chars, pos) {
                out.extend(&chars[pos..cn_end]);
                pos = cn_end;
                continue;
            }
            if is_word_apostrophe(&chars, pos) || (pos > 0 && chars[pos - 1].is_alphanumeric()) {
                out.push(ch);
                pos += 1;
                continue;
            }

            let mut end = pos + 1;
            let mut matched = None;
            while end < n && chars[end] != '\r' && chars[end] != '\n' {
                let is_valid = if ch == '\'' {
                    chars[end] == '\''
                } else {
                    chars[end] == '\u{2019}' || chars[end] == '\''
                };
                if is_valid && !is_escaped(&chars, end) {
                    if is_word_apostrophe(&chars, end)
                        || (end + 1 < n && chars[end + 1].is_alphanumeric())
                    {
                        end += 1;
                        continue;
                    }
                    matched = Some(end);
                    break;
                }
                end += 1;
            }
            if let Some(m) = matched {
                if m > pos + 1 {
                    let inner: String = chars[pos + 1..m].iter().collect();
                    if !inner.trim().is_empty() {
                        out.push('"');
                        out.push_str(&inner);
                        out.push('"');
                        pos = m + 1;
                        continue;
                    }
                }
            }
        }

        out.push(ch);
        pos += 1;
    }
    out
}

/// Returns `(byte_start, byte_end, inner_string)` spans matching `find_quoted_spans`.
fn find_quoted_spans(prompt: &str) -> Vec<(usize, usize, String)> {
    let chars: Vec<char> = prompt.chars().collect();
    let mut byte_idx: Vec<usize> = prompt.char_indices().map(|(i, _)| i).collect();
    byte_idx.push(prompt.len());
    let n = chars.len();
    let mut spans = Vec::new();
    let mut pos = 0;

    while pos < n {
        if chars[pos..].starts_with(&['(', 's', 'p', 'e', 'l', 'l', 'e', 'd', ':']) {
            if let Some(rel) = chars[pos + 8..].iter().position(|&c| c == ')') {
                pos = pos + 8 + rel + 1;
                continue;
            }
        }
        let opener = chars[pos];
        let Some(closer) = closer_for(opener) else {
            pos += 1;
            continue;
        };
        if is_escaped(&chars, pos) {
            pos += 1;
            continue;
        }
        if matches!(opener, '\'' | '\u{2018}') {
            if let Some(cn_end) = match_colloquial_n(&chars, pos) {
                pos = cn_end;
                continue;
            }
            if is_word_apostrophe(&chars, pos) || (pos > 0 && chars[pos - 1].is_alphanumeric()) {
                pos += 1;
                continue;
            }
        }
        let mut end = pos + 1;
        let mut found = false;
        while end < n && chars[end] != '\r' && chars[end] != '\n' {
            let is_valid = if opener == '\u{2018}' {
                chars[end] == closer || chars[end] == '\''
            } else {
                chars[end] == closer
            };
            if is_valid && !is_escaped(&chars, end) {
                if matches!(opener, '\'' | '\u{2018}')
                    && (is_word_apostrophe(&chars, end)
                        || (end + 1 < n && chars[end + 1].is_alphanumeric()))
                {
                    end += 1;
                    continue;
                }
                let inner: String = chars[pos + 1..end].iter().collect();
                spans.push((byte_idx[pos], byte_idx[end + 1], inner));
                pos = end + 1;
                found = true;
                break;
            }
            end += 1;
        }
        if !found {
            pos += 1;
        }
    }
    spans
}

fn sentence_bounds(text: &str, start: usize, end: usize) -> (usize, usize) {
    let mut s_start = 0usize;
    for m in sent_split_re().find_iter(&text[..start]) {
        if text.as_bytes()[m.start()] == b'.' && abbrev_end_re().is_match(&text[..m.start() + 1]) {
            continue;
        }
        s_start = m.end();
    }
    let mut s_end = text.len();
    for m in sent_split_re().find_iter(&text[end..]) {
        let abs_dot = end + m.start();
        if text.as_bytes()[abs_dot] == b'.' && abbrev_end_re().is_match(&text[..abs_dot + 1]) {
            continue;
        }
        s_end = abs_dot + 1;
        break;
    }
    (s_start, s_end)
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let mut idx = s.len();
    let mut count = 0;
    for (i, _) in s.char_indices().rev() {
        idx = i;
        count += 1;
        if count >= max_chars {
            break;
        }
    }
    if count < max_chars { s } else { &s[idx..] }
}

fn head_chars(s: &str, max_chars: usize) -> &str {
    for (count, (i, _)) in s.char_indices().enumerate() {
        if count == max_chars {
            return &s[..i];
        }
    }
    s
}

fn is_display_text_span(prompt: &str, start: usize, end: usize, content: &str) -> bool {
    if content.trim().is_empty() {
        return false;
    }
    let (s_start, s_end) = sentence_bounds(prompt, start, end);
    let before_sent = &prompt[s_start..start];
    let after_sent = &prompt[end..s_end];
    let near_before = tail_chars(before_sent, 70);
    let near_after = head_chars(after_sent, 55);

    if non_display_before_re().is_match(near_before) || non_display_after_re().is_match(near_after)
    {
        return false;
    }
    let opener = prompt[start..].chars().next().unwrap_or('\0');
    if opener == '\u{201c}' && zh_non_display_re().is_match(near_before) {
        return false;
    }
    if matches!(opener, '「' | '『') {
        return true;
    }

    let sent_without_span = format!("{before_sent} {after_sent}");
    if zh_text_cue_re().is_match(&sent_without_span)
        || strong_text_cue_re().is_match(&sent_without_span)
        || dedicated_text_surface_re().is_match(&sent_without_span)
        || (general_surface_cue_re().is_match(&sent_without_span)
            && explicit_render_cue_re().is_match(&sent_without_span))
        || print_design_media_re().is_match(prompt)
        || colon_end_re().is_match(near_before)
    {
        return true;
    }
    false
}

fn format_spelling_v2(target: &str) -> String {
    let cleaned = escaped_char_re().replace_all(target, "$1");
    cleaned
        .split_whitespace()
        .map(|w| {
            let mut s = String::new();
            for (i, ch) in w.chars().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                s.push(ch);
            }
            s
        })
        .collect::<Vec<_>>()
        .join(" / ")
}

/// Route a prompt using 0.2.0 `display_text_routing` and return `(final_prompt, use_writing_lora)`.
pub fn route_prompt(prompt: &str) -> (String, bool) {
    let normalized = normalize_single_quotes(prompt);
    let spans: Vec<(usize, usize, String)> = find_quoted_spans(&normalized)
        .into_iter()
        .filter(|(s, e, c)| is_display_text_span(&normalized, *s, *e, c))
        .collect();
    if spans.is_empty() {
        return (normalized, false);
    }

    let mut out = String::with_capacity(normalized.len() + 64);
    let mut cursor = 0usize;
    for (_start, end, target) in &spans {
        if target.trim().is_empty() || annotation_re().is_match(&normalized[*end..]) {
            continue;
        }
        let suffix = format!(" (spelled: {})", format_spelling_v2(target));
        out.push_str(&normalized[cursor..*end]);
        out.push_str(&suffix);
        cursor = *end;
    }
    out.push_str(&normalized[cursor..]);
    (out, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_upstream_020_prompt_routing_cases() {
        let cases = [
            ("It's a sunny day and I don't know why.", "It's a sunny day and I don't know why.", false),
            ("Blending rock 'n' roll and jazz.", "Blending rock 'n' roll and jazz.", false),
            ("The cats' toys are on the floor.", "The cats' toys are on the floor.", false),
            (r#"A wooden "Joe's Diner" sign by the road."#, r#"A wooden "Joe's Diner" sign by the road."#, true),
            ("A rustic sign for 'Joe's Diner' at dusk.", r#"A rustic sign for "Joe's Diner" at dusk."#, true),
            (r#"A weathered metal sign outside Joe's "Diner & Grill"."#, r#"A weathered metal sign outside Joe's "Diner & Grill"."#, true),
            (r#"A polished brass door plaque for Dr. Lee's "Dental Clinic"."#, r#"A polished brass door plaque for Dr. Lee's "Dental Clinic"."#, true),
            ("A cloth-bound book with 'Field Notes' on the spine.", r#"A cloth-bound book with "Field Notes" on the spine."#, true),
            (r#"A golden retriever having the "best" day at the beach."#, r#"A golden retriever having the "best" day at the beach."#, false),
            ("A landscape painted in the style of Monet's 'Impression, Sunrise'.", r#"A landscape painted in the style of Monet's "Impression, Sunrise"."#, false),
            (r#"A digital painting called "Autumn Solitude" by a foggy lake."#, r#"A digital painting called "Autumn Solitude" by a foggy lake."#, false),
            ("A sign that says 'It's sunny, don't stop!' on the wall.", r#"A sign that says "It's sunny, don't stop!" on the wall."#, true),
        ];
        for (raw, exp_norm, exp_trig) in cases {
            assert_eq!(normalize_single_quotes(raw), exp_norm, "norm mismatch: {raw}");
            let (_, trig) = route_prompt(raw);
            assert_eq!(trig, exp_trig, "trigger mismatch: {raw}");
        }

        let (mixed_out, mixed_trig) = route_prompt("A sign reading 「OPEN」 and '24/7'");
        assert!(mixed_trig);
        assert_eq!(
            mixed_out,
            r#"A sign reading 「OPEN」 (spelled: O P E N) and "24/7" (spelled: 2 4 / 7)"#
        );

        let (zh_out, zh_trig) = route_prompt("A shop banner showing 「拉面」 and 'RAMEN'");
        assert!(zh_trig);
        assert!(zh_out.contains("(spelled: 拉 面)"));
        assert!(zh_out.contains("(spelled: R A M E N)"));
    }
}
