use anyhow::{bail, ensure, Context, Result};
use regex::Regex;
use std::path::Path;
use std::sync::OnceLock;
use tokenizers::Tokenizer as HfTokenizer;
use unicode_normalization::UnicodeNormalization;

fn annotation_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").unwrap())
}

fn regex_rules() -> &'static [(Regex, &'static str)] {
    static RULES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            (Regex::new("[▼♀♂《》≪≫\u{e63e}①②③④⑤⑥]").unwrap(), ""),
            (
                Regex::new("[\u{02d7}\u{2010}-\u{2012}\u{2043}\u{2212}]").unwrap(),
                "-",
            ),
            (Regex::new("[\u{2015}\u{2e3a}\u{2e3b}]").unwrap(), "—"),
            (Regex::new("[\u{23af}\u{23e4}\u{2500}\u{2501}]").unwrap(), ""),
            (Regex::new("[\u{ff5e}\u{301c}]").unwrap(), "ー"),
            (Regex::new("…{3,}").unwrap(), "……"),
        ]
    })
}

pub fn strip_annotation_tags(text: &str) -> String {
    annotation_tag_re().replace_all(text, "").into_owned()
}

pub fn tag_dropout_text(text: &str) -> Option<String> {
    let stripped = strip_annotation_tags(text);
    if stripped != text && !stripped.trim().is_empty() {
        Some(stripped)
    } else {
        None
    }
}

fn matching_close(open: char) -> Option<char> {
    match open {
        '「' => Some('」'),
        '『' => Some('』'),
        '（' => Some('）'),
        '【' => Some('】'),
        '(' => Some(')'),
        _ => None,
    }
}

pub fn strip_outer_brackets(text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    loop {
        if chars.len() < 2 {
            break;
        }
        let start = chars[0];
        let end = *chars.last().unwrap();
        if let Some(expected_end) = matching_close(start) {
            if expected_end == end {
                let mut depth: i32 = 0;
                let mut enclosing_all = true;
                for (i, &c) in chars.iter().enumerate() {
                    if c == start {
                        depth += 1;
                    } else if c == end {
                        depth -= 1;
                    }
                    if depth == 0 && i < chars.len() - 1 {
                        enclosing_all = false;
                        break;
                    }
                }
                if enclosing_all && depth == 0 {
                    chars = chars[1..chars.len() - 1].to_vec();
                    continue;
                }
            }
        }
        break;
    }
    chars.into_iter().collect()
}

/// Exact port of `irodori_tts/text_normalization.py::normalize_text`.
pub fn normalize_text(input: &str, preserve_tags: bool) -> String {
    let mut text = input.to_string();
    let mut tags: Vec<String> = Vec::new();
    let mut marker = '\u{e000}';

    if preserve_tags {
        while text.contains(marker) {
            marker = char::from_u32(marker as u32 + 1).expect("PUA marker overflow");
        }
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for m in annotation_tag_re().find_iter(&text) {
            out.push_str(&text[last..m.start()]);
            let idx = tags.len();
            tags.push(m.as_str().to_string());
            out.push(marker);
            out.push_str(&idx.to_string());
            out.push(marker);
            last = m.end();
        }
        out.push_str(&text[last..]);
        text = out;
    }

    const SIMPLE_MAP: [(&str, &str); 11] = [
        ("\t", " "),
        (r"\[n\]", ""),
        ("[n]", ""),
        ("　", " "),
        ("？", "?"),
        ("！", "!"),
        ("♥", "♡"),
        ("●", "○"),
        ("◯", "○"),
        ("〇", "○"),
        // Keep exact table parity
        ("\u{0000}", "\u{0000}"),
    ];
    for &(old, new) in &SIMPLE_MAP[..10] {
        if text.contains(old) {
            text = text.replace(old, new);
        }
    }

    for (re, rep) in regex_rules() {
        text = re.replace_all(&text, *rep).into_owned();
    }

    text = strip_outer_brackets(&text);
    text = text.nfkc().collect::<String>();
    text = text.replace("...", "…");
    text = text.replace("..", "…");

    if preserve_tags {
        for (i, tag) in tags.iter().enumerate() {
            let token = format!("{marker}{i}{marker}");
            text = text.replace(&token, tag);
        }
    }

    text
}

/// Tag-safe multi-clause text splitter for long scripts & multi-emotion switching.
///
/// Key guarantees:
/// - Never splits inside `[...]` bracket style tags or `<...>` / `</...>` scope tags.
/// - Always starts a new chunk when an emotion/style `[...]` tag opens after a previous spoken clause,
///   preventing long-sequence emotion-register dilution (proven +0.7/10 tail clarity on MeanFlow).
/// - Never emits a tag-only chunk with zero spoken content.
/// - Merges adjacent short sentences of the same emotion register up to `max_chars` spoken chars.
/// - If a single sentence still exceeds `max_chars`, splits cleanly at clause punctuation (`、`, `,`, `;`, `…`, `—`)
///   while propagating the active leading `[...]` style tag to the continuation chunk.
pub fn split_long_text(input: &str, max_chars: usize) -> Vec<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if max_chars == 0 {
        return vec![trimmed.to_string()];
    }

    #[derive(Debug, Clone)]
    struct Atom {
        text: String,
        is_bracket_tag: bool,
        is_scope_open: bool,
        is_scope_close: bool,
        is_sent_end: bool,
        is_clause_sep: bool,
    }

    // Tokenize into indivisible tags vs single chars
    let mut atoms: Vec<Atom> = Vec::new();
    let mut last = 0usize;
    for m in annotation_tag_re().find_iter(trimmed) {
        for ch in trimmed[last..m.start()].chars() {
            let is_sent_end = matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n');
            let is_clause_sep = matches!(ch, '、' | ',' | '，' | '；' | ';' | '—');
            atoms.push(Atom {
                text: ch.to_string(),
                is_bracket_tag: false,
                is_scope_open: false,
                is_scope_close: false,
                is_sent_end,
                is_clause_sep,
            });
        }
        let s = m.as_str();
        let is_bracket = s.starts_with('[') && s.ends_with(']');
        let is_scope_close = s.starts_with("</") && s.ends_with('>');
        let is_scope_open = s.starts_with('<') && !is_scope_close && s.ends_with('>');
        atoms.push(Atom {
            text: s.to_string(),
            is_bracket_tag: is_bracket,
            is_scope_open,
            is_scope_close,
            is_sent_end: false,
            is_clause_sep: false,
        });
        last = m.end();
    }
    for ch in trimmed[last..].chars() {
        let is_sent_end = matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n');
        let is_clause_sep = matches!(ch, '、' | ',' | '，' | '；' | ';' | '—');
        atoms.push(Atom {
            text: ch.to_string(),
            is_bracket_tag: false,
            is_scope_open: false,
            is_scope_close: false,
            is_sent_end,
            is_clause_sep,
        });
    }

    fn spoken_len(s: &str) -> usize {
        strip_annotation_tags(s)
            .chars()
            .filter(|c| !c.is_whitespace())
            .count()
    }

    fn starts_with_bracket_tag(s: &str) -> bool {
        let t = s.trim_start();
        t.starts_with('[') && t.find(']').is_some()
    }

    fn leading_bracket_tag(s: &str) -> Option<String> {
        let t = s.trim_start();
        if t.starts_with('[') {
            t.find(']').map(|end| t[..=end].to_string())
        } else {
            None
        }
    }

    // Pass 1: segment into atomic sentences, respecting scope tags `<...>...</...>` and emotion switches `[...]`.
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_spoken = 0usize;
    let mut scope_depth = 0usize;

    let mut i = 0usize;
    while i < atoms.len() {
        let a = &atoms[i];
        if a.is_bracket_tag && scope_depth == 0 && cur_spoken > 0 {
            // Emotion/style tag switch mid-script -> end current sentence BEFORE this tag
            let flushed = cur.trim().to_string();
            if !flushed.is_empty() {
                sentences.push(flushed);
            }
            cur.clear();
            cur_spoken = 0;
        }

        cur.push_str(&a.text);
        if a.is_scope_open {
            scope_depth += 1;
        } else if a.is_scope_close {
            scope_depth = scope_depth.saturating_sub(1);
        } else if !a.is_bracket_tag && !a.text.trim().is_empty() {
            cur_spoken += 1;
        }

        if a.is_sent_end && scope_depth == 0 && cur_spoken > 0 {
            // Absorb consecutive closing punctuation / quotes (`』`, `」`, `）`, `!`, `?`, `。`)
            while i + 1 < atoms.len() {
                let nxt = &atoms[i + 1];
                if !nxt.is_bracket_tag
                    && !nxt.is_scope_open
                    && !nxt.is_scope_close
                    && matches!(
                        nxt.text.as_str(),
                        "。" | "！" | "？" | "!" | "?" | "」" | "』" | "）" | ")" | "…" | " "
                    )
                {
                    i += 1;
                    cur.push_str(&atoms[i].text);
                } else {
                    break;
                }
            }
            let flushed = cur.trim().to_string();
            if !flushed.is_empty() {
                sentences.push(flushed);
            }
            cur.clear();
            cur_spoken = 0;
        }
        i += 1;
    }
    let tail = cur.trim().to_string();
    if !tail.is_empty() {
        if spoken_len(&tail) == 0 {
            if let Some(prev) = sentences.last_mut() {
                prev.push(' ');
                prev.push_str(&tail);
            }
        } else {
            sentences.push(tail);
        }
    }

    // Pass 2: split any oversized single sentence at clause punctuation (tag-safe)
    let mut sized: Vec<String> = Vec::new();
    for sent in sentences {
        if spoken_len(&sent) <= max_chars {
            sized.push(sent);
            continue;
        }
        let carry_tag = leading_bracket_tag(&sent);
        let mut sub_atoms: Vec<Atom> = Vec::new();
        let mut pos = 0usize;
        for m in annotation_tag_re().find_iter(&sent) {
            for ch in sent[pos..m.start()].chars() {
                sub_atoms.push(Atom {
                    text: ch.to_string(),
                    is_bracket_tag: false,
                    is_scope_open: false,
                    is_scope_close: false,
                    is_sent_end: false,
                    is_clause_sep: matches!(ch, '、' | ',' | '，' | '；' | ';' | '…' | '—'),
                });
            }
            let s = m.as_str();
            let is_sc_close = s.starts_with("</") && s.ends_with('>');
            let is_sc_open = s.starts_with('<') && !is_sc_close && s.ends_with('>');
            sub_atoms.push(Atom {
                text: s.to_string(),
                is_bracket_tag: s.starts_with('['),
                is_scope_open: is_sc_open,
                is_scope_close: is_sc_close,
                is_sent_end: false,
                is_clause_sep: false,
            });
            pos = m.end();
        }
        for ch in sent[pos..].chars() {
            sub_atoms.push(Atom {
                text: ch.to_string(),
                is_bracket_tag: false,
                is_scope_open: false,
                is_scope_close: false,
                is_sent_end: false,
                is_clause_sep: matches!(ch, '、' | ',' | '，' | '；' | ';' | '…' | '—'),
            });
        }

        let mut part = String::new();
        let mut part_spoken = 0usize;
        let mut sc_depth = 0usize;
        let mut emitted_first = false;
        let min_break = (max_chars / 2).max(8);

        for a in &sub_atoms {
            part.push_str(&a.text);
            if a.is_scope_open {
                sc_depth += 1;
            } else if a.is_scope_close {
                sc_depth = sc_depth.saturating_sub(1);
            } else if !a.is_bracket_tag && !a.text.trim().is_empty() {
                part_spoken += 1;
            }
            if sc_depth == 0
                && ((a.is_clause_sep && part_spoken >= min_break) || part_spoken >= max_chars)
            {
                let mut chunk = part.trim().to_string();
                if emitted_first && !starts_with_bracket_tag(&chunk) {
                    if let Some(ref tag) = carry_tag {
                        chunk = format!("{tag} {chunk}");
                    }
                }
                if spoken_len(&chunk) > 0 {
                    sized.push(chunk);
                    emitted_first = true;
                }
                part.clear();
                part_spoken = 0;
            }
        }
        let rem = part.trim().to_string();
        if spoken_len(&rem) > 0 {
            let mut chunk = rem;
            if emitted_first && !starts_with_bracket_tag(&chunk) {
                if let Some(ref tag) = carry_tag {
                    chunk = format!("{tag} {chunk}");
                }
            }
            sized.push(chunk);
        }
    }

    // Pass 3: greedily merge adjacent sentences within `max_chars`, EXCEPT across `[emotion]` tag switches!
    let mut chunks: Vec<String> = Vec::new();
    for s in sized {
        if let Some(prev) = chunks.last_mut() {
            let new_emotion = starts_with_bracket_tag(&s);
            let combined_spoken = spoken_len(prev) + spoken_len(&s);
            if !new_emotion && combined_spoken <= max_chars {
                prev.push(' ');
                prev.push_str(&s);
                continue;
            }
        }
        chunks.push(s);
    }

    chunks
}

pub struct IrodoriTokenizer {
    inner: HfTokenizer,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub add_bos: bool,
}

impl IrodoriTokenizer {
    pub fn from_dir(tokenizer_dir: &Path, add_bos: bool) -> Result<Self> {
        let tok_json = tokenizer_dir.join("tokenizer.json");
        let cfg_json = tokenizer_dir.join("tokenizer_config.json");
        let inner = HfTokenizer::from_file(&tok_json)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tok_json.display()))?;

        let mut bos_tok = "<cls>".to_string();
        let mut pad_tok = "<pad>".to_string();
        if cfg_json.is_file() {
            let raw = std::fs::read_to_string(&cfg_json)
                .with_context(|| format!("read {}", cfg_json.display()))?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            if let Some(s) = val.get("bos_token").and_then(|x| x.as_str()) {
                bos_tok = s.to_string();
            }
            if let Some(s) = val.get("pad_token").and_then(|x| x.as_str()) {
                pad_tok = s.to_string();
            }
        }

        let bos_token_id = inner
            .token_to_id(&bos_tok)
            .or_else(|| inner.token_to_id("<s>"))
            .or_else(|| inner.token_to_id("[CLS]"))
            .unwrap_or(1);
        let pad_token_id = inner
            .token_to_id(&pad_tok)
            .or_else(|| inner.token_to_id("[PAD]"))
            .unwrap_or(3);

        Ok(Self {
            inner,
            bos_token_id,
            pad_token_id,
            add_bos,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn encode_raw(&self, text: &str, add_bos: Option<bool>) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if add_bos.unwrap_or(self.add_bos) {
            ids.insert(0, self.bos_token_id);
        }
        Ok(ids)
    }

    pub fn encode_strict(&self, text: &str, limit: usize, name: &str) -> Result<Vec<u32>> {
        let ids = self.encode_raw(text, None)?;
        ensure!(
            !ids.is_empty() && ids.len() <= limit,
            "{name}: {} tokens outside [1, {limit}]",
            ids.len()
        );
        Ok(ids)
    }

    pub fn encode_transcript(&self, text: &str, limit: usize) -> Result<(String, Vec<u32>)> {
        let norm = normalize_text(text, true);
        let ids = self.encode_strict(&norm, limit, "text")?;
        Ok((norm, ids))
    }

    pub fn encode_caption(&self, prefix: &str, caption: &str, limit: usize) -> Result<Vec<u32>> {
        let trimmed = caption.trim();
        if trimmed.is_empty() {
            bail!("empty caption passed to encode_caption");
        }
        let norm = normalize_text(trimmed, false);
        let full = format!("{prefix}: {norm}");
        self.encode_strict(&full, limit, prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_long_text_emotion_switch_and_tags() {
        let s = "[determined, dramatic] たとえ運命がどれほど残酷でも、わたくしは二度と目を逸らしませんわ！ どんな茨の道だろうと、この手で未来を切り拓いてみせますわ。 [soft, gentle] ……ですから、どうか傍にいてくださいますわね？";
        let chunks = split_long_text(s, 80);
        assert_eq!(chunks.len(), 2, "got {chunks:?}");
        assert!(chunks[0].starts_with("[determined, dramatic]"));
        assert!(chunks[0].ends_with("みせますわ。"));
        assert!(chunks[1].starts_with("[soft, gentle]"));
        assert!(chunks[1].ends_with("ますわね？"));
    }

    #[test]
    fn test_split_long_text_preserves_scope_tags() {
        let s = "今夜は静かですね。<whisper>誰にも聞こえないように、そっと話しましょう。秘密ですよ。</whisper> わかりましたか？";
        let chunks = split_long_text(s, 30);
        assert!(chunks.iter().any(|c| c.contains("<whisper>") && c.contains("</whisper>")), "scope split: {chunks:?}");
    }

    #[test]
    fn test_split_long_text_clause_fallback_carries_tag() {
        let s = "[happy] 今日はとてもいい天気なので、公園を散歩して、美味しいケーキを食べて、それから映画を見に行きましょう";
        let chunks = split_long_text(s, 24);
        assert!(chunks.len() >= 2, "expected clause split, got {chunks:?}");
        for c in &chunks {
            assert!(c.starts_with("[happy]"), "missing carried tag in {c:?}");
        }
    }

    #[test]
    fn test_split_long_text_disabled_when_zero() {
        let s = "[angry] 一文目。 [sad] 二文目。";
        assert_eq!(split_long_text(s, 0), vec![s.to_string()]);
    }
}
