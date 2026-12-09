use crate::gguf::GgufFile;
use anyhow::{Result, bail};
use std::collections::HashMap;

/// Pure-Rust GPT-2 / Qwen2 byte-level BPE tokenizer loaded from GGUF metadata.
pub struct BpeTokenizer {
    token_to_id: HashMap<String, i32>,
    merges: HashMap<(String, String), usize>,
    byte_encoder: [String; 256],
    specials: Vec<(String, i32)>,
}

fn build_byte_encoder() -> [String; 256] {
    let mut bs = Vec::with_capacity(256);
    let mut cs = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as usize);
        cs.push(b as u32);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b as usize);
        cs.push(b as u32);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b as usize);
        cs.push(b as u32);
    }
    let mut used = [false; 256];
    for &b in &bs {
        used[b] = true;
    }
    let mut n = 0u32;
    for b in 0..256 {
        if !used[b] {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out: [String; 256] = std::array::from_fn(|_| String::new());
    for i in 0..256 {
        let ch = char::from_u32(cs[i]).unwrap();
        out[bs[i]] = ch.to_string();
    }
    out
}

fn is_letter(ch: char) -> bool {
    let cp = ch as u32;
    if ch.is_ascii_alphabetic() {
        return true;
    }
    if cp < 0x80 {
        return false;
    }
    if (0xC0..=0x024F).contains(&cp) && cp != 0xD7 && cp != 0xF7 {
        return true;
    }
    if (0x0370..=0x1FFF).contains(&cp)
        || (0x2C00..=0x2DFF).contains(&cp)
        || (0x3040..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || cp >= 0x10000
    {
        return true;
    }
    ch.is_alphabetic()
}

fn is_ws(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t'
            | '\n'
            | '\r'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{00A0}'
            | '\u{2000}'
            | '\u{2001}'
            | '\u{2002}'
            | '\u{200B}'
    )
}

fn is_nl(ch: char) -> bool {
    ch == '\n' || ch == '\r'
}

fn gpt2_pre_tokenize(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let ch = text[i..].chars().next().unwrap();
        let adv = ch.len_utf8();

        // Contractions: 's 't 're 've 'm 'll 'd
        if (ch == '\'' || ch == '\u{2019}') && i + adv < len {
            let rest = &text[i + adv..];
            let mut matched = None;
            for suf in ["ll", "re", "ve", "s", "t", "m", "d"] {
                if rest.len() >= suf.len() && rest[..suf.len()].eq_ignore_ascii_case(suf) {
                    let next_is_letter = rest[suf.len()..]
                        .chars()
                        .next()
                        .map(is_letter)
                        .unwrap_or(false);
                    if !next_is_letter {
                        matched = Some(adv + suf.len());
                        break;
                    }
                }
            }
            if let Some(m) = matched {
                chunks.push(&text[i..i + m]);
                i += m;
                continue;
            }
        }

        // Letters
        if is_letter(ch) {
            let start = i;
            i += adv;
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if !is_letter(c2) {
                    break;
                }
                i += c2.len_utf8();
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Non-letter/digit/space/nl followed by letters
        if !is_nl(ch) && !is_letter(ch) && !ch.is_ascii_digit() && !is_ws(ch) {
            let start = i;
            let after = i + adv;
            if after < len {
                let c2 = text[after..].chars().next().unwrap();
                if is_letter(c2) {
                    i = after + c2.len_utf8();
                    while i < len {
                        let c3 = text[i..].chars().next().unwrap();
                        if !is_letter(c3) {
                            break;
                        }
                        i += c3.len_utf8();
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
        }

        // Single digit \p{N}
        if ch.is_ascii_digit() {
            chunks.push(&text[i..i + adv]);
            i += adv;
            continue;
        }

        // Newlines
        if is_nl(ch) {
            let start = i;
            i += adv;
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if !is_nl(c2) {
                    break;
                }
                i += c2.len_utf8();
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Whitespace
        if is_ws(ch) {
            let start = i;
            let mut ws_end = i + adv;
            while ws_end < len {
                let c2 = text[ws_end..].chars().next().unwrap();
                if !is_ws(c2) || is_nl(c2) {
                    break;
                }
                ws_end += c2.len_utf8();
            }
            let followed_by_non_ws = ws_end < len
                && text[ws_end..]
                    .chars()
                    .next()
                    .map(|c| !is_ws(c) && !is_nl(c))
                    .unwrap_or(false);
            if followed_by_non_ws && ws_end - start > adv {
                // Leave last space to combine with following word
                let mut last_start = start;
                let mut cur = start;
                while cur < ws_end {
                    let c = text[cur..].chars().next().unwrap();
                    last_start = cur;
                    cur += c.len_utf8();
                }
                chunks.push(&text[start..last_start]);
                i = last_start;
                continue;
            }
            i = start + adv;
            if i < len {
                let c2 = text[i..].chars().next().unwrap();
                if is_letter(c2) {
                    i += c2.len_utf8();
                    while i < len {
                        let c3 = text[i..].chars().next().unwrap();
                        if !is_letter(c3) {
                            break;
                        }
                        i += c3.len_utf8();
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
                if c2.is_ascii_digit() {
                    chunks.push(&text[start..i]);
                    continue;
                }
                if !is_ws(c2) && !is_nl(c2) {
                    while i < len {
                        let c3 = text[i..].chars().next().unwrap();
                        if is_ws(c3) || is_letter(c3) || c3.is_ascii_digit() {
                            break;
                        }
                        i += c3.len_utf8();
                    }
                    while i < len {
                        let c3 = text[i..].chars().next().unwrap();
                        if !is_nl(c3) {
                            break;
                        }
                        i += c3.len_utf8();
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            i = ws_end;
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if !is_nl(c2) {
                    break;
                }
                i += c2.len_utf8();
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Punctuation / symbols
        let start = i;
        i += adv;
        while i < len {
            let c2 = text[i..].chars().next().unwrap();
            if is_ws(c2) || is_letter(c2) || c2.is_ascii_digit() {
                break;
            }
            i += c2.len_utf8();
        }
        while i < len {
            let c2 = text[i..].chars().next().unwrap();
            if !is_nl(c2) {
                break;
            }
            i += c2.len_utf8();
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .get_arr_str("tokenizer.ggml.tokens")
            .ok_or_else(|| anyhow::anyhow!("Missing tokenizer.ggml.tokens in GGUF"))?;
        let merges_raw = gguf
            .get_arr_str("tokenizer.ggml.merges")
            .ok_or_else(|| anyhow::anyhow!("Missing tokenizer.ggml.merges in GGUF"))?;

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut specials = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            token_to_id.insert(tok.clone(), idx as i32);
            if tok.starts_with("<|") && tok.ends_with("|>") {
                specials.push((tok.clone(), idx as i32));
            }
        }
        // Sort longest special first for greedy matching.
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        if token_to_id.is_empty() {
            bail!("Empty BPE vocabulary in GGUF");
        }

        Ok(Self {
            token_to_id,
            merges,
            byte_encoder: build_byte_encoder(),
            specials,
        })
    }

    pub fn from_vocab_merges(tokens: &[String], merges_raw: &[String]) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut specials = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            token_to_id.insert(tok.clone(), idx as i32);
            if tok.starts_with("<|") && tok.ends_with("|>") {
                specials.push((tok.clone(), idx as i32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }
        Self {
            token_to_id,
            merges,
            byte_encoder: build_byte_encoder(),
            specials,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // Check special tokens first
            let mut matched_special = None;
            if text.as_bytes()[pos] == b'<' {
                let rest = &text[pos..];
                for (sp, id) in &self.specials {
                    if rest.starts_with(sp.as_str()) {
                        matched_special = Some((sp.len(), *id));
                        break;
                    }
                }
            }
            if let Some((slen, sid)) = matched_special {
                out.push(sid);
                pos += slen;
                continue;
            }

            // Find next '<|' boundary so normal text runs through pre-tokenizer + BPE
            let next_sp = text[pos + 1..]
                .find("<|")
                .map(|off| pos + 1 + off)
                .unwrap_or(text.len());
            let seg = &text[pos..next_sp];
            for chunk in gpt2_pre_tokenize(seg) {
                self.encode_chunk(chunk, &mut out);
            }
            pos = next_sp;
        }
        out
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        let mut word: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize].clone())
            .collect();

        if word.is_empty() {
            return;
        }

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }

        for piece in word {
            if let Some(&id) = self.token_to_id.get(&piece) {
                out.push(id);
            }
        }
    }
}
