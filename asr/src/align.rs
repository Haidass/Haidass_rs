use serde::Serialize;

/// Raw token emitted by sherpa-onnx with its absolute emission timestamp (seconds).
#[derive(Debug, Clone, PartialEq)]
pub struct RawTimedToken {
    pub token: String,
    pub timestamp: f64,
}

/// Word/character-level timed unit (CJK characters individual, Latin/digit BPE pieces merged).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimedToken {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// Subtitle/sentence-level timed segment.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimedSegment {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

const DEFAULT_TOKEN_DURATION: f64 = 0.20;
const MAX_TOKEN_DURATION: f64 = 0.60;
const SEGMENT_GAP_SECONDS: f64 = 0.65;
const MAX_SEGMENT_UNITS: usize = 26;

/// Merge SentencePiece/BPE tokens (`▁hello`, `world`, `▁你`, `好`) into clean
/// word/character units with monotonic `[start, end]` intervals in seconds.
pub fn merge_raw_tokens(
    raw: &[RawTimedToken],
    audio_seconds: f64,
    offset_ms: i32,
) -> Vec<TimedToken> {
    let shift = f64::from(offset_ms) / 1_000.0;
    let max_t = audio_seconds.max(0.0);
    let clamp = |t: f64| (t + shift).clamp(0.0, max_t);

    // First group BPE pieces into logical words/characters.
    let mut grouped: Vec<(String, f64, f64)> = Vec::new();
    for item in raw {
        let piece = item.token.as_str();
        if piece.is_empty() {
            continue;
        }
        let has_word_boundary = piece.starts_with('▁') || piece.starts_with(' ');
        let cleaned = piece.trim_start_matches(['▁', ' ']);
        if cleaned.is_empty() {
            continue;
        }
        let t = clamp(item.timestamp);

        // Split mixed pieces if any, keeping CJK characters separate and ASCII runs together.
        let is_ascii_word = cleaned
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '\'' || c == '-');

        if !has_word_boundary
            && is_ascii_word
            && let Some(prev) = grouped.last_mut()
            && prev
                .0
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '\'' || c == '-')
        {
            prev.0.push_str(cleaned);
            prev.2 = prev.2.max(t);
            continue;
        }

        if is_ascii_word {
            grouped.push((cleaned.to_string(), t, t));
        } else {
            for ch in cleaned.chars() {
                if ch.is_whitespace() {
                    continue;
                }
                grouped.push((ch.to_string(), t, t));
            }
        }
    }

    let n = grouped.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (ref text, start, last_piece_t) = grouped[i];
        let next_start = grouped.get(i + 1).map(|g| g.1);
        let mut end = if let Some(ns) = next_start {
            if ns > last_piece_t {
                (last_piece_t + MAX_TOKEN_DURATION).min(ns)
            } else {
                (last_piece_t + DEFAULT_TOKEN_DURATION).min(max_t)
            }
        } else {
            (last_piece_t + DEFAULT_TOKEN_DURATION).min(max_t)
        };
        if end < start {
            end = start;
        }
        out.push(TimedToken {
            text: text.clone(),
            start: round_ms(start),
            end: round_ms(end),
        });
    }
    out
}

/// Align an exact reference transcript (e.g. TTS input text) onto ASR-timed tokens
/// using Levenshtein DP alignment, preserving 100% of the reference text.
pub fn align_reference_text(
    reference: &str,
    asr_tokens: &[TimedToken],
    audio_seconds: f64,
) -> Vec<TimedToken> {
    let ref_units = tokenize_reference(reference);
    if ref_units.is_empty() {
        return Vec::new();
    }
    let max_t = audio_seconds.max(0.0);

    // Filter out pure punctuation from ASR tokens when matching, keeping normalized keys.
    let asr_keys: Vec<String> = asr_tokens.iter().map(|t| normalize_unit(&t.text)).collect();
    let ref_keys: Vec<String> = ref_units.iter().map(|u| normalize_unit(u)).collect();

    // Only align non-punctuation reference indices; punctuation attaches to neighbors.
    let ref_word_indices: Vec<usize> = ref_keys
        .iter()
        .enumerate()
        .filter_map(|(i, k)| (!k.is_empty()).then_some(i))
        .collect();
    let asr_word_indices: Vec<usize> = asr_keys
        .iter()
        .enumerate()
        .filter_map(|(i, k)| (!k.is_empty()).then_some(i))
        .collect();

    let n = ref_word_indices.len();
    let m = asr_word_indices.len();

    let mut matched: Vec<Option<(f64, f64)>> = vec![None; ref_units.len()];

    if n > 0 && m > 0 {
        // Standard DP edit distance (match=0, sub=2, ins/del=1) so exact matches strongly win.
        let stride = m + 1;
        let mut dp = vec![0u32; (n + 1) * stride];
        for i in 0..=n {
            dp[i * stride] = i as u32;
        }
        for j in 0..=m {
            dp[j] = j as u32;
        }
        for i in 1..=n {
            let rk = &ref_keys[ref_word_indices[i - 1]];
            for j in 1..=m {
                let ak = &asr_keys[asr_word_indices[j - 1]];
                let cost = if rk == ak { 0 } else { 2 };
                let diag = dp[(i - 1) * stride + (j - 1)] + cost;
                let up = dp[(i - 1) * stride + j] + 1;
                let left = dp[i * stride + (j - 1)] + 1;
                dp[i * stride + j] = diag.min(up).min(left);
            }
        }

        // Backtrack to assign matched reference tokens.
        let mut i = n;
        let mut j = m;
        while i > 0 && j > 0 {
            let rk = &ref_keys[ref_word_indices[i - 1]];
            let ak = &asr_keys[asr_word_indices[j - 1]];
            let cost = if rk == ak { 0 } else { 2 };
            let cur = dp[i * stride + j];
            if cur == dp[(i - 1) * stride + (j - 1)] + cost {
                if cost == 0 {
                    let at = &asr_tokens[asr_word_indices[j - 1]];
                    matched[ref_word_indices[i - 1]] = Some((at.start, at.end));
                }
                i -= 1;
                j -= 1;
            } else if cur == dp[(i - 1) * stride + j] + 1 {
                i -= 1;
            } else {
                j -= 1;
            }
        }
    }

    // Interpolate any unmatched tokens (substitutions, rare words, punctuation) smoothly
    // between surrounding anchors (or [0, audio_seconds] if no anchors exist).
    let mut out = Vec::with_capacity(ref_units.len());
    let mut idx = 0;
    while idx < ref_units.len() {
        if let Some((s, e)) = matched[idx] {
            out.push(TimedToken {
                text: ref_units[idx].clone(),
                start: round_ms(s),
                end: round_ms(e.max(s)),
            });
            idx += 1;
            continue;
        }
        let run_start = idx;
        while idx < ref_units.len() && matched[idx].is_none() {
            idx += 1;
        }
        let run_end = idx;
        let count = run_end - run_start;

        let t0 = if run_start > 0 {
            out.last().map(|t| t.end).unwrap_or(0.0)
        } else {
            asr_tokens.first().map(|t| t.start).unwrap_or(0.0)
        };
        let t1 = if run_end < ref_units.len() {
            matched[run_end].map(|(s, _)| s).unwrap_or(max_t)
        } else {
            asr_tokens
                .last()
                .map(|t| t.end)
                .unwrap_or(max_t)
                .max(t0)
        };
        let span = (t1 - t0).max(0.0);
        for k in 0..count {
            let s = t0 + span * (k as f64) / (count as f64);
            let e = t0 + span * ((k + 1) as f64) / (count as f64);
            out.push(TimedToken {
                text: ref_units[run_start + k].clone(),
                start: round_ms(s),
                end: round_ms(e.max(s)),
            });
        }
    }
    out
}

/// Group timed word/character units into subtitle-friendly sentence/phrase segments.
pub fn build_segments(tokens: &[TimedToken]) -> Vec<TimedSegment> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut segments = Vec::new();
    let mut cur: Vec<&TimedToken> = Vec::new();

    for tok in tokens {
        if let Some(prev) = cur.last() {
            let gap = tok.start - prev.end;
            let prev_is_break = is_strong_break(&prev.text)
                || (is_soft_break(&prev.text) && cur.len() >= 10);
            if prev_is_break || gap >= SEGMENT_GAP_SECONDS || cur.len() >= MAX_SEGMENT_UNITS {
                flush_segment(&mut segments, &cur);
                cur.clear();
            }
        }
        cur.push(tok);
    }
    if !cur.is_empty() {
        flush_segment(&mut segments, &cur);
    }
    segments
}

fn flush_segment(out: &mut Vec<TimedSegment>, group: &[&TimedToken]) {
    let text = join_units(group.iter().map(|t| t.text.as_str()));
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let start = group.first().map(|t| t.start).unwrap_or(0.0);
    let end = group.last().map(|t| t.end).unwrap_or(start).max(start);
    out.push(TimedSegment {
        text: trimmed.to_string(),
        start: round_ms(start),
        end: round_ms(end),
    });
}

/// Format timed segments (or word tokens) into standard SubRip (.srt) text.
pub fn format_srt<'a>(items: impl IntoIterator<Item = (&'a str, f64, f64)>) -> String {
    let mut out = String::new();
    let mut index = 1usize;
    for (text, start, end) in items {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let end = end.max(start);
        out.push_str(&format!(
            "{index}\n{} --> {}\n{trimmed}\n\n",
            format_srt_time(start),
            format_srt_time(end)
        ));
        index += 1;
    }
    out
}

pub fn format_srt_time(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1_000.0).round() as u64;
    let ms = total_ms % 1_000;
    let total_sec = total_ms / 1_000;
    let sec = total_sec % 60;
    let min = (total_sec / 60) % 60;
    let hour = total_sec / 3_600;
    format!("{hour:02}:{min:02}:{sec:02},{ms:03}")
}

fn round_ms(seconds: f64) -> f64 {
    (seconds.max(0.0) * 1_000.0).round() / 1_000.0
}

fn tokenize_reference(text: &str) -> Vec<String> {
    let mut units = Vec::new();
    let mut ascii_buf = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' || ch == '-' {
            ascii_buf.push(ch);
        } else {
            if !ascii_buf.is_empty() {
                units.push(std::mem::take(&mut ascii_buf));
            }
            if !ch.is_whitespace() {
                units.push(ch.to_string());
            }
        }
    }
    if !ascii_buf.is_empty() {
        units.push(ascii_buf);
    }
    units
}

fn normalize_unit(unit: &str) -> String {
    unit.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn is_strong_break(s: &str) -> bool {
    matches!(s, "。" | "！" | "？" | "；" | "." | "!" | "?" | ";")
}

fn is_soft_break(s: &str) -> bool {
    matches!(s, "，" | "、" | "," | "：" | ":")
}

fn is_ascii_word_unit(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '\'' || c == '-')
}

fn join_units<'a>(units: impl Iterator<Item = &'a str>) -> String {
    let mut out = String::new();
    let mut prev_ascii = false;
    for u in units {
        let cur_ascii = is_ascii_word_unit(u);
        if !out.is_empty() && prev_ascii && cur_ascii {
            out.push(' ');
        }
        out.push_str(u);
        prev_ascii = cur_ascii;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_bpe_pieces_and_preserves_cjk_chars() {
        let raw = vec![
            RawTimedToken { token: "▁你".into(), timestamp: 0.20 },
            RawTimedToken { token: "▁好".into(), timestamp: 0.44 },
            RawTimedToken { token: "▁Py".into(), timestamp: 0.72 },
            RawTimedToken { token: "Torch".into(), timestamp: 0.88 },
            RawTimedToken { token: "▁世".into(), timestamp: 1.20 },
            RawTimedToken { token: "界".into(), timestamp: 1.40 },
        ];
        let merged = merge_raw_tokens(&raw, 2.0, 0);
        let texts: Vec<&str> = merged.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["你", "好", "PyTorch", "世", "界"]);
        assert_eq!(merged[2].start, 0.72);
        assert_eq!(merged[2].end, 1.2);
    }

    #[test]
    fn aligns_reference_text_with_substitutions_and_punctuation() {
        let asr = vec![
            TimedToken { text: "欢".into(), start: 0.10, end: 0.30 },
            TimedToken { text: "迎".into(), start: 0.30, end: 0.50 },
            TimedToken { text: "使".into(), start: 0.50, end: 0.70 },
            TimedToken { text: "用".into(), start: 0.70, end: 0.90 },
            TimedToken { text: "海".into(), start: 0.90, end: 1.10 },
            TimedToken { text: "达".into(), start: 1.10, end: 1.30 },
            TimedToken { text: "引".into(), start: 1.30, end: 1.50 },
            TimedToken { text: "擎".into(), start: 1.50, end: 1.80 },
        ];
        let aligned = align_reference_text("欢迎使用Haidass引擎！", &asr, 2.0);
        let joined = join_units(aligned.iter().map(|t| t.text.as_str()));
        assert_eq!(joined, "欢迎使用Haidass引擎！");
        assert_eq!(aligned[0].start, 0.10);
        // "Haidass" was misrecognized as "海达", interpolated cleanly between "用"(0.90) and "引"(1.30)
        assert_eq!(aligned[4].text, "Haidass");
        assert_eq!(aligned[4].start, 0.90);
        assert_eq!(aligned[4].end, 1.30);
    }

    #[test]
    fn formats_srt_timestamps_correctly() {
        assert_eq!(format_srt_time(0.0), "00:00:00,000");
        assert_eq!(format_srt_time(3661.256), "01:01:01,256");
        let srt = format_srt([("你好，世界。", 0.12, 1.48), ("Hello Rust!", 2.0, 3.25)]);
        assert!(srt.contains("1\n00:00:00,120 --> 00:00:01,480\n你好，世界。\n\n"));
        assert!(srt.contains("2\n00:00:02,000 --> 00:00:03,250\nHello Rust!\n\n"));
    }
}
