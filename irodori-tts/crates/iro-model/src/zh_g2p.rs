//! Pure-mechanical zero-NN Mandarin Chinese G2P (`C_glued` / `A_space`) for Irodori-TTS v5.
//!
//! 100% deterministic Rust port of `zh_g2p_prod.py`:
//! - Embedded canonical dictionaries (`zh_single.tsv`, `zh_phrases.tsv`, `zh_curated.tsv`, `zh_erhua.tsv`, ~467 KiB total)
//! - Optional runtime user dictionary override (`IRODORI_ZH_DICT` or `--zh-dict`, TSV `词\tpin1 yin1`)
//! - Single-pass tag-invariant pipeline (`[...]` / `<...>` tags never alter segmentation or tone sandhi)
//! - Automatic bilingual routing (`TextLang::Auto`: kana -> JP untouched, ASCII -> raw untouched, Hanzi without kana -> `C_glued` pinyin)

use anyhow::{Context, Result};
use jieba_rs::Jieba;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{OnceLock, RwLock};
use unicode_normalization::UnicodeNormalization;

const RAW_SINGLE_TSV: &str = include_str!("../data/zh_single.tsv");
const RAW_PHRASES_TSV: &str = include_str!("../data/zh_phrases.tsv");
const RAW_CURATED_TSV: &str = include_str!("../data/zh_curated.tsv");
const RAW_ERHUA_TSV: &str = include_str!("../data/zh_erhua.tsv");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TextLang {
    /// Automatic routing: kana -> keep JP; Hanzi without kana -> Mandarin `C_glued` pinyin; ASCII -> raw pass-through.
    Auto,
    /// Force Mandarin Chinese G2P (`C_glued`).
    Zh,
    /// Force Japanese (no Chinese G2P).
    Ja,
    /// Raw pass-through (no G2P).
    Raw,
}

impl Default for TextLang {
    fn default() -> Self {
        Self::Auto
    }
}

impl TextLang {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "zh" | "cn" | "mandarin" => Some(Self::Zh),
            "ja" | "jp" | "japanese" => Some(Self::Ja),
            "raw" | "none" | "off" => Some(Self::Raw),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G2pMode {
    CGlued,
    ASpace,
}

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").unwrap())
}

fn punct_multi_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"……|\.\.\.|——").unwrap())
}

fn pct_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d+(?:\.\d+)?)%").unwrap())
}

fn year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d{4})年").unwrap())
}

fn dec_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d+)\.(\d+)").unwrap())
}

fn int_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\d+").unwrap())
}

#[inline]
fn is_han(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

#[inline]
fn is_kana(c: char) -> bool {
    ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{ff65}'..='\u{ff9f}').contains(&c)
}

/// Detect effective language under `TextLang::Auto`.
pub fn detect_auto_lang(text: &str) -> TextLang {
    let stripped = tag_re().replace_all(text, "");
    let mut has_han = false;
    for ch in stripped.chars() {
        if is_kana(ch) {
            return TextLang::Ja;
        }
        if is_han(ch) {
            has_han = true;
        }
    }
    if has_han {
        TextLang::Zh
    } else {
        TextLang::Raw
    }
}

fn punct_map_single(ch: char) -> Option<&'static str> {
    match ch {
        '，' | '、' | '；' => Some(","),
        '。' => Some("."),
        '？' => Some("?"),
        '！' => Some("!"),
        '：' => Some(":"),
        '—' => Some("—"),
        '～' => Some("~"),
        '“' | '”' | '‘' | '’' | '「' | '」' | '『' | '』' | '（' | '）' | '(' | ')' | '《'
        | '》' | '【' | '】' | '"' => Some(""),
        _ => None,
    }
}

fn punct_map_str(s: &str) -> Option<&'static str> {
    match s {
        "，" | "、" | "；" => Some(","),
        "。" => Some("."),
        "？" => Some("?"),
        "！" => Some("!"),
        "：" => Some(":"),
        "……" | "..." => Some("…"),
        "——" | "—" => Some("—"),
        "～" => Some("~"),
        "“" | "”" | "‘" | "’" | "「" | "」" | "『" | "』" | "（" | "）" | "(" | ")" | "《"
        | "》" | "【" | "】" | "\"" => Some(""),
        _ => None,
    }
}

const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
const UNITS: [&str; 4] = ["", "十", "百", "千"];
const BIG_UNITS: [&str; 3] = ["", "万", "亿"];

fn digit_char(b: u8) -> char {
    DIGITS[(b - b'0') as usize]
}

fn int_to_zh(mut n: u64) -> String {
    if n == 0 {
        return "零".to_string();
    }
    if n >= 1_000_000_000_000 {
        return n
            .to_string()
            .bytes()
            .map(digit_char)
            .collect();
    }
    let mut parts: Vec<String> = Vec::new();
    let mut group_idx = 0usize;
    while n > 0 {
        let mut grp = (n % 10000) as usize;
        n /= 10000;
        if grp > 0 {
            let mut s = String::new();
            let mut zero_flag = false;
            for i in 0..4 {
                let d = grp % 10;
                grp /= 10;
                if d == 0 {
                    if !s.is_empty() && !zero_flag {
                        s = format!("零{s}");
                        zero_flag = true;
                    }
                } else {
                    s = format!("{}{}{s}", DIGITS[d], UNITS[i]);
                    zero_flag = false;
                }
            }
            if n == 0 {
                s = s.trim_start_matches('零').to_string();
            }
            if s.starts_with("一十") && n == 0 && group_idx == 0 {
                s = s.strip_prefix('一').unwrap_or(&s).to_string();
            }
            parts.push(format!("{s}{}", BIG_UNITS[group_idx]));
        } else if let Some(last) = parts.last() {
            if !last.starts_with('零') {
                parts.push("零".to_string());
            }
        }
        group_idx += 1;
    }
    parts.reverse();
    let joined = parts.concat();
    let trimmed = joined.trim_end_matches('零');
    if trimmed.is_empty() {
        "零".to_string()
    } else {
        trimmed.to_string()
    }
}

fn apply_sub_with_map<F>(
    text: &str,
    re: &Regex,
    repl_fn: F,
    orig_to_cur: &[usize],
) -> (String, Vec<usize>)
where
    F: Fn(&regex::Captures) -> String,
{
    // Map byte offsets in `text` to char offsets
    let mut byte_to_char: Vec<(usize, usize)> = Vec::new();
    for (ci, (bi, _)) in text.char_indices().enumerate() {
        byte_to_char.push((bi, ci));
    }
    let text_char_len = byte_to_char.len();
    let b2c = |b: usize| -> usize {
        if b >= text.len() {
            text_char_len
        } else {
            byte_to_char
                .binary_search_by_key(&b, |&(bi, _)| bi)
                .unwrap_or(text_char_len)
        }
    };

    let mut out = String::with_capacity(text.len());
    let mut old_to_new = vec![0usize; text_char_len + 1];
    let mut cur_out = 0usize;
    let mut last_byte = 0usize;
    let mut last_char = 0usize;

    for caps in re.captures_iter(text) {
        let m = caps.get(0).unwrap();
        let sb = m.start();
        let eb = m.end();
        let sc = b2c(sb);
        let ec = b2c(eb);

        for i in last_char..sc {
            old_to_new[i] = cur_out;
            cur_out += 1;
        }
        old_to_new[sc] = cur_out;
        out.push_str(&text[last_byte..sb]);

        let rep = repl_fn(&caps);
        let rep_chars = rep.chars().count();
        out.push_str(&rep);
        let rep_start = cur_out;
        cur_out += rep_chars;
        for i in (sc + 1)..ec {
            old_to_new[i] = rep_start;
        }
        old_to_new[ec] = cur_out;

        last_byte = eb;
        last_char = ec;
    }

    for i in last_char..text_char_len {
        old_to_new[i] = cur_out;
        cur_out += 1;
    }
    old_to_new[text_char_len] = cur_out;
    out.push_str(&text[last_byte..]);

    let new_map: Vec<usize> = orig_to_cur.iter().map(|&p| old_to_new[p]).collect();
    (out, new_map)
}

fn normalize_plain_with_map(raw_plain: &str) -> (String, Vec<usize>) {
    let raw_chars: Vec<char> = raw_plain.chars().collect();
    let mut chars_out: Vec<char> = Vec::with_capacity(raw_chars.len());
    let mut orig_to_cur = vec![0usize; raw_chars.len() + 1];

    for (idx, &ch) in raw_chars.iter().enumerate() {
        orig_to_cur[idx] = chars_out.len();
        if let Some(mapped) = punct_map_single(ch) {
            chars_out.extend(mapped.chars());
        } else {
            let nfkc_str: String = ch.nfkc().collect();
            if let Some(mapped) = punct_map_str(&nfkc_str) {
                chars_out.extend(mapped.chars());
            } else {
                chars_out.extend(nfkc_str.chars());
            }
        }
    }
    orig_to_cur[raw_chars.len()] = chars_out.len();
    let text: String = chars_out.into_iter().collect();

    let (text, orig_to_cur) = apply_sub_with_map(
        &text,
        punct_multi_re(),
        |c| punct_map_str(&c[0]).unwrap_or(&c[0]).to_string(),
        &orig_to_cur,
    );

    let (text, orig_to_cur) = apply_sub_with_map(
        &text,
        pct_re(),
        |c| {
            let num = &c[1];
            if let Some((a, b)) = num.split_once('.') {
                let a_val: u64 = a.parse().unwrap_or(0);
                let b_zh: String = b.bytes().map(digit_char).collect();
                format!("百分之{}点{b_zh}", int_to_zh(a_val))
            } else {
                let a_val: u64 = num.parse().unwrap_or(0);
                format!("百分之{}", int_to_zh(a_val))
            }
        },
        &orig_to_cur,
    );

    let (text, orig_to_cur) = apply_sub_with_map(
        &text,
        year_re(),
        |c| {
            let y: String = c[1].bytes().map(digit_char).collect();
            format!("{y} 年")
        },
        &orig_to_cur,
    );

    let (text, orig_to_cur) = apply_sub_with_map(
        &text,
        dec_re(),
        |c| {
            let a_val: u64 = c[1].parse().unwrap_or(0);
            let b_zh: String = c[2].bytes().map(digit_char).collect();
            format!("{}点{b_zh}", int_to_zh(a_val))
        },
        &orig_to_cur,
    );

    let (text, orig_to_cur) = apply_sub_with_map(
        &text,
        int_re(),
        |c| {
            let s = &c[0];
            if s.len() >= 9 || (s.len() > 1 && s.starts_with('0')) {
                s.bytes().map(digit_char).collect()
            } else {
                int_to_zh(s.parse().unwrap_or(0))
            }
        },
        &orig_to_cur,
    );

    (text, orig_to_cur)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitKind {
    Han,
    Punct,
    Latin,
}

#[derive(Debug, Clone)]
struct WordUnit {
    kind: UnitKind,
    text: String,
    pos: String,
    start: usize,
    end: usize,
    syls: Vec<String>,
    char_spans: Vec<(usize, usize)>,
    locked_tones: Vec<bool>,
}

fn split_tone(syl: &str) -> (&str, u8) {
    let bytes = syl.as_bytes();
    if let Some(&last) = bytes.last() {
        if (b'1'..=b'5').contains(&last) {
            return (&syl[..syl.len() - 1], last - b'0');
        }
    }
    (syl, 5)
}

fn clean_syl(s: &str) -> String {
    let mut out = s
        .trim()
        .to_ascii_lowercase()
        .replace('ü', "v")
        .replace("u:", "v");
    if out.is_empty() {
        return out;
    }
    if !matches!(out.as_bytes().last(), Some(b'1'..=b'5')) {
        out.push('5');
    }
    out
}

fn particle_tone5(w: &str) -> Option<&'static str> {
    match w {
        "的" => Some("de5"),
        "了" => Some("le5"),
        "呢" => Some("ne5"),
        "吗" => Some("ma5"),
        "吧" => Some("ba5"),
        "啊" => Some("a5"),
        "呀" => Some("ya5"),
        "哇" => Some("wa5"),
        "啦" => Some("la5"),
        "嘛" => Some("ma5"),
        "呐" => Some("na5"),
        "咯" => Some("lo5"),
        "呗" => Some("bei5"),
        "哟" => Some("yo5"),
        "喽" => Some("lou5"),
        "么" => Some("me5"),
        "们" => Some("men5"),
        _ => None,
    }
}

fn is_de_particle_prev_pos(pos: &str) -> bool {
    matches!(pos, "v" | "a" | "ad" | "an" | "vd" | "vn" | "i" | "l" | "z" | "ag")
}

fn is_di_adverbial_next_pos(pos: &str) -> bool {
    matches!(pos, "v" | "vn" | "vd" | "a" | "ad" | "d" | "p")
}

fn is_measure_zhi_prev_char(c: char) -> bool {
    matches!(
        c,
        '一' | '两'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '几'
            | '每'
            | '这'
            | '那'
            | '哪'
            | '另'
            | '半'
            | '整'
            | '单'
            | '双'
            | '独'
            | '孤'
    )
}

fn is_modal_dei_prev(w: &str) -> bool {
    matches!(
        w,
        "我" | "你"
            | "他"
            | "她"
            | "它"
            | "咱们"
            | "我们"
            | "你们"
            | "他们"
            | "她们"
            | "大家"
            | "谁"
            | "这"
            | "那"
            | "今天"
            | "明天"
            | "现在"
            | "回头"
            | "待会"
            | "待会儿"
            | "顺路"
            | "一会儿"
            | "先"
            | "迟早"
            | "大概"
            | "可能"
            | "应该"
            | "还是"
            | "本来"
            | "反正"
            | "不过"
            | "但是"
            | "可是"
            | "所以"
            | "而且"
            | "以后"
            | "之后"
            | "马上"
            | "立刻"
            | "赶紧"
    )
}

fn is_modal_dei_next_pos(pos: &str) -> bool {
    matches!(pos, "v" | "p" | "d" | "a")
}

fn is_ordinal_yi_word(w: &str) -> bool {
    matches!(
        w,
        "唯一"
            | "统一"
            | "之一"
            | "第一"
            | "单一"
            | "专一"
            | "万一"
            | "初一"
            | "周一"
            | "星期一"
            | "礼拜一"
            | "一月"
            | "一号"
            | "一楼"
            | "一一"
    )
}

fn ends_with_any(s: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|suf| s.ends_with(suf))
}

fn starts_with_any(s: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|pre| s.starts_with(pre))
}

pub struct ZhG2p {
    jieba: Jieba,
    single: HashMap<char, String>,
    phrases: HashMap<String, Vec<String>>,
    curated: HashMap<String, Vec<String>>,
    erhua: HashMap<String, Vec<String>>,
    user_dict: HashMap<String, Vec<String>>,
    max_phrase_len: usize,
}

impl ZhG2p {
    pub fn new() -> Self {
        let mut single = HashMap::with_capacity(21_000);
        for line in RAW_SINGLE_TSV.lines() {
            if let Some((k, v)) = line.split_once('\t') {
                if let Some(ch) = k.chars().next() {
                    single.insert(ch, v.to_string());
                }
            }
        }

        let mut phrases = HashMap::with_capacity(10_000);
        let mut max_phrase_len = 2usize;
        for line in RAW_PHRASES_TSV.lines() {
            if let Some((k, v)) = line.split_once('\t') {
                let syls: Vec<String> = v.split_whitespace().map(|s| s.to_string()).collect();
                let clen = k.chars().count();
                if clen > max_phrase_len {
                    max_phrase_len = clen;
                }
                phrases.insert(k.to_string(), syls);
            }
        }

        let mut curated = HashMap::with_capacity(640);
        for line in RAW_CURATED_TSV.lines() {
            if let Some((k, v)) = line.split_once('\t') {
                let syls: Vec<String> = v.split_whitespace().map(|s| s.to_string()).collect();
                curated.insert(k.to_string(), syls);
            }
        }

        let mut erhua = HashMap::with_capacity(100);
        for line in RAW_ERHUA_TSV.lines() {
            if let Some((k, v)) = line.split_once('\t') {
                let syls: Vec<String> = v.split_whitespace().map(|s| s.to_string()).collect();
                erhua.insert(k.to_string(), syls);
            }
        }

        let mut jieba = Jieba::new();
        for w in curated.keys().chain(erhua.keys()) {
            jieba.add_word(w, Some(100_000), None);
        }

        let mut me = Self {
            jieba,
            single,
            phrases,
            curated,
            erhua,
            user_dict: HashMap::new(),
            max_phrase_len,
        };

        if let Ok(path) = std::env::var("IRODORI_ZH_DICT") {
            let p = Path::new(&path);
            if p.is_file() {
                let _ = me.load_user_dict_file(p);
            }
        }

        me
    }

    /// Load a hot-override user pronunciation dictionary (UTF-8 TSV: `词组\tpin1 yin1`).
    pub fn load_user_dict_file(&mut self, path: &Path) -> Result<usize> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read zh user dict {}", path.display()))?;
        let mut added = 0usize;
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((w, py)) = line.split_once('\t') {
                let w = w.trim();
                let syls: Vec<String> = py
                    .split_whitespace()
                    .map(clean_syl)
                    .filter(|s| !s.is_empty())
                    .collect();
                if !w.is_empty() && !syls.is_empty() {
                    self.jieba.add_word(w, Some(200_000), None);
                    self.user_dict.insert(w.to_string(), syls);
                    added += 1;
                }
            }
        }
        Ok(added)
    }

    /// Forward-maximum-matching lookup mirroring `pypinyin.lazy_pinyin(word, TONE3, neutral_tone_with_five=True)`.
    fn pypinyin_word(&self, word: &str) -> Vec<String> {
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            let max_end = (i + self.max_phrase_len).min(n);
            let mut matched = false;
            if max_end - i >= 2 {
                for end in (i + 2..=max_end).rev() {
                    let sub: String = chars[i..end].iter().collect();
                    if let Some(syls) = self.phrases.get(&sub) {
                        out.extend(syls.iter().cloned());
                        i = end;
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                let ch = chars[i];
                if let Some(s) = self.single.get(&ch) {
                    out.push(s.clone());
                } else {
                    out.push("a5".to_string());
                }
                i += 1;
            }
        }
        out
    }

    fn apply_intra_word_sandhi(unit: &mut WordUnit) {
        if unit.kind != UnitKind::Han || unit.syls.is_empty() {
            return;
        }
        if unit.locked_tones.iter().all(|&l| l) {
            return;
        }
        let chars: Vec<char> = unit.text.chars().collect();
        let n = unit.syls.len();
        if chars.len() != n {
            return;
        }

        let mut bases: Vec<String> = Vec::with_capacity(n);
        let mut tones: Vec<u8> = Vec::with_capacity(n);
        for s in &unit.syls {
            let (b, t) = split_tone(s);
            bases.push(b.to_string());
            tones.push(t);
        }

        // 1. 不 (bu4)
        for i in 0..n {
            if chars[i] == '不' && bases[i] == "bu" && !unit.locked_tones[i] {
                if i > 0 && i + 1 < n && chars[i - 1] == chars[i + 1] {
                    tones[i] = 5;
                } else if i + 1 < n && tones[i + 1] == 4 {
                    tones[i] = 2;
                }
            }
        }

        // 2. 一 (yi1)
        let ordinal_word = unit.text.contains('第')
            || is_ordinal_yi_word(&unit.text)
            || (chars[0] == '初' && n == 2);
        for i in 0..n {
            if chars[i] == '一' && bases[i] == "yi" && !ordinal_word && !unit.locked_tones[i] {
                if i > 0 && i + 1 < n && chars[i - 1] == chars[i + 1] {
                    tones[i] = 5;
                } else if i + 1 < n
                    && !matches!(
                        chars[i + 1],
                        '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '零' | '百' | '千' | '万' | '亿'
                    )
                {
                    if tones[i + 1] == 4 {
                        tones[i] = 2;
                    } else if matches!(tones[i + 1], 1 | 2 | 3) {
                        tones[i] = 4;
                    }
                }
            }
        }

        // 3. Tone-3 sandhi within word
        if n == 2 && tones[0] == 3 && tones[1] == 3 && !unit.locked_tones[0] {
            tones[0] = 2;
        } else if n == 3 && tones == [3, 3, 3] {
            if !unit.locked_tones[0] {
                tones[0] = 2;
            }
            if !unit.locked_tones[1] {
                tones[1] = 2;
            }
        } else {
            for i in 0..(n.saturating_sub(1)) {
                if tones[i] == 3 && tones[i + 1] == 3 && !unit.locked_tones[i] {
                    tones[i] = 2;
                }
            }
        }

        unit.syls = bases
            .into_iter()
            .zip(tones)
            .map(|(b, t)| format!("{b}{t}"))
            .collect();
    }

    fn segment_and_g2p(&self, norm_text: &str) -> Vec<WordUnit> {
        let tagged = self.jieba.tag(norm_text, false);
        let mut units: Vec<WordUnit> = Vec::with_capacity(tagged.len());
        let mut cursor = 0usize;

        for t in tagged {
            let w = t.word;
            let flag = t.tag;
            let w_chars: Vec<char> = w.chars().collect();
            let s = cursor;
            let e = cursor + w_chars.len();
            cursor = e;

            if w.trim().is_empty() {
                continue;
            }
            let lead = w_chars.iter().take_while(|c| c.is_whitespace()).count();
            let trail = w_chars
                .iter()
                .rev()
                .take_while(|c| c.is_whitespace())
                .count();
            let ws_chars = &w_chars[lead..(w_chars.len() - trail)];
            let ws: String = ws_chars.iter().collect();
            let us = s + lead;
            let ue = e - trail;

            if ws_chars.iter().all(|&c| is_han(c)) {
                if let Some(syls) = self.user_dict.get(&ws) {
                    let spans = if syls.len() == ws_chars.len() {
                        (0..syls.len()).map(|i| (us + i, us + i + 1)).collect()
                    } else {
                        let mut sp: Vec<(usize, usize)> = (0..syls.len().saturating_sub(1))
                            .map(|i| (us + i, us + i + 1))
                            .collect();
                        if !syls.is_empty() {
                            sp.push((us + syls.len() - 1, ue));
                        }
                        sp
                    };
                    let n = syls.len();
                    units.push(WordUnit {
                        kind: UnitKind::Han,
                        text: ws,
                        pos: flag.to_string(),
                        start: us,
                        end: ue,
                        syls: syls.clone(),
                        char_spans: spans,
                        locked_tones: vec![true; n],
                    });
                } else if let Some(syls) = self.erhua.get(&ws) {
                    let mut spans: Vec<(usize, usize)> = (0..syls.len().saturating_sub(1))
                        .map(|i| (us + i, us + i + 1))
                        .collect();
                    spans.push((us + syls.len() - 1, ue));
                    let n = syls.len();
                    units.push(WordUnit {
                        kind: UnitKind::Han,
                        text: ws,
                        pos: flag.to_string(),
                        start: us,
                        end: ue,
                        syls: syls.clone(),
                        char_spans: spans,
                        locked_tones: vec![true; n],
                    });
                } else if let Some(syls) = self.curated.get(&ws) {
                    let spans = (0..ws_chars.len()).map(|i| (us + i, us + i + 1)).collect();
                    let n = syls.len();
                    units.push(WordUnit {
                        kind: UnitKind::Han,
                        text: ws,
                        pos: flag.to_string(),
                        start: us,
                        end: ue,
                        syls: syls.clone(),
                        char_spans: spans,
                        locked_tones: vec![true; n],
                    });
                } else {
                    let mut py = self.pypinyin_word(&ws);
                    let spans = (0..ws_chars.len()).map(|i| (us + i, us + i + 1)).collect();
                    let mut locked = vec![false; ws_chars.len()];
                    if ws_chars.len() == 1 {
                        if let Some(p5) = particle_tone5(&ws) {
                            py = vec![p5.to_string()];
                            locked = vec![true];
                        }
                    }
                    units.push(WordUnit {
                        kind: UnitKind::Han,
                        text: ws,
                        pos: flag.to_string(),
                        start: us,
                        end: ue,
                        syls: py,
                        char_spans: spans,
                        locked_tones: locked,
                    });
                }
            } else {
                let mut buf_chars: Vec<(char, usize)> = Vec::new();
                let flush_han = |buf: &mut Vec<(char, usize)>, units: &mut Vec<WordUnit>| {
                    if buf.is_empty() {
                        return;
                    }
                    let hw: String = buf.iter().map(|&(c, _)| c).collect();
                    let hs = buf[0].1;
                    let he = buf.last().unwrap().1 + 1;
                    let hlen = buf.len();
                    let (mut py, mut locked) = if let Some(syls) = self.user_dict.get(&hw) {
                        (syls.clone(), vec![true; syls.len()])
                    } else if let Some(syls) = self.curated.get(&hw) {
                        (syls.clone(), vec![true; syls.len()])
                    } else {
                        (self.pypinyin_word(&hw), vec![false; hlen])
                    };
                    if hlen == 1 {
                        if let Some(p5) = particle_tone5(&hw) {
                            py = vec![p5.to_string()];
                            locked = vec![true];
                        }
                    }
                    let spans = (0..py.len()).map(|i| (hs + i, hs + i + 1)).collect();
                    units.push(WordUnit {
                        kind: UnitKind::Han,
                        text: hw,
                        pos: "x".to_string(),
                        start: hs,
                        end: he,
                        syls: py,
                        char_spans: spans,
                        locked_tones: locked,
                    });
                    buf.clear();
                };

                for (idx, &ch) in ws_chars.iter().enumerate() {
                    let cpos = us + idx;
                    if is_han(ch) {
                        buf_chars.push((ch, cpos));
                    } else {
                        flush_han(&mut buf_chars, &mut units);
                        if matches!(ch, ',' | '.' | '?' | '!' | ':' | '…' | '—' | '~') {
                            units.push(WordUnit {
                                kind: UnitKind::Punct,
                                text: ch.to_string(),
                                pos: "x".to_string(),
                                start: cpos,
                                end: cpos + 1,
                                syls: vec![ch.to_string()],
                                char_spans: vec![(cpos, cpos + 1)],
                                locked_tones: vec![true],
                            });
                        } else if ch.is_ascii_alphanumeric() {
                            let lc = ch.to_ascii_lowercase().to_string();
                            units.push(WordUnit {
                                kind: UnitKind::Latin,
                                text: lc.clone(),
                                pos: "eng".to_string(),
                                start: cpos,
                                end: cpos + 1,
                                syls: vec![lc],
                                char_spans: vec![(cpos, cpos + 1)],
                                locked_tones: vec![true],
                            });
                        }
                    }
                }
                flush_han(&mut buf_chars, &mut units);
            }
        }

        // 4. Contextual & syntactic polyphone disambiguation
        let n_units = units.len();
        for i in 0..n_units {
            if units[i].kind != UnitKind::Han {
                continue;
            }
            let prev_han = if i > 0 && units[i - 1].kind == UnitKind::Han {
                Some((units[i - 1].text.clone(), units[i - 1].pos.clone()))
            } else {
                None
            };
            let next_han = if i + 1 < n_units && units[i + 1].kind == UnitKind::Han {
                Some((units[i + 1].text.clone(), units[i + 1].pos.clone()))
            } else {
                None
            };

            let u_text = units[i].text.clone();
            let u_pos = units[i].pos.clone();

            match u_text.as_str() {
                "得" => {
                    if let Some((ref pt, ref pp)) = prev_han {
                        if is_modal_dei_prev(pt) || matches!(pp.as_str(), "r" | "d" | "c" | "t") {
                            if let Some((ref nt, ref np)) = next_han {
                                if is_modal_dei_next_pos(np)
                                    || matches!(
                                        nt.as_str(),
                                        "先" | "把" | "给" | "让" | "去" | "走" | "回" | "做" | "看" | "等" | "说" | "问" | "找"
                                    )
                                {
                                    units[i].syls = vec!["dei3".to_string()];
                                    units[i].locked_tones = vec![true];
                                }
                            }
                        } else if is_de_particle_prev_pos(pp)
                            || ends_with_any(
                                pt,
                                &[
                                    "开心", "高兴", "难过", "害怕", "紧张", "激动", "委屈", "快", "慢",
                                    "好", "远", "久", "痛", "累", "急", "气", "笑", "哭", "唱", "跳",
                                    "说", "做", "看", "写", "跑", "走", "开", "吹", "听", "飞", "长",
                                ],
                            )
                        {
                            units[i].syls = vec!["de5".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    } else if let Some((_, ref np)) = next_han {
                        if is_modal_dei_next_pos(np) {
                            units[i].syls = vec!["dei3".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    }
                }
                "地" => {
                    if let Some((_, ref np)) = next_han {
                        if is_di_adverbial_next_pos(np) || u_pos == "uv" {
                            units[i].syls = vec!["de5".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    }
                }
                "只" => {
                    if let Some((ref pt, _)) = prev_han {
                        if pt.chars().last().is_some_and(is_measure_zhi_prev_char) {
                            units[i].syls = vec!["zhi1".to_string()];
                            units[i].locked_tones = vec![true];
                        } else if let Some((_, ref np)) = next_han {
                            if matches!(np.as_str(), "v" | "d" | "a" | "p" | "c") {
                                units[i].syls = vec!["zhi3".to_string()];
                                units[i].locked_tones = vec![true];
                            }
                        }
                    } else if let Some((_, ref np)) = next_han {
                        if matches!(np.as_str(), "v" | "d" | "a" | "p" | "c") {
                            units[i].syls = vec!["zhi3".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    }
                }
                "着" => {
                    if let Some((_, ref pp)) = prev_han {
                        if matches!(pp.as_str(), "v" | "vn" | "vd") {
                            units[i].syls = vec!["zhe5".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    }
                }
                "还" => {
                    if let Some((ref nt, _)) = next_han {
                        if matches!(
                            nt.as_str(),
                            "给" | "钱" | "债" | "书" | "手" | "击" | "嘴" | "价" | "礼" | "愿"
                        ) {
                            units[i].syls = vec!["huan2".to_string()];
                        } else {
                            units[i].syls = vec!["hai2".to_string()];
                        }
                    } else {
                        units[i].syls = vec!["hai2".to_string()];
                    }
                    units[i].locked_tones = vec![true];
                }
                "长" => {
                    if let Some((ref pt, _)) = prev_han {
                        if matches!(
                            pt.as_str(),
                            "很" | "太" | "真" | "好" | "多" | "挺" | "蛮" | "更" | "最" | "这么"
                                | "那么"
                                | "非常"
                                | "特别"
                                | "相当"
                        ) {
                            units[i].syls = vec!["chang2".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    }
                }
                "数" => {
                    if let Some((ref nt, _)) = next_han {
                        if matches!(
                            nt.as_str(),
                            "了" | "过" | "着" | "完" | "清" | "一" | "起来" | "下去" | "出来"
                                | "过来"
                                | "过去"
                                | "不清"
                                | "得清"
                                | "不完"
                                | "不过来"
                        ) || starts_with_any(nt, &["起来", "不清", "得清", "不完", "一数"])
                        {
                            units[i].syls = vec!["shu3".to_string()];
                            units[i].locked_tones = vec![false];
                        }
                    }
                }
                "调" => {
                    let hit_next = next_han.as_ref().is_some_and(|(nt, _)| {
                        matches!(
                            nt.as_str(),
                            "得" | "高" | "低" | "大" | "小" | "好" | "快" | "慢" | "亮" | "暗"
                                | "成"
                                | "到"
                                | "了"
                                | "过"
                                | "着"
                                | "一下"
                                | "一调"
                                | "回来"
                                | "回去"
                                | "过去"
                                | "过来"
                        ) || starts_with_any(
                            nt,
                            &["得", "高", "低", "大", "小", "好", "快", "慢", "亮", "暗", "一下"],
                        )
                    });
                    let hit_prev = prev_han.as_ref().is_some_and(|(pt, _)| {
                        ends_with_any(
                            pt,
                            &[
                                "温度", "音量", "亮度", "速度", "高度", "角度", "频率", "参数",
                                "声音", "空调",
                            ],
                        )
                    });
                    if hit_next || hit_prev {
                        units[i].syls = vec!["tiao2".to_string()];
                        units[i].locked_tones = vec![true];
                    }
                }
                "待" => {
                    if let Some((ref nt, _)) = next_han {
                        if matches!(
                            nt.as_str(),
                            "着" | "在" | "了" | "过" | "久" | "不住" | "不下去" | "一会"
                                | "一会儿"
                                | "会儿"
                                | "会"
                        ) || starts_with_any(nt, &["着", "在", "一会", "会儿", "不住"])
                        {
                            units[i].syls = vec!["dai1".to_string()];
                            units[i].locked_tones = vec![true];
                        }
                    }
                }
                _ => {}
            }

            // (g) Reduplicated verb/adj across split tokens
            if units[i].text.chars().count() == 1
                && matches!(units[i].pos.as_str(), "v" | "a")
                && !units[i].locked_tones.first().copied().unwrap_or(true)
            {
                if let Some((ref pt, _)) = prev_han {
                    if pt == &units[i].text {
                        let b = split_tone(&units[i].syls[0]).0.to_string();
                        units[i].syls = vec![format!("{b}5")];
                        units[i].locked_tones = vec![true];
                    }
                }
            }
        }

        // 5. Intra-word sandhi
        for u in &mut units {
            Self::apply_intra_word_sandhi(u);
        }

        // 6. Cross-word sandhi
        for i in 0..units.len() {
            if units[i].kind != UnitKind::Han || units[i].syls.is_empty() {
                continue;
            }
            let prev_is_han = i > 0 && units[i - 1].kind == UnitKind::Han;
            let next_is_han = i + 1 < units.len() && units[i + 1].kind == UnitKind::Han;

            // A 一/不 A across split words
            if prev_is_han
                && next_is_han
                && units[i].text.chars().count() == 1
                && matches!(units[i].text.as_str(), "一" | "不")
            {
                let p_last = units[i - 1].text.chars().last();
                let n_first = units[i + 1].text.chars().next();
                if p_last.is_some() && p_last == n_first {
                    let b = split_tone(&units[i].syls[0]).0.to_string();
                    units[i].syls[0] = format!("{b}5");
                    continue;
                }
            }

            // Cross-word 第 + 一...
            if prev_is_han && units[i - 1].text.ends_with('第') && units[i].text.starts_with('一')
            {
                units[i].syls[0] = "yi1".to_string();
                continue;
            }

            if next_is_han && !units[i + 1].syls.is_empty() {
                let last_idx = units[i].syls.len() - 1;
                let (b1_str, tn1) = split_tone(&units[i].syls[last_idx]);
                let b1 = b1_str.to_string();
                let (_, tn2) = split_tone(&units[i + 1].syls[0]);
                let locked_last = units[i].locked_tones[last_idx];
                let u_clen = units[i].text.chars().count();
                let n_first = units[i + 1].text.chars().next().unwrap_or(' ');

                if u_clen == 1 && units[i].text == "不" && b1 == "bu" && tn1 == 4 && tn2 == 4 && !locked_last {
                    units[i].syls[last_idx] = "bu2".to_string();
                } else if u_clen == 1
                    && units[i].text == "一"
                    && b1 == "yi"
                    && tn1 == 1
                    && !locked_last
                    && !(prev_is_han
                        && ends_with_any(
                            &units[i - 1].text,
                            &[
                                "第", "初", "周", "星期", "礼拜", "十", "二", "三", "四", "五",
                                "六", "七", "八", "九", "零",
                            ],
                        ))
                    && !matches!(
                        n_first,
                        '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '零' | '月' | '日' | '号' | '楼' | '年' | '级' | '班'
                    )
                {
                    if tn2 == 4 {
                        units[i].syls[last_idx] = "yi2".to_string();
                    } else if matches!(tn2, 1 | 2 | 3) {
                        units[i].syls[last_idx] = "yi4".to_string();
                    }
                } else if tn1 == 3 && tn2 == 3 && !locked_last {
                    if units[i].syls.len() == 1 || units[i + 1].syls.len() == 1 {
                        units[i].syls[last_idx] = format!("{b1}2");
                    }
                }
            }
        }

        // Fix pronoun + (adv 3->2) + (adj/verb 3): 我(3) 很(2) 好(3)
        if units.len() >= 3 {
            for i in 0..(units.len() - 2) {
                if units[i].kind == UnitKind::Han
                    && units[i + 1].kind == UnitKind::Han
                    && units[i + 2].kind == UnitKind::Han
                    && units[i].syls.len() == 1
                    && units[i + 1].syls.len() == 1
                    && units[i + 2].syls.len() == 1
                {
                    let (b0_s, t0) = split_tone(&units[i].syls[0]);
                    let b0 = b0_s.to_string();
                    let (_, t1) = split_tone(&units[i + 1].syls[0]);
                    let (_, t2) = split_tone(&units[i + 2].syls[0]);
                    if matches!(units[i].text.as_str(), "我" | "你")
                        && t0 == 2
                        && t1 == 2
                        && t2 == 3
                        && !units[i].locked_tones[0]
                    {
                        units[i].syls[0] = format!("{b0}3");
                    }
                }
            }
        }

        units
    }

    /// Convert Mandarin text (with optional `[...]` / `<...>` tags) to canonical V5 pinyin.
    pub fn convert(&self, text: &str, mode: G2pMode) -> String {
        // Step 1: Parse tags and build stripped plain text + char-offset anchors
        let mut raw_plain = String::with_capacity(text.len());
        let mut anchors: Vec<(usize, String)> = Vec::new();
        let mut cur_plain_chars = 0usize;
        let mut last = 0usize;

        for m in tag_re().find_iter(text) {
            if m.start() > last {
                let seg = &text[last..m.start()];
                raw_plain.push_str(seg);
                cur_plain_chars += seg.chars().count();
            }
            anchors.push((cur_plain_chars, m.as_str().to_string()));
            last = m.end();
        }
        if last < text.len() {
            raw_plain.push_str(&text[last..]);
        }

        if raw_plain.trim().is_empty() {
            return anchors.into_iter().map(|(_, t)| t).collect();
        }

        // Step 2: Normalize full stripped text once + map anchors
        let (norm_text, orig_to_norm) = normalize_plain_with_map(&raw_plain);
        let norm_anchors: Vec<(usize, String)> = anchors
            .into_iter()
            .map(|(pos, tag)| (orig_to_norm[pos], tag))
            .collect();

        // Step 3: Segment + G2P ONCE on full normalized text
        let units = self.segment_and_g2p(&norm_text);

        // Step 4: Build flat token stream: (tok_str, span_start, span_end, sp_before)
        let mut items: Vec<(String, usize, usize, bool)> = Vec::with_capacity(units.len() * 2);
        for u in units {
            match u.kind {
                UnitKind::Punct => {
                    let p = &u.syls[0];
                    if let Some(prev) = items.last() {
                        if let Some(prev_last) = prev.0.chars().last() {
                            if matches!(prev_last, ',' | '.' | '?' | '!' | ':' | '…' | '—')
                                && matches!(p.as_str(), "," | "." | ":")
                            {
                                continue;
                            }
                        }
                    }
                    items.push((p.clone(), u.start, u.end, false));
                }
                UnitKind::Latin => {
                    let glue = items.last().is_some_and(|prev| {
                        prev.0.is_ascii()
                            && prev.0.bytes().all(|b| b.is_ascii_alphanumeric())
                            && !prev
                                .0
                                .as_bytes()
                                .last()
                                .is_some_and(|b| b.is_ascii_digit())
                    });
                    if glue {
                        let prev = items.last_mut().unwrap();
                        prev.0.push_str(&u.syls[0]);
                        prev.2 = u.end;
                    } else {
                        let sp = !items.is_empty();
                        items.push((u.syls[0].clone(), u.start, u.end, sp));
                    }
                }
                UnitKind::Han => {
                    for (k, (syl, &(cs, ce))) in u.syls.iter().zip(u.char_spans.iter()).enumerate() {
                        let sp = match mode {
                            G2pMode::CGlued => k == 0 && !items.is_empty(),
                            G2pMode::ASpace => !items.is_empty(),
                        };
                        items.push((syl.clone(), cs, ce, sp));
                    }
                }
            }
        }

        // Step 5: Map each tag anchor to an item slot
        let mut before_item: HashMap<usize, Vec<String>> = HashMap::new();
        let mut after_item: HashMap<usize, Vec<String>> = HashMap::new();
        let mut trailing_tags: Vec<String> = Vec::new();

        let find_slot = |npos: usize| -> usize {
            for (idx, &(_, cs, ce, _)) in items.iter().enumerate() {
                if npos <= cs {
                    return idx;
                }
                if cs < npos && npos < ce {
                    return if (npos - cs) < (ce - npos) { idx } else { idx + 1 };
                }
            }
            items.len()
        };

        for (npos, tag) in norm_anchors {
            let slot = find_slot(npos);
            let is_close = tag.starts_with("</");
            if is_close {
                if slot > 0 {
                    after_item.entry(slot - 1).or_default().push(tag);
                } else {
                    before_item.entry(0).or_default().push(tag);
                }
            } else if slot < items.len() {
                before_item.entry(slot).or_default().push(tag);
            } else {
                trailing_tags.push(tag);
            }
        }

        // Step 6: Emit final string
        let mut out_buf = String::with_capacity(text.len() * 2);
        for (idx, (tok_str, _, _, sp_before)) in items.iter().enumerate() {
            if *sp_before {
                out_buf.push(' ');
            }
            if let Some(tags) = before_item.get(&idx) {
                for t in tags {
                    out_buf.push_str(t);
                }
            }
            out_buf.push_str(tok_str);
            if let Some(tags) = after_item.get(&idx) {
                for t in tags {
                    out_buf.push_str(t);
                }
            }
        }
        for t in trailing_tags {
            out_buf.push_str(&t);
        }
        out_buf
    }

    pub fn prepare(&self, text: &str, lang: TextLang, mode: G2pMode) -> String {
        let eff = match lang {
            TextLang::Auto => detect_auto_lang(text),
            other => other,
        };
        match eff {
            TextLang::Zh => self.convert(text, mode),
            TextLang::Ja | TextLang::Raw | TextLang::Auto => text.to_string(),
        }
    }
}

static GLOBAL_G2P: OnceLock<RwLock<ZhG2p>> = OnceLock::new();

fn global_lock() -> &'static RwLock<ZhG2p> {
    GLOBAL_G2P.get_or_init(|| RwLock::new(ZhG2p::new()))
}

/// Eagerly initialize the global G2P dictionary (so first synthesis pays 0 cold-init latency).
pub fn init_zh_g2p() {
    let _ = global_lock();
}

/// Load a custom user dictionary file into the global G2P engine (hot-override for character names/polyphones).
pub fn load_zh_user_dict(path: &Path) -> Result<usize> {
    let mut guard = global_lock()
        .write()
        .map_err(|_| anyhow::anyhow!("zh_g2p lock poisoned"))?;
    guard.load_user_dict_file(path)
}

/// Convert Mandarin Chinese text directly using the global pure-mechanical G2P engine.
pub fn zh_to_pinyin(text: &str, mode: G2pMode) -> String {
    let guard = global_lock().read().expect("zh_g2p lock poisoned");
    guard.convert(text, mode)
}

/// Bilingual front-end entry: routes `Auto`/`Zh`/`Ja`/`Raw` cleanly with zero neural overhead.
pub fn prepare_transcript_text(text: &str, lang: TextLang) -> String {
    let eff = match lang {
        TextLang::Auto => detect_auto_lang(text),
        other => other,
    };
    match eff {
        TextLang::Zh => zh_to_pinyin(text, G2pMode::CGlued),
        TextLang::Ja | TextLang::Raw | TextLang::Auto => text.to_string(),
    }
}

#[allow(dead_code)]
fn _unused_hashset_guard(_: HashSet<()>) {}
