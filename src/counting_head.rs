//! Pure-Rust port of Haidass-Image-Instruct 0.2.0 `counting_head/`
//! (`count_vocab.py`, `count_parser.py`, `count_n_rank.py`, `sampling.py`)
//! plus a zero-dependency uncompressed `.npz`/`.npy` reader for `haidass-convert`.

use crate::format::{HimgFile, StreamingHimgWriter};
use anyhow::{Context, Result, bail};
use half::f16;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

pub const PREFIX_STEPS: usize = 5;
pub const NUM_CANDIDATES: usize = 8;
const HIDDEN_DIM: usize = 64;
const NUM_CLASSES: usize = 8;

/// COCO 80 canonical classes and aliases matching `counting_head/count_vocab.py`.
const CANONICAL_AND_ALIASES: &[(&str, &[&str])] = &[
    ("airplane", &["plane", "planes", "aeroplane", "aeroplanes"]),
    ("apple", &[]),
    ("backpack", &[]),
    ("banana", &["plantain"]),
    ("baseball bat", &[]),
    ("baseball glove", &["baseball mitt"]),
    ("bear", &[]),
    ("bed", &[]),
    ("bench", &["park bench"]),
    ("bicycle", &["bike", "bikes", "bicycles"]),
    ("bird", &[]),
    ("boat", &["sailboat", "yacht", "motorboat"]),
    ("book", &["paperback", "hardback"]),
    ("bottle", &[]),
    ("bowl", &[]),
    ("broccoli", &[]),
    ("bus", &["city bus", "motor coach"]),
    ("cake", &[]),
    ("car", &["automobile", "sedan", "passenger car"]),
    ("carrot", &[]),
    ("cat", &["kitten", "feline"]),
    (
        "cell phone",
        &[
            "phone",
            "phones",
            "mobile phone",
            "mobile phones",
            "cellphones",
            "cellphone",
            "smartphone",
            "mobile",
            "cellular phone",
        ],
    ),
    ("chair", &[]),
    ("clock", &["wall clock", "analog clock", "digital clock", "timepiece"]),
    ("computer keyboard", &["keyboard", "keyboards", "computer keyboards"]),
    ("computer mouse", &["mouse", "mice", "computer mice"]),
    ("couch", &["sofa", "sofas", "couches"]),
    ("cow", &["cattle", "calf"]),
    ("cup", &[]),
    ("dining table", &["dinner table", "dinner tables", "dining tables"]),
    ("dog", &["puppy", "canine"]),
    ("donut", &["doughnut", "doughnuts", "donuts"]),
    ("elephant", &["pachyderm"]),
    ("fire hydrant", &["hydrant", "fire plug"]),
    ("fork", &[]),
    ("frisbee", &[]),
    ("giraffe", &[]),
    (
        "hair drier",
        &["hair dryer", "hair dryers", "hairdryers", "hairdryer", "blow dryer", "blowdryer"],
    ),
    ("handbag", &["purse", "hand bag"]),
    ("horse", &["pony", "stallion", "mare"]),
    ("hot dog", &["hotdog"]),
    ("kite", &[]),
    ("knife", &[]),
    ("laptop", &["notebook computer", "laptop computer"]),
    ("microwave", &[]),
    ("motorcycle", &["motorbike", "motorbikes", "motorcycles"]),
    ("orange", &["mandarin", "tangerine"]),
    ("oven", &[]),
    ("parking meter", &[]),
    ("person", &["people", "persons", "man", "men", "woman", "women"]),
    ("pizza", &[]),
    ("potted plant", &["pot plant", "pot plants", "potted plants", "houseplant", "potted houseplant"]),
    ("refrigerator", &["fridge"]),
    ("sandwich", &[]),
    ("scissors", &[]),
    ("sheep", &["lamb", "ewe", "ram"]),
    ("sink", &["washbasin", "wash basin"]),
    ("skateboard", &[]),
    ("skis", &["ski"]),
    ("snowboard", &[]),
    ("spoon", &[]),
    (
        "sports ball",
        &["ball", "balls", "sports balls", "soccer ball", "baseball", "football", "tennis ball", "basketball"],
    ),
    ("stop sign", &[]),
    ("suitcase", &["travel case", "luggage case"]),
    ("surfboard", &[]),
    ("teddy bear", &["teddy", "stuffed bear", "plush bear"]),
    ("tennis racket", &["racket", "tennis racquet", "racquet"]),
    ("tie", &["necktie"]),
    ("toaster", &[]),
    ("toilet", &["commode"]),
    ("toothbrush", &[]),
    ("traffic light", &[]),
    ("train", &[]),
    ("truck", &["pickup", "pickup truck", "lorry"]),
    ("tv", &["television", "televisions", "television set", "television sets", "tvs"]),
    ("tv remote", &["remote", "remotes", "remote control", "remote controls", "tv remotes"]),
    ("umbrella", &["parasol", "brolly"]),
    ("vase", &[]),
    ("wine glass", &["wineglass", "goblet"]),
    ("zebra", &[]),
];

const UNIT_FORMS: &[(&str, &str)] = &[
    ("pair of scissors", "scissors"),
    ("pairs of scissors", "scissors"),
    ("pair of skis", "skis"),
    ("pairs of skis", "skis"),
    ("head of broccoli", "broccoli"),
    ("heads of broccoli", "broccoli"),
];

const ADJECTIVES_LIST: &str = "adult adorable aged ancient angry antique artificial athletic attractive baby beautiful beige big black blank blue blurry bold brass brave bright broad broken bronze brown calm ceramic cheerful clean clear colorful colourful compact concrete cool cotton crowded curved cute dark delicate dense detailed different dirty distant distinct double dried dry dull eager elegant enormous expressive extra fake fancy fast fat female fierce fine flat fluffy folded fresh friendly frozen full funny fuzzy giant glossy golden gray green grey happy hard heavy huge identical individual indoor large lean light little living long loose loud lovely low male massive mature metallic miniature modern narrow natural navy neat new old open orange ordinary outdoor oval painted pale patterned peaceful pink plain plastic playful plump polished porcelain pretty purple quiet real rectangular red reflective ripe round royal rusty sad sandy separate shiny short silver simple single small smooth soft solid spotted square stainless static striped strong sturdy tall tame thin tiny transparent tropical upright varied vibrant vintage visible vivid warm wet white wide wild wooden woolen yellow young zebra-striped empty sailing";

fn plural_form(noun: &str) -> String {
    match noun {
        "computer mouse" => return "computer mice".into(),
        "tv remote" => return "tv remotes".into(),
        "computer keyboard" => return "computer keyboards".into(),
        "broccoli" => return "broccoli heads".into(),
        "hair drier" => return "hair driers".into(),
        "person" | "people" => return "people".into(),
        "mouse" | "mice" => return "mice".into(),
        "knife" => return "knives".into(),
        "sheep" => return "sheep".into(),
        "scissors" => return "scissors".into(),
        "skis" => return "skis".into(),
        "cattle" => return "cattle".into(),
        "calf" => return "calves".into(),
        "man" | "men" => return "men".into(),
        "woman" | "women" => return "women".into(),
        "persons" => return "persons".into(),
        _ => {}
    }
    if noun.ends_with("mice") {
        return noun.to_string();
    }
    if let Some(stem) = noun.strip_suffix(" mouse") {
        return format!("{stem} mice");
    }
    if noun.ends_with('s')
        || noun.ends_with("sh")
        || noun.ends_with("ch")
        || noun.ends_with('x')
        || noun.ends_with('z')
    {
        return format!("{noun}es");
    }
    if noun.ends_with('y') && noun.len() > 1 {
        let prev = noun.as_bytes()[noun.len() - 2];
        if !matches!(prev, b'a' | b'e' | b'i' | b'o' | b'u') {
            return format!("{}ies", &noun[..noun.len() - 1]);
        }
    }
    format!("{noun}s")
}

struct ParserTables {
    forms: HashMap<String, &'static str>,
    adjectives: HashSet<&'static str>,
    number_re: Regex,
    noun_re: Regex,
    nonexact_re: Regex,
    before_sep_re: Regex,
    after_alt_re: Regex,
    middle_re: Regex,
}

fn parser_tables() -> &'static ParserTables {
    static TABLES: OnceLock<ParserTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut forms: HashMap<String, &'static str> = HashMap::new();
        for &(canonical, aliases) in CANONICAL_AND_ALIASES {
            for &surface in std::iter::once(&canonical).chain(aliases.iter()) {
                forms.entry(surface.to_string()).or_insert(canonical);
                if !(surface.ends_with('s')
                    && !(surface.ends_with("bus") || surface.ends_with("glass")))
                {
                    forms.entry(plural_form(surface)).or_insert(canonical);
                }
            }
        }
        for &(u, c) in UNIT_FORMS {
            forms.insert(u.to_string(), c);
        }

        let mut noun_keys: Vec<String> = forms.keys().cloned().collect();
        noun_keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let noun_pat = format!(
            r"(?:{})",
            noun_keys
                .iter()
                .map(|k| regex::escape(k))
                .collect::<Vec<_>>()
                .join("|")
        );

        let number_words = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve";
        let number_pat = format!(
            r"(?:a\s+(?:pair|couple|trio)\s+of|a\s+(?:pair of scissors|pair of skis|head of broccoli)|{number_words}|[0-9]+)"
        );

        ParserTables {
            forms,
            adjectives: ADJECTIVES_LIST.split_whitespace().collect(),
            number_re: Regex::new(&number_pat).unwrap(),
            noun_re: Regex::new(&noun_pat).unwrap(),
            nonexact_re: Regex::new(
                r"\b(?:at least|at most|more than|less than|fewer than|up to|no more than|no fewer than|about|around|roughly|approximately|almost|over|under|between|not|without|minus|plus|or|to|through)\s*$",
            )
            .unwrap(),
            before_sep_re: Regex::new(r"[0-9]\s*[-/]\s*$").unwrap(),
            after_alt_re: Regex::new(&format!(
                r"^\s*(?:[-/]\s*[0-9]|or\s+(?:[0-9]+|{number_words})\b)"
            ))
            .unwrap(),
            middle_re: Regex::new(r"^\s+(?:[a-z]+\s+){0,3}$").unwrap(),
        }
    })
}

fn is_word_or_dot(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '.'
}

fn is_word_ch(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn normalize_count_text(prompt: &str) -> String {
    let lowered = prompt
        .to_lowercase()
        .replace(['\u{2013}', '\u{2014}'], "-");
    lowered.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CountTarget {
    pub object: String,
    pub count: usize,
}

/// Conservative count noun-phrase parser matching `counting_head/count_parser.py`.
/// Returns `Some(CountTarget)` iff the prompt specifies one unique exact COCO object count.
pub fn parse_count_prompt(prompt: &str) -> Option<CountTarget> {
    let t = parser_tables();
    let text = normalize_count_text(prompt);

    // Collect word-boundary noun matches
    let mut nouns = Vec::new();
    for m in t.noun_re.find_iter(&text) {
        let prev_ok = text[..m.start()]
            .chars()
            .next_back()
            .map(|c| !is_word_ch(c))
            .unwrap_or(true);
        let next_ok = text[m.end()..]
            .chars()
            .next()
            .map(|c| !is_word_ch(c))
            .unwrap_or(true);
        if prev_ok && next_ok {
            nouns.push((m.start(), m.end(), m.as_str()));
        }
    }

    let mut candidates: Vec<(&'static str, usize)> = Vec::new();
    let mut has_invalid = false;

    for nm in t.number_re.find_iter(&text) {
        let mut n_start = nm.start();
        let mut n_end = nm.end();
        let mut surface = nm.as_str();

        // Special handling for `a <singular unit>` where `a` is the quantity
        if surface.starts_with("a ")
            && !surface.starts_with("a pair of")
            && !surface.starts_with("a couple of")
            && !surface.starts_with("a trio of")
        {
            n_end = n_start + 1;
            surface = "a";
        }
        let _ = &mut n_start;

        let prev_ok = text[..n_start]
            .chars()
            .next_back()
            .map(|c| !is_word_or_dot(c))
            .unwrap_or(true);
        let next_ok = text[n_end..]
            .chars()
            .next()
            .map(|c| !is_word_or_dot(c))
            .unwrap_or(true);
        if !prev_ok || !next_ok {
            continue;
        }

        let mut best_noun: Option<(usize, usize, &str)> = None;
        for &(ns, ne, nstr) in &nouns {
            if ns <= n_end {
                continue;
            }
            let middle = &text[n_end..ns];
            if !t.middle_re.is_match(middle) {
                continue;
            }
            if !middle.split_whitespace().all(|w| t.adjectives.contains(w)) {
                continue;
            }
            let replace = match best_noun {
                None => true,
                Some((bs, be, _)) => (ne, std::cmp::Reverse(ns)) > (be, std::cmp::Reverse(bs)),
            };
            if replace {
                best_noun = Some((ns, ne, nstr));
            }
        }
        let Some((_ns, ne, nstr)) = best_noun else {
            continue;
        };

        let value = match surface {
            "a" | "one" => Some(1),
            "a pair of" | "a couple of" | "two" => Some(2),
            "a trio of" | "three" => Some(3),
            "four" => Some(4),
            "five" => Some(5),
            "six" => Some(6),
            "seven" => Some(7),
            "eight" => Some(8),
            "nine" => Some(9),
            "ten" => Some(10),
            "eleven" => Some(11),
            "twelve" => Some(12),
            s => s.parse::<usize>().ok(),
        };
        let Some(count) = value else { continue };

        let before = &text[..n_start];
        let after = &text[ne..];
        if t.nonexact_re.is_match(before)
            || t.before_sep_re.is_match(before)
            || t.after_alt_re.is_match(after)
            || before.ends_with('-')
            || before.ends_with('+')
        {
            has_invalid = true;
            continue;
        }

        if let Some(&canonical) = t.forms.get(nstr) {
            candidates.push((canonical, count));
        }
    }

    if has_invalid || candidates.is_empty() {
        return None;
    }
    let first = candidates[0];
    if candidates.iter().any(|&c| c != first) {
        return None;
    }
    Some(CountTarget {
        object: first.0.to_string(),
        count: first.1,
    })
}

/// Generate 8 distinct candidate seeds deterministically from `seed` (first is always `seed`).
pub fn candidate_seeds(seed: u64) -> [u64; NUM_CANDIDATES] {
    let mut seeds = [0u64; NUM_CANDIDATES];
    seeds[0] = seed;
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut n = 1usize;
    while n < NUM_CANDIDATES {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let cand = (z ^ (z >> 31)) & 0x7FFF_FFFF;
        if !seeds[..n].contains(&cand) {
            seeds[n] = cand;
            n += 1;
        }
    }
    seeds
}

/// Pool `[H * W, DIT_DIM]` tokens into a `4×4×DIT_DIM` (`18432`) feature vector,
/// matching `tiles = tokens.float().reshape(4, h//4, 4, w//4, -1).mean((1, 3)).to(float16)`.
pub fn pool_count_features(tokens: &[f32], h: usize, w: usize, dim: usize) -> Vec<f32> {
    assert_eq!(tokens.len(), h * w * dim);
    assert!(h % 4 == 0 && w % 4 == 0);
    let bh = h / 4;
    let bw = w / 4;
    let inv = 1.0f32 / ((bh * bw) as f32);
    let mut out = vec![0.0f32; 16 * dim];
    for gy in 0..4 {
        for gx in 0..4 {
            let dst = &mut out[(gy * 4 + gx) * dim..(gy * 4 + gx + 1) * dim];
            for dy in 0..bh {
                let y = gy * bh + dy;
                for dx in 0..bw {
                    let x = gx * bw + dx;
                    let src = &tokens[(y * w + x) * dim..(y * w + x + 1) * dim];
                    for d in 0..dim {
                        dst[d] += src[d];
                    }
                }
            }
            for v in dst.iter_mut() {
                *v = f16::from_f32(*v * inv).to_f32();
            }
        }
    }
    out
}

pub struct CountRanker {
    pub layer: usize, // 1-based layer index (25)
    pub step: usize,  // 1-based prefix step (5)
    scaler_mean: Vec<f64>,
    scaler_scale: Vec<f64>,
    w1: Vec<f64>, // [in_dim, 64]
    b1: Vec<f64>, // [64]
    w2: Vec<f64>, // [64, 8]
    b2: Vec<f64>, // [8]
    classes: Vec<usize>,
}

impl CountRanker {
    /// Load counting head from a `.himg` file if embedded (`counting_head.w1` present).
    pub fn load_opt(file: &HimgFile) -> Result<Option<Self>> {
        if !file.has("counting_head.w1") {
            return Ok(None);
        }
        let layer = file
            .header
            .metadata
            .get("counting_head_layer")
            .and_then(|v| v.as_u64())
            .unwrap_or(25) as usize;
        let step = file
            .header
            .metadata
            .get("counting_head_step")
            .and_then(|v| v.as_u64())
            .unwrap_or(PREFIX_STEPS as u64) as usize;
        let classes: Vec<usize> = file
            .header
            .metadata
            .get("counting_head_classes")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_else(|| (0..NUM_CLASSES).collect());

        let to_f64 = |name: &str| -> Result<Vec<f64>> {
            Ok(file
                .f32_slice(name)?
                .1
                .iter()
                .map(|&v| v as f64)
                .collect())
        };

        Ok(Some(Self {
            layer,
            step,
            scaler_mean: to_f64("counting_head.scaler_mean")?,
            scaler_scale: to_f64("counting_head.scaler_scale")?,
            w1: to_f64("counting_head.w1")?,
            b1: to_f64("counting_head.b1")?,
            w2: to_f64("counting_head.w2")?,
            b2: to_f64("counting_head.b2")?,
            classes,
        }))
    }

    /// Compute log-probabilities `[8]` for a single pooled feature vector `[18432]` in f64.
    pub fn log_prob_one(&self, feat: &[f32]) -> [f64; NUM_CLASSES] {
        let in_dim = self.scaler_mean.len();
        assert_eq!(feat.len(), in_dim);

        let mut x = vec![0.0f64; in_dim];
        for i in 0..in_dim {
            x[i] = (feat[i] as f64 - self.scaler_mean[i]) / self.scaler_scale[i];
        }

        let mut hidden = [0.0f64; HIDDEN_DIM];
        hidden.copy_from_slice(&self.b1);
        for i in 0..in_dim {
            let xi = x[i];
            let row = &self.w1[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
            for j in 0..HIDDEN_DIM {
                hidden[j] += xi * row[j];
            }
        }
        for h in hidden.iter_mut() {
            if *h < 0.0 {
                *h = 0.0;
            }
        }

        let n_out = self.b2.len();
        let mut logits = vec![0.0f64; n_out];
        logits.copy_from_slice(&self.b2);
        for j in 0..HIDDEN_DIM {
            let hj = hidden[j];
            let row = &self.w2[j * n_out..(j + 1) * n_out];
            for c in 0..n_out {
                logits[c] += hj * row[c];
            }
        }

        let mut max_i = 0usize;
        let mut max_v = f64::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > max_v {
                max_v = v;
                max_i = i;
            }
        }
        let mut sum_tail = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            if i != max_i {
                sum_tail += (v - max_v).exp();
            }
        }
        let log_norm = sum_tail.ln_1p();

        let mut full = [f64::NEG_INFINITY; NUM_CLASSES];
        for (i, &cls) in self.classes.iter().enumerate() {
            if cls < NUM_CLASSES {
                full[cls] = (logits[i] - max_v) - log_norm;
            }
        }
        full
    }

    pub fn select_best(&self, features: &[Vec<f32>], target_count: usize) -> (usize, Vec<f64>) {
        let bucket = target_count.min(NUM_CLASSES - 1);
        let scores: Vec<f64> = features
            .iter()
            .map(|f| self.log_prob_one(f)[bucket])
            .collect();
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_val {
                best_val = s;
                best_idx = i;
            }
        }
        (best_idx, scores)
    }
}

/// Export uncompressed `counting_head/head.npz` into a `.himg` bundle (zero extra crate deps).
pub fn export_counting_head_npz(writer: &mut StreamingHimgWriter, npz_path: &Path) -> Result<bool> {
    if !npz_path.is_file() {
        return Ok(false);
    }
    let mut raw = Vec::new();
    File::open(npz_path)
        .with_context(|| format!("Failed to open {}", npz_path.display()))?
        .read_to_end(&mut raw)?;

    let entries = parse_stored_zip(&raw)?;
    let parse_i64 = |name: &str| -> Result<Vec<i64>> {
        let data = entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Missing {name} in head.npz"))?;
        let (_, dtype, body) = parse_npy(data)?;
        if dtype != "<i8" {
            bail!("Expected <i8 for {name}, got {dtype}");
        }
        Ok(body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    };
    let parse_f32_or_f64 = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
        let data = entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Missing {name} in head.npz"))?;
        let (shape, dtype, body) = parse_npy(data)?;
        let vals = match dtype.as_str() {
            "<f4" => body
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "<f8" => body
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect(),
            _ => bail!("Unsupported npy dtype {dtype} for {name}"),
        };
        Ok((shape, vals))
    };

    let layer = parse_i64("feature_layer.npy")?[0];
    let step = parse_i64("feature_step.npy")?[0];
    let classes = parse_i64("classes.npy")?;
    writer.set_meta("counting_head_layer", serde_json::json!(layer));
    writer.set_meta("counting_head_step", serde_json::json!(step));
    writer.set_meta("counting_head_classes", serde_json::json!(classes));

    for (himg_name, npy_name) in [
        ("counting_head.scaler_mean", "scaler_mean.npy"),
        ("counting_head.scaler_scale", "scaler_scale.npy"),
        ("counting_head.w1", "w1.npy"),
        ("counting_head.b1", "b1.npy"),
        ("counting_head.w2", "w2.npy"),
        ("counting_head.b2", "b2.npy"),
    ] {
        let (shape, vals) = parse_f32_or_f64(npy_name)?;
        writer.add_f32(himg_name, shape, &vals)?;
    }
    Ok(true)
}

fn parse_zip64_extra(extra: &[u8], need_uncomp: bool, need_comp: bool, need_off: bool) -> (Option<usize>, Option<usize>, Option<usize>) {
    let mut p = 0usize;
    while p + 4 <= extra.len() {
        let tag = u16::from_le_bytes([extra[p], extra[p + 1]]);
        let len = u16::from_le_bytes([extra[p + 2], extra[p + 3]]) as usize;
        p += 4;
        if p + len > extra.len() {
            break;
        }
        if tag == 0x0001 {
            let mut q = p;
            let mut uncomp = None;
            let mut comp = None;
            let mut off = None;
            if need_uncomp && q + 8 <= p + len {
                uncomp = Some(u64::from_le_bytes(extra[q..q + 8].try_into().unwrap()) as usize);
                q += 8;
            }
            if need_comp && q + 8 <= p + len {
                comp = Some(u64::from_le_bytes(extra[q..q + 8].try_into().unwrap()) as usize);
                q += 8;
            }
            if need_off && q + 8 <= p + len {
                off = Some(u64::from_le_bytes(extra[q..q + 8].try_into().unwrap()) as usize);
            }
            return (uncomp, comp, off);
        }
        p += len;
    }
    (None, None, None)
}

fn parse_stored_zip(buf: &[u8]) -> Result<HashMap<String, Vec<u8>>> {
    // Locate End of Central Directory (EOCD: 0x06054b50) from the tail
    let min_eocd = buf.len().saturating_sub(22 + 65535);
    let mut eocd_pos = None;
    for pos in (min_eocd..=buf.len().saturating_sub(22)).rev() {
        if buf[pos..pos + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd_pos = Some(pos);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| anyhow::anyhow!("Missing ZIP EOCD in head.npz"))?;
    let mut cd_size = u32::from_le_bytes(buf[eocd + 12..eocd + 16].try_into()?) as usize;
    let mut cd_offset = u32::from_le_bytes(buf[eocd + 16..eocd + 20].try_into()?) as usize;

    // Handle ZIP64 EOCD locator (0x07064b50) if present immediately before EOCD
    if eocd >= 20 && buf[eocd - 20..eocd - 16] == [0x50, 0x4b, 0x06, 0x07] {
        let z64_off = u64::from_le_bytes(buf[eocd - 12..eocd - 4].try_into()?) as usize;
        if z64_off + 56 <= buf.len() && buf[z64_off..z64_off + 4] == [0x50, 0x4b, 0x06, 0x06] {
            cd_size = u64::from_le_bytes(buf[z64_off + 40..z64_off + 48].try_into()?) as usize;
            cd_offset = u64::from_le_bytes(buf[z64_off + 48..z64_off + 56].try_into()?) as usize;
        }
    }

    if cd_offset + cd_size > buf.len() {
        bail!("Truncated ZIP central directory in head.npz");
    }

    let mut out = HashMap::new();
    let mut pos = cd_offset;
    let cd_end = cd_offset + cd_size;
    while pos + 46 <= cd_end {
        let sig = u32::from_le_bytes(buf[pos..pos + 4].try_into()?);
        if sig != 0x0201_4b50 {
            break;
        }
        let method = u16::from_le_bytes(buf[pos + 10..pos + 12].try_into()?);
        let raw_comp = u32::from_le_bytes(buf[pos + 20..pos + 24].try_into()?);
        let raw_uncomp = u32::from_le_bytes(buf[pos + 24..pos + 28].try_into()?);
        let name_len = u16::from_le_bytes(buf[pos + 28..pos + 30].try_into()?) as usize;
        let extra_len = u16::from_le_bytes(buf[pos + 30..pos + 32].try_into()?) as usize;
        let comment_len = u16::from_le_bytes(buf[pos + 32..pos + 34].try_into()?) as usize;
        let raw_lh_off = u32::from_le_bytes(buf[pos + 42..pos + 46].try_into()?);

        let name_start = pos + 46;
        let extra_start = name_start + name_len;
        let next_pos = extra_start + extra_len + comment_len;
        if next_pos > cd_end {
            bail!("Truncated central directory entry in head.npz");
        }
        let name = String::from_utf8_lossy(&buf[name_start..extra_start]).into_owned();
        let extra = &buf[extra_start..extra_start + extra_len];

        let (_, z64_comp, z64_off) = parse_zip64_extra(
            extra,
            raw_uncomp == u32::MAX,
            raw_comp == u32::MAX,
            raw_lh_off == u32::MAX,
        );
        let comp_size = if raw_comp == u32::MAX {
            z64_comp.ok_or_else(|| anyhow::anyhow!("Missing ZIP64 comp_size for {name}"))?
        } else {
            raw_comp as usize
        };
        let lh_off = if raw_lh_off == u32::MAX {
            z64_off.ok_or_else(|| anyhow::anyhow!("Missing ZIP64 offset for {name}"))?
        } else {
            raw_lh_off as usize
        };

        if method != 0 {
            bail!("head.npz entry {name} uses compression method {method}, expected stored (0)");
        }
        if lh_off + 30 > buf.len() || buf[lh_off..lh_off + 4] != [0x50, 0x4b, 0x03, 0x04] {
            bail!("Invalid local header for {name} in head.npz");
        }
        let lh_name_len = u16::from_le_bytes(buf[lh_off + 26..lh_off + 28].try_into()?) as usize;
        let lh_extra_len = u16::from_le_bytes(buf[lh_off + 28..lh_off + 30].try_into()?) as usize;
        let data_start = lh_off + 30 + lh_name_len + lh_extra_len;
        let data_end = data_start + comp_size;
        if data_end > buf.len() {
            bail!("Truncated ZIP entry {name} in head.npz");
        }
        out.insert(name, buf[data_start..data_end].to_vec());
        pos = next_pos;
    }
    Ok(out)
}

fn parse_npy(buf: &[u8]) -> Result<(Vec<usize>, String, &[u8])> {
    if buf.len() < 10 || &buf[0..6] != b"\x93NUMPY" {
        bail!("Invalid .npy magic");
    }
    let major = buf[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10usize)
    } else {
        (u32::from_le_bytes(buf[8..12].try_into()?) as usize, 12usize)
    };
    let hdr = std::str::from_utf8(&buf[hdr_start..hdr_start + hdr_len])?;
    let descr_re = Regex::new(r"'descr'\s*:\s*'([^']+)'").unwrap();
    let shape_re = Regex::new(r"'shape'\s*:\s*\(([^)]*)\)").unwrap();
    let descr = descr_re
        .captures(hdr)
        .and_then(|c| c.get(1))
        .ok_or_else(|| anyhow::anyhow!("Missing descr in npy header: {hdr}"))?
        .as_str()
        .to_string();
    let shape_str = shape_re
        .captures(hdr)
        .and_then(|c| c.get(1))
        .ok_or_else(|| anyhow::anyhow!("Missing shape in npy header: {hdr}"))?
        .as_str();
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((shape, descr, &buf[hdr_start + hdr_len..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_count_prompt_exact_and_exclusions() {
        assert_eq!(
            parse_count_prompt("three red apples on a wooden table"),
            Some(CountTarget {
                object: "apple".into(),
                count: 3
            })
        );
        assert_eq!(
            parse_count_prompt("two orange cats sitting by a window"),
            Some(CountTarget {
                object: "cat".into(),
                count: 2
            })
        );
        assert_eq!(parse_count_prompt("about three red apples on a table"), None);
        assert_eq!(parse_count_prompt("two dogs and three cats"), None);
        assert_eq!(parse_count_prompt("a sunlit stone bridge over a calm mountain river"), None);
    }

    #[test]
    fn test_pool_count_features_shape() {
        let tokens = vec![1.0f32; 32 * 32 * 1152];
        let pooled = pool_count_features(&tokens, 32, 32, 1152);
        assert_eq!(pooled.len(), 16 * 1152);
        assert!((pooled[0] - 1.0).abs() < 1e-3);
    }
}
