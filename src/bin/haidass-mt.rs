//! Local Hy-MT3-1.8B / Hy-MT2-1.8B / HY-MT1.5-1.8B pure-Rust inference CLI.
//!
//! - `quantize`: Convert official BF16 safetensors into Q8K128 (INT8) or Q4K128 (INT4) `.himg`.
//! - `chat`: Single-turn / multi-turn OpenAI-style chat completion with optional NDJSON streaming
//!   (used by the Umeko Desktop LLM Provider).
//! - `batch`: High-throughput batched translation with large `--batch-size` (used by Agent tool
//!   calls / CLI pipelines for bulk document, JSON, JSONL, subtitle, or game-text translation).

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use haidass_image_rs::format::HimgFile;
use haidass_image_rs::hunyuan_mt::{
    ChatMessage, GenerateParams, HunyuanMtModel, MtBf16Weights, MtQuantMode,
    build_translation_prompt, format_chat_prompt, load_himg_model, quantize_to_himg,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(
    version,
    about = "Local Hy-MT3-1.8B (HunYuanDenseV1) CPU & Apple Silicon inference, quantization, and batch translation"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    Bf16,
    Int8,
    Int4,
}

#[derive(Clone, Copy, ValueEnum)]
enum QuantPrecision {
    Int8,
    Int4,
}

#[derive(Subcommand)]
enum Command {
    /// Convert an official Hugging Face BF16 checkpoint into a quantized `.himg` bundle.
    Quantize {
        /// Directory containing `config.json`, `tokenizer.json`, and `model.safetensors`.
        #[arg(long)]
        model_dir: PathBuf,
        /// Target quantization format (`int8` = Q8K128, `int4` = Q4K128).
        #[arg(long, value_enum, default_value_t = QuantPrecision::Int8)]
        precision: QuantPrecision,
        /// Output `.himg` file path.
        #[arg(long, short)]
        output: PathBuf,
        /// Rayon worker threads (defaults to available logical cores).
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Read one OpenAI-style chat JSON request from stdin and write completion (or NDJSON stream) to stdout.
    Chat {
        /// Directory containing `tokenizer.json` (and `config.json` + `model.safetensors` for BF16).
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = Precision::Int8)]
        precision: Precision,
        /// Path to quantized `.himg` file (required for `int8` and `int4`).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Emit newline-delimited JSON delta events (`{"type":"delta","content":...}`).
        #[arg(long, default_value_t = false)]
        stream: bool,
        /// Rayon worker threads.
        #[arg(long)]
        threads: Option<usize>,
    },

    /// High-throughput batched translation for bulk text arrays, JSON, JSONL, or plain lines.
    Batch {
        /// Directory containing `tokenizer.json` (and `config.json` + `model.safetensors` for BF16).
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = Precision::Int4)]
        precision: Precision,
        /// Path to quantized `.himg` file (required for `int8` and `int4`).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Target language name (e.g. "中文", "English", "Japanese", "French").
        #[arg(long)]
        target_lang: String,
        /// Number of sequences decoded simultaneously in each batched GEMM micro-batch.
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        /// Maximum generated tokens per item.
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Use deterministic greedy decoding (recommended for benchmarks and reproducible batches).
        #[arg(long, default_value_t = false)]
        greedy: bool,
        /// Sampling temperature when not greedy (default: 0.7).
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        /// Sampling top-p (default: 0.8).
        #[arg(long, default_value_t = 0.8)]
        top_p: f32,
        /// Sampling top-k (default: 20).
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        /// Repetition penalty (default: 1.05).
        #[arg(long, default_value_t = 1.05)]
        repetition_penalty: f32,
        /// Optional glossary JSON file (`{"src": "tgt", ...}` or `[["src","tgt"], ...]`).
        #[arg(long)]
        glossary: Option<PathBuf>,
        /// Optional translation style constraint (e.g. "学术严谨" or "formal").
        #[arg(long)]
        style: Option<String>,
        /// Input file path (JSON array, JSONL, or plain text lines). Reads stdin when omitted.
        #[arg(long, short)]
        input: Option<PathBuf>,
        /// Output file path (`.jsonl` writes JSONL; otherwise writes JSON report). Prints stdout when omitted.
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Rayon worker threads.
        #[arg(long)]
        threads: Option<usize>,
    },
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

fn default_max_tokens() -> usize {
    1024
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StreamEvent<'a> {
    Delta {
        content: &'a str,
    },
    Done {
        content: &'a str,
        usage: Usage,
        elapsed_ms: f64,
    },
}

#[derive(Clone)]
struct BatchInputItem {
    id: Option<String>,
    text: String,
}

#[derive(Serialize)]
struct BatchOutputItem {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    source: String,
    translation: String,
    prompt_tokens: usize,
    completion_tokens: usize,
}

#[derive(Serialize)]
struct BatchReport {
    target_lang: String,
    batch_size: usize,
    count: usize,
    total_prompt_tokens: usize,
    total_completion_tokens: usize,
    elapsed_ms: f64,
    tokens_per_sec: f64,
    items_per_sec: f64,
    items: Vec<BatchOutputItem>,
}

fn configure_threads(threads: Option<usize>) -> Result<()> {
    if let Some(n) = threads {
        ensure!((1..=128).contains(&n), "--threads must be between 1 and 128");
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .context("Failed to configure Rayon thread pool")?;
    }
    Ok(())
}

enum LoadedWeights {
    Bf16(MtBf16Weights),
    Himg(HimgFile),
}

impl LoadedWeights {
    fn open(model_dir: &Path, precision: Precision, weights: Option<&Path>) -> Result<Self> {
        match precision {
            Precision::Bf16 => Ok(Self::Bf16(MtBf16Weights::open(model_dir)?)),
            Precision::Int8 | Precision::Int4 => {
                let path = weights.ok_or_else(|| {
                    anyhow!("--weights <HIMG_PATH> is required for --precision int8/int4")
                })?;
                Ok(Self::Himg(HimgFile::open(path)?))
            }
        }
    }

    fn model(&self) -> Result<HunyuanMtModel<'_>> {
        match self {
            Self::Bf16(w) => w.model(),
            Self::Himg(f) => load_himg_model(f),
        }
    }
}

fn load_tokenizer(model_dir: &Path) -> Result<Tokenizer> {
    let tok_path = model_dir.join("tokenizer.json");
    Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow!("Cannot load tokenizer {}: {e}", tok_path.display()))
}

fn encode_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    // Chat template already includes `<｜hy_begin▁of▁sentence｜>` explicitly; pass add_special_tokens=false.
    let enc = tokenizer
        .encode(prompt, false)
        .map_err(|e| anyhow!("Tokenization failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn parse_batch_inputs(raw: &str) -> Result<Vec<BatchInputItem>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    // 1. Try full JSON (array of strings/objects, or {"items": [...]})
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let arr = match &val {
            serde_json::Value::Array(a) => Some(a.as_slice()),
            serde_json::Value::Object(obj) => obj
                .get("items")
                .or_else(|| obj.get("texts"))
                .or_else(|| obj.get("inputs"))
                .and_then(|v| v.as_array())
                .map(Vec::as_slice),
            _ => None,
        };
        if let Some(entries) = arr {
            let mut items = Vec::with_capacity(entries.len());
            for entry in entries {
                match entry {
                    serde_json::Value::String(s) => items.push(BatchInputItem {
                        id: None,
                        text: s.clone(),
                    }),
                    serde_json::Value::Object(obj) => {
                        let text = obj
                            .get("text")
                            .or_else(|| obj.get("source"))
                            .or_else(|| obj.get("content"))
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                anyhow!("Batch JSON object missing 'text' / 'source' string field")
                            })?;
                        let id = obj.get("id").and_then(|v| {
                            v.as_str()
                                .map(str::to_string)
                                .or_else(|| v.as_i64().map(|n| n.to_string()))
                        });
                        items.push(BatchInputItem {
                            id,
                            text: text.to_string(),
                        });
                    }
                    other => bail!("Unsupported batch JSON element: {other}"),
                }
            }
            return Ok(items);
        }
    }

    // 2. Fallback: JSONL or plain-text lines
    let mut items = Vec::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.starts_with('{')
            && let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(l)
            && let Some(text) = obj
                .get("text")
                .or_else(|| obj.get("source"))
                .or_else(|| obj.get("content"))
                .and_then(|v| v.as_str())
        {
            let id = obj.get("id").and_then(|v| {
                v.as_str()
                    .map(str::to_string)
                    .or_else(|| v.as_i64().map(|n| n.to_string()))
            });
            items.push(BatchInputItem {
                id,
                text: text.to_string(),
            });
            continue;
        }
        items.push(BatchInputItem {
            id: None,
            text: l.to_string(),
        });
    }
    Ok(items)
}

fn load_glossary(path: Option<&Path>) -> Result<Vec<(String, String)>> {
    let Some(p) = path else {
        return Ok(Vec::new());
    };
    let raw = fs::read_to_string(p).with_context(|| format!("Reading glossary {}", p.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    let mut pairs = Vec::new();
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                if let Some(s) = v.as_str() {
                    pairs.push((k, s.to_string()));
                }
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                if let Some(pair) = item.as_array()
                    && pair.len() == 2
                    && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                {
                    pairs.push((a.to_string(), b.to_string()));
                }
            }
        }
        _ => bail!("Glossary JSON must be an object or array of [src, tgt] pairs"),
    }
    Ok(pairs)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Quantize {
            model_dir,
            precision,
            output,
            threads,
        } => {
            configure_threads(threads)?;
            let mode = match precision {
                QuantPrecision::Int8 => MtQuantMode::Int8,
                QuantPrecision::Int4 => MtQuantMode::Int4,
            };
            let t0 = Instant::now();
            quantize_to_himg(&model_dir, &output, mode)?;
            let size = fs::metadata(&output)?.len();
            eprintln!(
                "Wrote {} ({:.2} MiB, {}) in {:.2}s",
                output.display(),
                size as f64 / (1024.0 * 1024.0),
                mode.format_tag(),
                t0.elapsed().as_secs_f64()
            );
            Ok(())
        }

        Command::Chat {
            model_dir,
            precision,
            weights,
            stream,
            threads,
        } => {
            configure_threads(threads)?;
            let mut raw = String::new();
            io::stdin().read_to_string(&mut raw)?;
            let req: ChatRequest =
                serde_json::from_str(&raw).context("Invalid chat JSON on stdin")?;
            ensure!(!req.messages.is_empty(), "messages must not be empty");

            let tokenizer = load_tokenizer(&model_dir)?;
            let loaded = LoadedWeights::open(&model_dir, precision, weights.as_deref())?;
            let model = loaded.model()?;

            let prompt = format_chat_prompt(&req.messages);
            let prompt_tokens = encode_prompt(&tokenizer, &prompt)?;

            let defaults = GenerateParams::default();
            let params = GenerateParams {
                max_new_tokens: req.max_tokens.clamp(1, 8192),
                temperature: req.temperature.unwrap_or(defaults.temperature),
                top_p: req.top_p.unwrap_or(defaults.top_p),
                top_k: req.top_k.unwrap_or(defaults.top_k),
                repetition_penalty: req.repetition_penalty.unwrap_or(defaults.repetition_penalty),
                seed: req.seed.unwrap_or(defaults.seed),
            };

            let stdout = io::stdout();
            let mut out = stdout.lock();
            let t0 = Instant::now();

            let (content, p_toks, c_toks) =
                model.generate_stream(&tokenizer, &prompt_tokens, params, |delta| {
                    if stream {
                        serde_json::to_writer(&mut out, &StreamEvent::Delta { content: delta })?;
                        out.write_all(b"\n")?;
                        out.flush()?;
                    }
                    Ok(())
                })?;

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let usage = Usage {
                prompt_tokens: p_toks,
                completion_tokens: c_toks,
                total_tokens: p_toks + c_toks,
            };
            if stream {
                serde_json::to_writer(
                    &mut out,
                    &StreamEvent::Done {
                        content: &content,
                        usage,
                        elapsed_ms,
                    },
                )?;
                out.write_all(b"\n")?;
                out.flush()?;
            } else {
                serde_json::to_writer(
                    &mut out,
                    &serde_json::json!({
                        "content": content,
                        "usage": usage,
                        "elapsed_ms": elapsed_ms,
                    }),
                )?;
                out.write_all(b"\n")?;
                out.flush()?;
            }
            Ok(())
        }

        Command::Batch {
            model_dir,
            precision,
            weights,
            target_lang,
            batch_size,
            max_tokens,
            greedy,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            glossary,
            style,
            input,
            output,
            threads,
        } => {
            configure_threads(threads)?;
            ensure!((1..=128).contains(&batch_size), "--batch-size must be in 1..=128");

            let raw_input = match &input {
                Some(p) => {
                    fs::read_to_string(p).with_context(|| format!("Reading {}", p.display()))?
                }
                None => {
                    let mut buf = String::new();
                    io::stdin().read_to_string(&mut buf)?;
                    buf
                }
            };
            let items = parse_batch_inputs(&raw_input)?;
            let glossary_pairs = load_glossary(glossary.as_deref())?;

            let tokenizer = load_tokenizer(&model_dir)?;
            let loaded = LoadedWeights::open(&model_dir, precision, weights.as_deref())?;
            let model = loaded.model()?;

            let prompts: Vec<Vec<u32>> = items
                .iter()
                .map(|item| {
                    let user_content = build_translation_prompt(
                        &item.text,
                        &target_lang,
                        &glossary_pairs,
                        style.as_deref(),
                    );
                    let chat = format_chat_prompt(&[ChatMessage {
                        role: "user".into(),
                        content: user_content,
                    }]);
                    encode_prompt(&tokenizer, &chat)
                })
                .collect::<Result<_>>()?;

            let params = if greedy {
                GenerateParams::greedy(max_tokens)
            } else {
                GenerateParams {
                    max_new_tokens: max_tokens,
                    temperature,
                    top_p,
                    top_k,
                    repetition_penalty,
                    seed: 42,
                }
            };

            let t0 = Instant::now();
            let outputs = model.generate_batch(&tokenizer, &prompts, batch_size, params)?;
            let elapsed_s = t0.elapsed().as_secs_f64();

            let mut total_prompt = 0usize;
            let mut total_comp = 0usize;
            let out_items: Vec<BatchOutputItem> = items
                .into_iter()
                .zip(outputs)
                .map(|(item, (trans, p_toks, c_toks))| {
                    total_prompt += p_toks;
                    total_comp += c_toks;
                    BatchOutputItem {
                        id: item.id,
                        source: item.text,
                        translation: trans.trim().to_string(),
                        prompt_tokens: p_toks,
                        completion_tokens: c_toks,
                    }
                })
                .collect();

            let report = BatchReport {
                target_lang,
                batch_size,
                count: out_items.len(),
                total_prompt_tokens: total_prompt,
                total_completion_tokens: total_comp,
                elapsed_ms: elapsed_s * 1_000.0,
                tokens_per_sec: if elapsed_s > 0.0 {
                    total_comp as f64 / elapsed_s
                } else {
                    0.0
                },
                items_per_sec: if elapsed_s > 0.0 {
                    out_items.len() as f64 / elapsed_s
                } else {
                    0.0
                },
                items: out_items,
            };

            match &output {
                Some(path) => {
                    if let Some(parent) = path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        fs::create_dir_all(parent)?;
                    }
                    if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                        let mut f = fs::File::create(path)?;
                        for item in &report.items {
                            serde_json::to_writer(&mut f, item)?;
                            f.write_all(b"\n")?;
                        }
                    } else {
                        fs::write(path, serde_json::to_string_pretty(&report)? + "\n")?;
                    }
                    eprintln!(
                        "Translated {} items ({} completion tokens) in {:.2}s ({:.1} tok/s, {:.2} items/s)",
                        report.count,
                        report.total_completion_tokens,
                        elapsed_s,
                        report.tokens_per_sec,
                        report.items_per_sec
                    );
                }
                None => {
                    let stdout = io::stdout();
                    let mut out = stdout.lock();
                    serde_json::to_writer_pretty(&mut out, &report)?;
                    out.write_all(b"\n")?;
                    out.flush()?;
                }
            }
            Ok(())
        }
    }
}
