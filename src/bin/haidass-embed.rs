use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use haidass_image_rs::embedding::{self, EmbeddingEncoder, MAX_CONTEXT, Model, NativeWeights};
use haidass_image_rs::format::HimgFile;
use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use tokenizers::Tokenizer;

const MAX_BATCH: usize = 64;
const MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Parser)]
#[command(
    version,
    about = "Local Qwen3, BGE and Youtu embedding inference and conversion"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Reads one OpenAI-style request from stdin, writes one response to stdout.
    Embed(Options),
    /// Keep the model loaded on 127.0.0.1. Read a bearer secret from stdin, exit on EOF.
    Serve(Options),
    /// Convert an official checkpoint to packed weights.
    Quantize {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value = "int8")]
        precision: Quant,
        #[arg(long)]
        threads: Option<usize>,
    },
}
#[derive(clap::Args)]
struct Options {
    /// Contains tokenizer.json and, for native precision, the official checkpoint.
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, value_enum)]
    precision: Precision,
    /// Packed weights. --int8-file is retained for the 4B provider.
    #[arg(long, alias = "int8-file")]
    weights: Option<PathBuf>,
    #[arg(long, default_value_t = 2048)]
    max_tokens: usize,
    /// Explicit opt-in to truncating long texts (preserves tokenizer special tokens).
    #[arg(long)]
    truncate: bool,
    #[arg(long)]
    threads: Option<usize>,
}
#[derive(Clone, Copy, ValueEnum)]
enum Quant {
    Int8,
    Int4,
}
#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    #[value(alias = "bf16", alias = "fp32")]
    Native,
    Int8,
    Int4,
}

#[derive(Deserialize)]
struct Request {
    input: Input,
    model: Option<String>,
    dimensions: Option<usize>,
    #[serde(default)]
    input_type: InputType,
    #[serde(default)]
    encoding_format: EncodingFormat,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum InputType {
    #[default]
    Document,
    Query,
}

fn prefix(model: Model, kind: InputType) -> &'static str {
    match (model, kind) {
        (_, InputType::Document) => "",
        (Model::Bge, _) => "为这个句子生成表示以用于检索相关文章：",
        (Model::Youtu, _) => {
            "Instruction: Given a search query, retrieve passages that answer the question \nQuery:"
        }
        _ => {
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
}

impl Input {
    fn tokenize(
        self,
        tokenizer: &Tokenizer,
        limit: usize,
        model: Model,
        prefix: &str,
    ) -> Result<Vec<Vec<u32>>> {
        let encode = |text: String| -> Result<Vec<u32>> {
            ensure!(!text.is_empty(), "Text inputs must not be empty");
            let encoding = tokenizer
                .encode(format!("{prefix}{text}"), true)
                .map_err(|err| anyhow::anyhow!("{err}"))?;
            Ok(encoding.get_ids().to_vec())
        };
        ensure!(
            prefix.is_empty() || matches!(self, Self::Text(_) | Self::Texts(_)),
            "Query instructions need text inputs"
        );
        let tokens = match self {
            Self::Text(text) => vec![encode(text)?],
            Self::Texts(texts) => {
                validate_batch(texts.len())?;
                texts.into_iter().map(encode).collect::<Result<_>>()?
            }
            Self::Tokens(tokens) => vec![tokens],
            Self::TokenBatch(tokens) => tokens,
        };
        validate_batch(tokens.len())?;
        for item in &tokens {
            ensure!(
                !item.is_empty(),
                "Each input must contain at least one token"
            );
            ensure!(
                item.len() <= limit,
                "Input exceeds the configured limit of {limit} tokens"
            );
            ensure!(
                item.iter().all(|&id| (id as usize) < model.vocab()),
                "Invalid token ID"
            );
        }
        Ok(tokens)
    }
}

fn validate_batch(size: usize) -> Result<()> {
    ensure!(
        (1..=MAX_BATCH).contains(&size),
        "Input batch must contain 1 to {MAX_BATCH} items"
    );
    Ok(())
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct Row {
    object: &'static str,
    index: usize,
    embedding: Vector,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct Response {
    object: &'static str,
    model: String,
    data: Vec<Row>,
    usage: Usage,
}

fn read_request(reader: impl Read) -> Result<Request> {
    let mut json = Vec::new();
    reader.take(MAX_REQUEST_BYTES + 1).read_to_end(&mut json)?;
    ensure!(
        json.len() as u64 <= MAX_REQUEST_BYTES,
        "JSON request exceeds 4 MiB"
    );
    serde_json::from_slice(&json).context("Invalid embedding request")
}

fn infer(
    encoder: &EmbeddingEncoder<'_>,
    tokenizer: &Tokenizer,
    limit: usize,
    request: Request,
) -> Result<Response> {
    let model = encoder.model();
    let instruction = prefix(model, request.input_type);
    let skip = if model == Model::Youtu && !instruction.is_empty() {
        tokenizer
            .encode(instruction, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .len()
    } else {
        0
    };
    let tokens = request
        .input
        .tokenize(tokenizer, limit, model, instruction)?;
    let dimensions = request.dimensions.unwrap_or(model.dimensions());
    let prompt_tokens = tokens.iter().map(Vec::len).sum();
    let mut data = Vec::with_capacity(tokens.len());
    for (index, token_ids) in tokens.into_iter().enumerate() {
        let values = if skip > 0 {
            encoder.embed_skipping(&token_ids, dimensions, skip)?
        } else {
            encoder.embed(&token_ids, dimensions)?
        };
        let embedding = match request.encoding_format {
            EncodingFormat::Float => Vector::Float(values),
            EncodingFormat::Base64 => {
                let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                Vector::Base64(base64::encode(bytes))
            }
        };
        data.push(Row {
            object: "embedding",
            index,
            embedding,
        });
    }
    Ok(Response {
        object: "list",
        model: request.model.unwrap_or_else(|| model.id().into()),
        data,
        usage: Usage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
}

fn send_json(value: &impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn serve(encoder: &EmbeddingEncoder<'_>, tokenizer: &Tokenizer, limit: usize) -> Result<()> {
    use tiny_http::{Header, Method, Response as Http, Server};
    let mut secret = String::new();
    io::stdin().read_line(&mut secret)?;
    let secret = secret.trim();
    ensure!(
        secret.len() >= 32 && secret.bytes().all(|b| b.is_ascii_graphic()),
        "Expected a private bearer secret on stdin"
    );
    let auth = format!("Bearer {secret}");
    let server = Server::http("127.0.0.1:0").map_err(|e| anyhow::anyhow!("{e}"))?;
    let model = encoder.model();
    send_json(
        &serde_json::json!({"base_url":format!("http://{}/v1",server.server_addr()),"model":model.id(),"dimensions":model.dimensions()}),
    )?;
    // The parent owns the pipe. Crashes and normal shutdown both close it.
    std::thread::spawn(|| {
        let _ = io::copy(&mut io::stdin().lock(), &mut io::sink());
        std::process::exit(0)
    });
    let content = Header::from_bytes("Content-Type", "application/json").unwrap();
    for mut req in server.incoming_requests() {
        let (status, body) = if !req
            .headers()
            .iter()
            .any(|h| h.field.equiv("Authorization") && h.value.as_str() == auth)
        {
            (401, serde_json::json!({"error":{"message":"Unauthorized"}}))
        } else if req.method() == &Method::Get && req.url() == "/v1/models" {
            (
                200,
                serde_json::json!({"object":"list","data":[{"id":model.id(),"object":"model"}]}),
            )
        } else if req.method() == &Method::Post && req.url() == "/v1/embeddings" {
            let result = read_request(req.as_reader()).and_then(|r| {
                ensure!(
                    r.model.as_deref().is_none_or(|m| m == model.id()),
                    "Wrong embedding model"
                );
                infer(encoder, tokenizer, limit, r)
            });
            match result {
                Ok(answer) => (200, serde_json::to_value(answer)?),
                Err(_) => (
                    400,
                    serde_json::json!({"error":{"message":"Invalid embedding request, model, dimensions or token limit"}}),
                ),
            }
        } else {
            (404, serde_json::json!({"error":{"message":"Not found"}}))
        };
        let _ = req.respond(
            Http::from_data(serde_json::to_vec(&body)?)
                .with_status_code(status)
                .with_header(content.clone()),
        );
    }
    Ok(())
}

fn threads(value: Option<usize>) -> Result<()> {
    if let Some(count) = value {
        ensure!(
            (1..=128).contains(&count),
            "threads must be between 1 and 128"
        );
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build_global()?;
    }
    Ok(())
}

fn run(opt: Options, server: bool) -> Result<()> {
    threads(opt.threads)?;
    ensure!(
        (1..=MAX_CONTEXT).contains(&opt.max_tokens),
        "Invalid max-tokens"
    );
    let mut tokenizer = Tokenizer::from_file(opt.model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("Loading tokenizer.json: {e}"))?;
    let native;
    let packed;
    let encoder = match opt.precision {
        Precision::Native => {
            ensure!(opt.weights.is_none(), "Native mode takes no packed weights");
            native = NativeWeights::open(&opt.model_dir)?;
            native.encoder()?
        }
        Precision::Int8 | Precision::Int4 => {
            packed = HimgFile::open(opt.weights.as_ref().context("Missing --weights")?)?;
            EmbeddingEncoder::load(&packed, matches!(opt.precision, Precision::Int4))?
        }
    };
    let limit = opt.max_tokens.min(encoder.model().context());
    if opt.truncate {
        ensure!(limit >= 3, "Truncation needs at least 3 tokens");
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: limit,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    if server {
        serve(&encoder, &tokenizer, limit)
    } else {
        send_json(&infer(
            &encoder,
            &tokenizer,
            limit,
            read_request(io::stdin().lock())?,
        )?)
    }
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Embed(opt) => run(opt, false),
        Command::Serve(opt) => run(opt, true),
        Command::Quantize {
            model_dir,
            output,
            threads: count,
            precision,
        } => {
            threads(count)?;
            embedding::quantize(
                &NativeWeights::open(&model_dir)?,
                &output,
                matches!(precision, Quant::Int4),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compatibility_and_token_validation() {
        for args in [
            vec!["embed", "--model-dir", ".", "--precision", "bf16"],
            vec![
                "embed",
                "--model-dir",
                ".",
                "--precision",
                "int8",
                "--int8-file",
                "x",
            ],
        ] {
            Args::try_parse_from(std::iter::once("bin").chain(args)).unwrap();
        }
        let tokenizer = Tokenizer::new(tokenizers::models::bpe::BPE::default());
        assert!(
            Input::Tokens(vec![21128])
                .tokenize(&tokenizer, 512, Model::Bge, "")
                .is_err()
        );
        assert!(
            Input::Tokens(vec![151668])
                .tokenize(&tokenizer, 1, Model::QwenSmall, "")
                .is_ok()
        );
        assert!(
            Input::Tokens(vec![151668])
                .tokenize(&tokenizer, 1, Model::Qwen4, "")
                .is_err()
        );
    }
}
