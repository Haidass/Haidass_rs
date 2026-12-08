mod detection;
mod engine;
mod model_specs;
mod pixels;

use std::{
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

use clap::Parser;
use serde_json::{Value, json};

use crate::engine::{QuickOcr, read_models};

const MAX_CHARS: usize = 12_000;

#[derive(Parser)]
#[command(about = "Offline PP-OCRv6 Quick OCR on CPU")]
struct Args {
    /// Verify the runtime and all three models.
    #[arg(long)]
    check: bool,
    /// Load the pinned ONNX models from this directory.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// ONNX Runtime worker threads per session.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=32))]
    threads: u32,
    /// Print diagnostics to stderr.
    #[arg(long)]
    verbose: bool,
    /// Images to recognize. Emits one Quick OCR JSON object per image.
    #[arg(required_unless_present = "check", conflicts_with = "check")]
    images: Vec<PathBuf>,
}

fn main() -> ExitCode {
    let args = Args::parse();
    let mut output = io::stdout().lock();
    match run(&args, &mut output) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args, output: &mut impl Write) -> io::Result<bool> {
    let mut engine = match read_models(args.model_dir.as_deref()) {
        Ok(weights) => match QuickOcr::load(&weights, args.threads as usize) {
            Ok(engine) => engine,
            Err(error) => return fail(output, "engine", args.verbose, &error),
        },
        Err(error) => return fail(output, "weights", args.verbose, &error),
    };
    if args.check {
        return emit(output, json!({"ok": true})).map(|()| true);
    }
    let mut success = true;
    for path in &args.images {
        let result = match pixels::read_image(path) {
            Ok(image) => match engine.recognize(image) {
                Ok(text) => {
                    let cutoff = text.char_indices().nth(MAX_CHARS).map(|(byte, _)| byte);
                    json!({"ok": true, "text": &text[..cutoff.unwrap_or(text.len())], "truncated": cutoff.is_some()})
                }
                Err(error) => {
                    if args.verbose {
                        eprintln!("{}: {error:#}", path.display());
                    }
                    json!({"ok": false, "error": "recognition"})
                }
            },
            Err(error) => json!({"ok": false, "error": error}),
        };
        success &= result["ok"] == true;
        emit(output, result)?;
    }
    Ok(success)
}

fn fail(
    output: &mut impl Write,
    kind: &str,
    verbose: bool,
    error: &anyhow::Error,
) -> io::Result<bool> {
    if verbose {
        eprintln!("{error:#}");
    }
    emit(output, json!({"ok": false, "error": kind})).map(|()| false)
}

fn emit(output: &mut impl Write, result: Value) -> io::Result<()> {
    serde_json::to_writer(&mut *output, &result)?;
    writeln!(output)?;
    output.flush()
}
