use std::{
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};

use anyhow::Result;
use clap::Parser;
use haidass_ocr::{OcrEngine, Recognition, Task};
use llama_cpp_2::{LogOptions, send_logs_to_tracing};
use serde::Serialize;

#[derive(Parser)]
#[command(about = "Run Xiaomi-OCR-0 locally with the CPU")]
struct Args {
    /// Xiaomi-OCR-0 language weights (GGUF).
    #[arg(long)]
    model: PathBuf,
    /// Matching vision projector (GGUF).
    #[arg(long)]
    mmproj: PathBuf,
    /// CPU worker threads.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(i32).range(1..=64))]
    threads: i32,
    /// OCR prompt and output format.
    #[arg(long, value_enum, default_value = "document")]
    task: Task,
    /// Maximum generated tokens per image.
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(1..=4096))]
    max_tokens: u32,
    /// Emit one JSON object per image with output and timings.
    #[arg(long)]
    json: bool,
    /// Show native backend diagnostics on stderr.
    #[arg(long)]
    verbose: bool,
    /// Local JPEG or PNG images processed by one model session.
    #[arg(required = true)]
    image: Vec<PathBuf>,
}

#[derive(Serialize)]
struct Report<'a> {
    image: &'a std::path::Path,
    load_seconds: f64,
    #[serde(flatten)]
    recognition: &'a Recognition,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !args.verbose {
        send_logs_to_tracing(LogOptions::default().with_logs_enabled(false));
    }
    let start = Instant::now();
    let mut engine = OcrEngine::load(&args.model, &args.mmproj, args.threads)?;
    let load_seconds = start.elapsed().as_secs_f64();
    let stdout = io::stdout();
    let mut output = stdout.lock();
    for (i, image) in args.image.iter().enumerate() {
        let recognition = engine.recognize(image, args.task, args.max_tokens)?;
        if args.json {
            serde_json::to_writer(
                &mut output,
                &Report {
                    image,
                    load_seconds,
                    recognition: &recognition,
                },
            )?;
            writeln!(output)?;
        } else {
            if i > 0 {
                writeln!(output, "\n---\n")?;
            }
            writeln!(output, "{}", recognition.text)?;
            if recognition.reached_token_limit {
                eprintln!("{}: reached the output token limit", image.display());
            }
        }
        output.flush()?;
    }
    Ok(())
}
