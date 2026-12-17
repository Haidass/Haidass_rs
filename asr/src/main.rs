mod align;
mod asr;
mod protocol;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use hound::{SampleFormat, WavReader};
use serde::Serialize;
use sherpa_onnx::OnlineRecognizer;

use crate::align::{
    TimedSegment, TimedToken, align_reference_text, build_segments, format_srt, merge_raw_tokens,
};
use crate::asr::{Utterance, open_model};

#[derive(Parser)]
#[command(
    version,
    about = "Local CPU speech recognition for mixed Chinese and English"
)]
struct Cli {
    /// Directory containing the X-ASR streaming model files.
    #[arg(long, value_name = "DIRECTORY")]
    model_dir: PathBuf,
    /// Number of CPU inference threads.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(1..=64))]
    threads: u8,
    /// UTF-8 sherpa tokenized hotwords file.
    #[arg(long)]
    hotwords_file: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SrtLevel {
    /// Natural sentence/phrase subtitle cues (default).
    Sentence,
    /// Per-character (CJK) / per-word (English) cues.
    Word,
}

#[derive(Subcommand)]
enum Command {
    /// Transcribe an entire WAV file as quickly as possible.
    Transcribe {
        wav: PathBuf,
        /// Include load and recognition timings in a single JSON object.
        #[arg(long)]
        json: bool,
        /// Include word/character-level `tokens` and `segments` timestamps (in `--json` or stdout).
        #[arg(long)]
        timestamps: bool,
        /// Write SubRip (.srt) subtitles to PATH (use `-` for stdout).
        #[arg(long, value_name = "PATH")]
        srt: Option<PathBuf>,
        /// Subtitle granularity for `--srt`: sentence (default) or word.
        #[arg(long, value_enum, default_value_t = SrtLevel::Sentence)]
        srt_level: SrtLevel,
        /// Align an exact reference transcript (e.g. TTS input text) to ASR token timestamps.
        #[arg(long, value_name = "TEXT", conflicts_with = "align_text_file")]
        align_text: Option<String>,
        /// Read UTF-8 reference transcript from FILE to align against ASR token timestamps.
        #[arg(long, value_name = "FILE", conflicts_with = "align_text")]
        align_text_file: Option<PathBuf>,
        /// Shift all output timestamps by milliseconds (e.g. -80 to compensate streaming latency).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        time_offset_ms: i32,
    },
    /// Keep a model loaded and exchange newline-delimited JSON over stdin/stdout.
    Serve,
}

#[derive(Serialize)]
struct Transcript {
    text: String,
    audio_seconds: f64,
    load_ms: f64,
    recognition_ms: f64,
    rtf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aligned_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens: Option<Vec<TimedToken>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<TimedSegment>>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let start = Instant::now();
    let recognizer = open_model(&cli.model_dir, cli.threads, cli.hotwords_file.as_deref())?;
    let load_ms = start.elapsed().as_secs_f64() * 1_000.0;

    match cli.command {
        Command::Transcribe {
            wav,
            json,
            timestamps,
            srt,
            srt_level,
            align_text,
            align_text_file,
            time_offset_ms,
        } => {
            let reference_text = match (align_text, align_text_file) {
                (Some(text), None) => Some(text),
                (None, Some(path)) => Some(
                    fs::read_to_string(&path)
                        .with_context(|| format!("cannot read reference text {}", path.display()))?,
                ),
                (None, None) => None,
                (Some(_), Some(_)) => unreachable!("clap conflicts_with prevents both"),
            };
            let need_timing = timestamps || srt.is_some() || reference_text.is_some();
            let (mut result, timed_tokens, timed_segments) =
                transcribe_wav(&recognizer, &wav, load_ms, need_timing, reference_text.as_deref(), time_offset_ms)?;

            let srt_to_stdout = srt.as_deref() == Some(Path::new("-"));
            if let Some(srt_path) = srt.as_deref() {
                let srt_content = match srt_level {
                    SrtLevel::Sentence => format_srt(
                        timed_segments
                            .iter()
                            .map(|s| (s.text.as_str(), s.start, s.end)),
                    ),
                    SrtLevel::Word => format_srt(
                        timed_tokens
                            .iter()
                            .map(|t| (t.text.as_str(), t.start, t.end)),
                    ),
                };
                if srt_to_stdout {
                    print!("{srt_content}");
                } else {
                    if let Some(parent) = srt_path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(srt_path, srt_content)
                        .with_context(|| format!("cannot write SRT {}", srt_path.display()))?;
                }
            }

            if timestamps || reference_text.is_some() {
                result.tokens = Some(timed_tokens);
                result.segments = Some(timed_segments);
            }

            if json {
                ensure!(
                    !srt_to_stdout,
                    "cannot combine `--json` with `--srt -` (both write to stdout)"
                );
                println!("{}", serde_json::to_string(&result)?);
            } else if !srt_to_stdout {
                if timestamps && srt.is_none() {
                    if let Some(segs) = &result.segments {
                        for seg in segs {
                            println!("[{:.3} --> {:.3}] {}", seg.start, seg.end, seg.text);
                        }
                    }
                } else {
                    println!("{}", result.text);
                }
            }
            Ok(())
        }
        Command::Serve => protocol::serve(&recognizer, load_ms),
    }
}

fn transcribe_wav(
    recognizer: &OnlineRecognizer,
    path: &Path,
    load_ms: f64,
    need_timing: bool,
    reference_text: Option<&str>,
    time_offset_ms: i32,
) -> Result<(Transcript, Vec<TimedToken>, Vec<TimedSegment>)> {
    let start = Instant::now();
    let mut wav =
        WavReader::open(path).with_context(|| format!("cannot open WAV {}", path.display()))?;
    let spec = wav.spec();
    ensure!(spec.channels > 0, "WAV contains no channels");
    let mut utterance = Utterance::new(recognizer, spec.sample_rate)?;
    match spec.sample_format {
        SampleFormat::Float => {
            feed_wav(&mut utterance, spec, wav.samples::<f32>(), |sample| sample)?;
        }
        SampleFormat::Int => {
            let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
            feed_wav(&mut utterance, spec, wav.samples::<i32>(), |sample| {
                sample as f32 / scale
            })?;
        }
    }

    let audio_seconds = utterance.audio_seconds();
    let (text, raw_tokens) = utterance.finish_with_tokens()?;
    let elapsed = start.elapsed().as_secs_f64();

    let (timed_tokens, timed_segments, aligned_text) = if need_timing {
        let asr_tokens = merge_raw_tokens(&raw_tokens, audio_seconds, time_offset_ms);
        if let Some(reference) = reference_text {
            let aligned = align_reference_text(reference, &asr_tokens, audio_seconds);
            let segments = build_segments(&aligned);
            (aligned, segments, Some(reference.trim().to_string()))
        } else {
            let segments = build_segments(&asr_tokens);
            (asr_tokens, segments, None)
        }
    } else {
        (Vec::new(), Vec::new(), None)
    };

    let transcript = Transcript {
        text,
        audio_seconds,
        load_ms,
        recognition_ms: elapsed * 1_000.0,
        rtf: (audio_seconds > 0.0).then(|| elapsed / audio_seconds),
        aligned_text,
        tokens: None,
        segments: None,
    };
    Ok((transcript, timed_tokens, timed_segments))
}

fn feed_wav<T>(
    utterance: &mut Utterance<'_>,
    spec: hound::WavSpec,
    samples: impl Iterator<Item = hound::Result<T>>,
    normalize: impl Fn(T) -> f32,
) -> Result<()> {
    let chunk_size = (spec.sample_rate / 10) as usize;
    let mut chunk = Vec::with_capacity(chunk_size);
    let mut sum = 0.0;
    let mut channel = 0;
    for sample in samples {
        let sample = normalize(sample?);
        ensure!(sample.is_finite(), "WAV contains a non-finite sample");
        sum += sample.clamp(-1.0, 1.0);
        channel += 1;
        if channel == spec.channels {
            chunk.push(sum / f32::from(spec.channels));
            sum = 0.0;
            channel = 0;
            if chunk.len() == chunk_size {
                utterance.push(&chunk)?;
                chunk.clear();
            }
        }
    }
    ensure!(channel == 0, "WAV ends with an incomplete sample frame");
    if !chunk.is_empty() {
        utterance.push(&chunk)?;
    }
    Ok(())
}
