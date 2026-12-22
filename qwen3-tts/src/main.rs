mod serve;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use haidass_qwen3_tts::codec::{CODEC_HOP_LENGTH, Codec12Hz};
use haidass_qwen3_tts::gguf::GgufFile;
use haidass_qwen3_tts::speaker_encoder::SpeakerEncoder;
use haidass_qwen3_tts::talker::{GenParams, TalkerModel};
use haidass_qwen3_tts::voice::QVoicePack;
use haidass_qwen3_tts::wav::{SAMPLE_RATE, read_wav_mono_resampled, write_wav_pcm16};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "haidass-qwen3-tts",
    version,
    about = "Offline Qwen3-TTS-GGUF inference & zero-shot voice cloning engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
enum Backend {
    Auto,
    Cpu,
    Mlx,
}

#[derive(Subcommand)]
enum Commands {
    /// List available built-in speakers in a Talker GGUF and optional .qvoice packs
    Speakers {
        /// Path to talker GGUF model
        #[arg(long)]
        talker: PathBuf,
        /// Optional directory containing *.qvoice voice packs
        #[arg(long)]
        voices_dir: Option<PathBuf>,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Synthesize speech to a 24 kHz mono PCM16 WAV file
    Synth {
        /// Inference backend. Auto prefers MLX on Apple Silicon and falls back to CPU.
        #[arg(long, value_enum, default_value = "auto")]
        backend: Backend,
        /// Read JSON lines from stdin and reuse models. Initial --text/--output pair optional.
        #[arg(long)]
        serve: bool,
        /// Exit after this many idle seconds between requests in --serve mode.
        #[arg(long, default_value_t = 150, value_parser = clap::value_parser!(u64).range(1..=86400))]
        idle_timeout: u64,
        /// Path to talker GGUF model
        #[arg(long)]
        talker: PathBuf,
        /// Path to 12Hz speech tokenizer GGUF model
        #[arg(long)]
        tokenizer: PathBuf,
        /// Text to synthesize (supports Chinese, English, Japanese, and ZH-EN code-switching)
        #[arg(long, required_unless_present = "serve", requires = "output")]
        text: Option<String>,
        /// Output WAV file path
        #[arg(long, short, required_unless_present = "serve", requires = "text")]
        output: Option<PathBuf>,
        /// Built-in speaker name (e.g. vivian, serena, ryan, mygo_tomori, mygo_anon)
        #[arg(long)]
        speaker: Option<String>,
        /// Path to a .qvoice pack (built-in or cloned)
        #[arg(long)]
        voice: Option<PathBuf>,
        /// Language: auto, chinese, english, japanese, korean, german, french, russian, portuguese, spanish, italian
        #[arg(long, default_value = "auto")]
        language: String,
        /// Optional style/emotion instruction (CustomVoice / VoiceDesign)
        #[arg(long, default_value = "")]
        instruct: String,
        /// Reference WAV for on-the-fly zero-shot voice cloning (Base model only)
        #[arg(long)]
        ref_wav: Option<PathBuf>,
        /// Reference transcript for ICL voice cloning (optional with --ref-wav)
        #[arg(long)]
        ref_text: Option<String>,
        /// Sampling temperature (0 = greedy)
        #[arg(long, default_value_t = 0.9)]
        temperature: f32,
        /// Top-k sampling
        #[arg(long, default_value_t = 50)]
        top_k: usize,
        /// Top-p nucleus sampling
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// Repetition penalty
        #[arg(long, default_value_t = 1.05)]
        repetition_penalty: f32,
        /// Maximum generated 12.5 Hz codec frames (default 2048 = ~163s)
        #[arg(long, default_value_t = 2048)]
        max_tokens: usize,
        /// Random seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of CPU threads (0 = auto)
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Extract a reusable .qvoice pack from a 3-15s reference WAV (requires Base talker GGUF)
    Clone {
        /// Path to Base talker GGUF model (must contain ECAPA-TDNN speaker encoder)
        #[arg(long)]
        talker: PathBuf,
        /// Path to 12Hz speech tokenizer GGUF model (required when --ref-text is provided for ICL)
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Reference WAV audio (3-15s clean speech)
        #[arg(long)]
        reference: PathBuf,
        /// Transcript of the reference audio (enables high-fidelity ICL cloning)
        #[arg(long)]
        ref_text: Option<String>,
        /// Output .qvoice file path
        #[arg(long, short)]
        output: PathBuf,
        /// Voice ID / slug
        #[arg(long)]
        name: Option<String>,
        /// Default language hint
        #[arg(long, default_value = "auto")]
        language: String,
        /// Number of CPU threads (0 = auto)
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
}

#[derive(Serialize)]
struct SpeakerInfoOut {
    name: String,
    kind: String,
    id: Option<i32>,
    dialect: Option<String>,
    voice_file: Option<String>,
}

fn configure_threads(threads: usize) {
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }
}

fn cmd_speakers(talker_path: &Path, voices_dir: Option<&Path>, as_json: bool) -> Result<()> {
    let gguf = GgufFile::open(talker_path)?;
    let model = TalkerModel::load(&gguf)?;
    let has_spk_enc = gguf.has_tensor("spk_enc.conv0.weight");

    let mut list: Vec<SpeakerInfoOut> = model
        .speakers
        .iter()
        .map(|s| SpeakerInfoOut {
            name: s.name.clone(),
            kind: "builtin".to_string(),
            id: Some(s.id),
            dialect: if s.dialect.is_empty() {
                None
            } else {
                Some(s.dialect.clone())
            },
            voice_file: None,
        })
        .collect();

    if let Some(dir) = voices_dir {
        if dir.is_dir() {
            for entry in std::fs::read_dir(dir)? {
                let p = entry?.path();
                if p.extension().and_then(|e| e.to_str()) == Some("qvoice") {
                    if let Ok(pack) = QVoicePack::load(&p) {
                        list.push(SpeakerInfoOut {
                            name: pack.id,
                            kind: pack.kind,
                            id: pack.speaker_id,
                            dialect: pack.dialect,
                            voice_file: Some(p.display().to_string()),
                        });
                    }
                }
            }
        }
    }

    if as_json {
        let payload = serde_json::json!({
            "model_size": model.model_size,
            "model_type": model.model_type,
            "supports_clone": has_spk_enc,
            "languages": model.languages.iter().map(|l| &l.name).collect::<Vec<_>>(),
            "speakers": list,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "Model: {} ({}) | Clone capable: {}",
            model.model_size, model.model_type, has_spk_enc
        );
        println!(
            "Languages ({}): {}",
            model.languages.len(),
            model
                .languages
                .iter()
                .map(|l| l.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!("Speakers ({}):", list.len());
        for s in &list {
            println!(
                "  - {:16} [{}] id={:?} dialect={:?}",
                s.name, s.kind, s.id, s.dialect
            );
        }
    }
    Ok(())
}

fn cmd_clone(
    talker_path: &Path,
    tokenizer_path: Option<&Path>,
    reference_path: &Path,
    ref_text: Option<&str>,
    output_path: &Path,
    name: Option<&str>,
    language: &str,
) -> Result<()> {
    let t0 = Instant::now();
    let talker_gguf = GgufFile::open(talker_path)?;
    let spk_enc = SpeakerEncoder::load_opt(&talker_gguf)?.ok_or_else(|| {
        anyhow::anyhow!(
            "Talker GGUF '{}' does not contain ECAPA-TDNN speaker encoder (use a Base GGUF such as qwen-talker-0.6b-base-Q4_K_M.gguf)",
            talker_path.display()
        )
    })?;

    let wav = read_wav_mono_resampled(reference_path, SAMPLE_RATE)?;
    if wav.len() < CODEC_HOP_LENGTH {
        bail!("Reference audio is too short (< 80 ms)");
    }
    eprintln!(
        "[clone] Loaded reference audio: {:.2}s ({} samples @ 24 kHz)",
        wav.len() as f32 / SAMPLE_RATE as f32,
        wav.len()
    );

    let spk_emb = spk_enc.extract(&wav);
    eprintln!(
        "[clone] Extracted speaker embedding ({}-dim) in {:.2}s",
        spk_emb.len(),
        t0.elapsed().as_secs_f32()
    );

    let mut ref_codes_opt: Option<(Vec<i32>, usize, usize)> = None;
    let ref_text_clean = ref_text
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if ref_text_clean.is_some() {
        let tok_path = tokenizer_path.ok_or_else(|| {
            anyhow::anyhow!(
                "--tokenizer <12hz.gguf> is required when --ref-text is provided for ICL cloning"
            )
        })?;
        let tok_gguf = GgufFile::open(tok_path)?;
        let codec = Codec12Hz::load(&tok_gguf, true)?;
        let (codes, frames) = codec.encode_audio(&wav)?;
        eprintln!("[clone] Encoded {} ICL reference frames (12.5 Hz)", frames);
        ref_codes_opt = Some((codes, 16, frames));
    }

    let slug = name
        .map(|s| s.to_string())
        .or_else(|| {
            output_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "cloned_voice".to_string());

    let talker_file = talker_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    let pack = QVoicePack::new_cloned(
        slug.clone(),
        slug,
        talker_file,
        language.to_string(),
        &spk_emb,
        ref_text_clean,
        ref_codes_opt
            .as_ref()
            .map(|(c, g, t)| (c.as_slice(), *g, *t)),
    );
    pack.save(output_path)?;
    eprintln!(
        "[clone] Saved voice pack to {} ({:.2}s total)",
        output_path.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

impl Backend {
    fn run<T>(
        &mut self,
        stage: &str,
        #[cfg(haidass_mlx)] mlx: impl FnOnce() -> Result<T>,
        cpu: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        #[cfg(haidass_mlx)]
        if *self != Self::Cpu {
            match mlx() {
                Ok(output) => {
                    eprintln!("[synth] {stage} backend=mlx (Metal GPU)");
                    return Ok(output);
                }
                Err(e) if *self == Self::Auto => {
                    eprintln!("[synth] MLX {stage} failed, retrying on CPU: {e:#}");
                    *self = Self::Cpu;
                }
                Err(e) => return Err(e),
            }
        }
        eprintln!("[synth] {stage} backend=cpu");
        cpu()
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_synth(
    talker_path: &Path,
    tokenizer_path: &Path,
    first: Option<(&str, &Path)>,
    speaker: Option<&str>,
    voice_path: Option<&Path>,
    language: &str,
    instruct: &str,
    ref_wav: Option<&Path>,
    ref_text: Option<&str>,
    params: GenParams,
    mut backend: Backend,
    serve_timeout: Option<u64>,
) -> Result<()> {
    #[cfg(not(haidass_mlx))]
    if backend == Backend::Mlx {
        bail!("MLX requires an Apple Silicon macOS build with the mlx feature");
    }
    let t_total = Instant::now();
    let talker_gguf = GgufFile::open(talker_path)?;
    let talker = TalkerModel::load(&talker_gguf)?;
    let tok_gguf = GgufFile::open(tokenizer_path)?;

    let need_encoder = ref_wav.is_some() && ref_text.map(|s| !s.trim().is_empty()).unwrap_or(false);
    let codec = Codec12Hz::load(&tok_gguf, need_encoder)?;
    eprintln!(
        "[synth] Loaded talker ({} {}, hidden={}) + 12Hz codec in {:.2}s",
        talker.model_size,
        talker.model_type,
        talker.hidden,
        t_total.elapsed().as_secs_f32()
    );

    let mut eff_speaker: Option<String> = speaker.map(|s| s.to_string());
    let mut eff_speaker_id: Option<i32> = None;
    let mut eff_lang = language.to_string();
    let mut ref_spk_emb: Option<Vec<f32>> = None;
    let mut eff_ref_text: Option<String> = ref_text.map(|s| s.to_string());
    let mut ref_codes_store: Option<(Vec<i32>, usize)> = None;

    if let Some(vp) = voice_path {
        let pack = QVoicePack::load(vp)?;
        if eff_lang == "auto" && !pack.default_language.is_empty() {
            eff_lang = pack.default_language.clone();
        }
        if pack.kind == "builtin" {
            eff_speaker = pack.speaker_name.clone();
            eff_speaker_id = pack.speaker_id;
        } else if pack.kind == "cloned" {
            ref_spk_emb = pack.decode_speaker_embedding()?;
            if let Some((codes, _g, frames)) = pack.decode_ref_codes()? {
                ref_codes_store = Some((codes, frames));
                if eff_ref_text.is_none() {
                    eff_ref_text = pack.ref_text.clone();
                }
            }
        }
    } else if let Some(rw) = ref_wav {
        let spk_enc = SpeakerEncoder::load_opt(&talker_gguf)?.ok_or_else(|| {
            anyhow::anyhow!("--ref-wav requires a Base talker GGUF with speaker encoder")
        })?;
        let wav = read_wav_mono_resampled(rw, SAMPLE_RATE)?;
        ref_spk_emb = Some(spk_enc.extract(&wav));
        if need_encoder {
            let (codes, frames) = codec.encode_audio(&wav)?;
            ref_codes_store = Some((codes, frames));
        }
    }

    // Everything above (including voice and reference files) is loaded once.
    // Only per-utterance text/output change; the original paths may disappear.
    #[cfg(haidass_mlx)]
    let (mut gpu_talker, mut gpu_codec) = (None, None);
    let mut first_start = first.map(|_| t_total);
    let mut synthesize = |text: &str, output_path: &Path| -> Result<()> {
        let t_total = first_start.take().unwrap_or_else(Instant::now);
        anyhow::ensure!(!text.trim().is_empty(), "Empty utterance text");
        let prompt = talker.build_prompt(
            text,
            &eff_lang,
            instruct,
            eff_speaker.as_deref(),
            eff_speaker_id,
            ref_spk_emb.as_deref(),
            eff_ref_text.as_deref(),
            ref_codes_store.as_ref().map(|(c, t)| (c.as_slice(), *t)),
        )?;

        let t_gen = Instant::now();
        let codes = backend.run(
            "generate",
            #[cfg(haidass_mlx)]
            || {
                if gpu_talker.is_none() {
                    gpu_talker = Some(talker.mlx()?);
                }
                gpu_talker.as_mut().unwrap().generate(&prompt, &params)
            },
            || talker.generate(&prompt, &params),
        )?;
        let gen_sec = t_gen.elapsed().as_secs_f32();
        eprintln!(
            "[synth] Generated {} codec frames ({:.2}s audio) in {:.2}s ({:.2} frames/s)",
            codes.len(),
            codes.len() as f32 / 12.5,
            gen_sec,
            codes.len() as f32 / gen_sec.max(1e-6)
        );

        if codes.is_empty() {
            bail!("Talker emitted EOS immediately (0 audio frames)");
        }

        // For ICL cloning, prepend up to left_ctx reference frames so causal conv/attn onset matches reference
        let t_dec = Instant::now();
        let mut seed_frames = 0usize;
        let mut dec_input: Vec<[i32; 16]> = Vec::new();
        if let Some((rcodes, t_ref)) = &ref_codes_store {
            let left_ctx = 2 * codec.tfm_sliding_window;
            seed_frames = (*t_ref).min(left_ctx);
            let start = t_ref - seed_frames;
            dec_input.reserve(seed_frames + codes.len());
            for t in start..*t_ref {
                let mut f = [0i32; 16];
                for g in 0..16 {
                    f[g] = rcodes[g * t_ref + t];
                }
                dec_input.push(f);
            }
            dec_input.extend_from_slice(&codes);
        } else {
            dec_input = codes;
        }

        let mut audio = backend.run(
            "decode",
            #[cfg(haidass_mlx)]
            || {
                if gpu_codec.is_none() {
                    gpu_codec = Some(codec.mlx()?);
                }
                gpu_codec.as_mut().unwrap().decode(&dec_input)
            },
            || Ok(codec.decode_codes(&dec_input)),
        )?;
        if seed_frames > 0 {
            let skip = seed_frames * CODEC_HOP_LENGTH;
            if skip < audio.len() {
                audio.drain(0..skip);
            }
        }
        let dec_sec = t_dec.elapsed().as_secs_f32();

        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        write_wav_pcm16(output_path, &audio, SAMPLE_RATE)?;
        let dur = audio.len() as f32 / SAMPLE_RATE as f32;
        let total_sec = t_total.elapsed().as_secs_f32();
        eprintln!(
            "[synth] Decoded {:.2}s WAV in {:.2}s -> {} (total {:.2}s, RTF {:.2}x)",
            dur,
            dec_sec,
            output_path.display(),
            total_sec,
            total_sec / dur.max(1e-6)
        );
        Ok(())
    };
    if let Some(timeout) = serve_timeout {
        serve::run(first, timeout, synthesize)
    } else {
        let (text, output) = first.expect("clap requires --text and --output");
        synthesize(text, output)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Speakers {
            talker,
            voices_dir,
            json,
        } => cmd_speakers(&talker, voices_dir.as_deref(), json),
        Commands::Synth {
            backend,
            serve,
            idle_timeout,
            talker,
            tokenizer,
            text,
            output,
            speaker,
            voice,
            language,
            instruct,
            ref_wav,
            ref_text,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            max_tokens,
            seed,
            threads,
        } => {
            configure_threads(threads);
            let params = GenParams {
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                subtalker_temperature: temperature,
                subtalker_top_k: top_k,
                subtalker_top_p: top_p,
                max_new_tokens: max_tokens,
                seed,
            };
            cmd_synth(
                &talker,
                &tokenizer,
                text.as_deref().zip(output.as_deref()),
                speaker.as_deref(),
                voice.as_deref(),
                &language,
                &instruct,
                ref_wav.as_deref(),
                ref_text.as_deref(),
                params,
                backend,
                serve.then_some(idle_timeout),
            )
        }
        Commands::Clone {
            talker,
            tokenizer,
            reference,
            ref_text,
            output,
            name,
            language,
            threads,
        } => {
            configure_threads(threads);
            cmd_clone(
                &talker,
                tokenizer.as_deref(),
                &reference,
                ref_text.as_deref(),
                &output,
                name.as_deref(),
                &language,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synth_requires_a_pair_unless_serving() {
        let parse = |extra: &[&str]| {
            Cli::try_parse_from(
                ["tts", "synth", "--talker", "model", "--tokenizer", "codec"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
            .is_ok()
        };
        assert!(!parse(&[]));
        assert!(parse(&["--serve"]));
        assert!(!parse(&["--serve", "--text", "hello"]));
        assert!(!parse(&["--serve", "--output", "test.wav"]));
        assert!(parse(&["--text", "hello", "--output", "test.wav"]));
        assert!(parse(&[
            "--serve", "--text", "hello", "--output", "test.wav"
        ]));
        assert!(!parse(&["--serve", "--idle-timeout", "0"]));
        assert!(!parse(&["--serve", "--backend", "other"]));
    }

    #[cfg(haidass_mlx)]
    #[test]
    fn only_auto_retries_on_cpu() {
        let mut backend = Backend::Auto;
        let output = backend.run("test", || bail!("no GPU"), || Ok(42)).unwrap();
        assert_eq!(output, 42);
        assert_eq!(backend, Backend::Cpu);
        assert!(backend.run("test", || unreachable!(), || Ok(())).is_ok());
        let result: Result<()> = Backend::Mlx.run("test", || bail!("no GPU"), || unreachable!());
        assert!(result.is_err());
    }
}
