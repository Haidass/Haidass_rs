//! One local worker per provider account. NDJSON on stdin/stdout, no open ports.
use anyhow::{bail, ensure, Context, Result};
use iro_cpu::{select_backend, CpuEngineOptions, CpuIrodoriEngine};
use iro_model::{
    detect_auto_lang, split_long_text, write_wav_pcm16, FlowMode, SamplingRequest, TextLang,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Voice {
    reference: Option<PathBuf>,
    voice_caption: Option<String>,
    style_caption: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    checkpoint: PathBuf,
    codec: PathBuf,
    tokenizer: PathBuf,
    distilled_decoder: Option<PathBuf>,
    fast_decoder: Option<PathBuf>,
    backend: Option<String>,
    language: Option<TextLang>,
    threads: Option<usize>,
    steps: Option<usize>,
    speed: Option<f32>,
    seed: Option<u64>,
    default_voice: Option<String>,
    #[serde(default)]
    voices: BTreeMap<String, Voice>,
    #[serde(default)]
    low_ram: bool,
    idle_seconds: Option<u64>,
    // Optional language-specific checkpoint. Only one model stays resident.
    zh_checkpoint: Option<PathBuf>,
    ja_checkpoint: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    text: String,
    output: PathBuf,
    voice: Option<String>,
    speed: Option<f32>,
    language: Option<TextLang>,
    instructions: Option<String>,
}

impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            (1..=128).contains(&self.threads.unwrap_or(1)),
            "threads must be 1..128"
        );
        ensure!(
            (1..=64).contains(&self.steps.unwrap_or(4)),
            "steps must be 1..64"
        );
        ensure!(
            (0.5..=2.).contains(&self.speed.unwrap_or(1.)),
            "speed must be 0.5..2"
        );
        ensure!(
            (10..=3600).contains(&self.idle_seconds.unwrap_or(180)),
            "idle_seconds must be 10..3600"
        );
        ensure!(
            self.distilled_decoder.is_none() || self.fast_decoder.is_none(),
            "choose just one decoder"
        );
        ensure!(
            matches!(
                self.backend.as_deref().unwrap_or("auto"),
                "auto" | "mlx" | "cpu"
            ),
            "unknown backend"
        );
        if let Some(key) = &self.default_voice {
            ensure!(self.voices.contains_key(key), "unknown default_voice {key}");
        }
        for (id, voice) in &self.voices {
            ensure!(
                !id.trim().is_empty() && id != "default",
                "empty or reserved voice ID"
            );
            ensure!(
                voice.voice_caption.is_none() || voice.reference.is_none(),
                "choose a reference or voice_caption"
            );
        }
        Ok(())
    }

    fn checkpoint_for(&self, lang: TextLang) -> &Path {
        match lang {
            TextLang::Ja => self.ja_checkpoint.as_ref(),
            TextLang::Zh => self.zh_checkpoint.as_ref(),
            _ => None,
        }
        .unwrap_or(&self.checkpoint)
    }

    fn prepare(&self, req: &Request) -> Result<SamplingRequest> {
        ensure!(
            !req.text.trim().is_empty() && req.text.chars().count() <= 4096,
            "expected 1..4096 characters"
        );
        let voice = req
            .voice
            .as_deref()
            .filter(|s| !s.is_empty() && *s != "default")
            .or(self.default_voice.as_deref());
        let mut language = req.language.or(self.language).unwrap_or(TextLang::Auto);
        if language == TextLang::Auto {
            language = detect_auto_lang(&req.text);
        }
        let speed = req.speed.unwrap_or(1.);
        ensure!((0.5..=2.).contains(&speed), "speed must be 0.5..2");
        let mut r = SamplingRequest {
            text_lang: language,
            num_steps: self.steps,
            duration_scale: 1. / (speed * self.speed.unwrap_or(1.)).clamp(0.5, 2.),
            seed: self.seed.unwrap_or(42),
            max_ref_seconds: 30.,
            ..Default::default()
        };
        if let Some(key) = voice {
            let v = self
                .voices
                .get(key)
                .with_context(|| format!("unknown voice ID {key}"))?;
            if let Some(p) = &v.reference {
                match p
                    .extension()
                    .and_then(|v| v.to_str())
                    .unwrap_or("")
                    .to_lowercase()
                    .as_str()
                {
                    "wav" => r.ref_wavs.push(p.clone()),
                    "irospk" => r.ref_latents.push(p.clone()),
                    _ => bail!("expected .wav or .irospk reference"),
                }
            }
            r.voice_caption.clone_from(&v.voice_caption);
            r.style_caption.clone_from(&v.style_caption);
        }
        if let Some(s) = req.instructions.as_ref().filter(|s| !s.trim().is_empty()) {
            r.style_caption = Some(s.clone());
        }
        Ok(r)
    }
}

struct Worker {
    config: Config,
    backend: &'static str,
    loaded: Option<(PathBuf, CpuIrodoriEngine)>,
}

impl Worker {
    fn synth(&mut self, req: Request) -> Result<Value> {
        let cfg = &self.config;
        let mut r = cfg.prepare(&req)?;
        let path = cfg.checkpoint_for(r.text_lang);
        if self.loaded.as_ref().map(|(p, _)| p.as_path()) != Some(path) {
            self.loaded = None;
            let opts = CpuEngineOptions {
                threads: cfg.threads,
                low_ram: cfg.low_ram,
                distilled_decoder: cfg.distilled_decoder.clone(),
                fast_decoder: cfg.fast_decoder.clone(),
                ..Default::default()
            };
            let (engine, _) = CpuIrodoriEngine::open(path, &cfg.codec, &cfg.tokenizer, opts)?;
            self.loaded = Some((path.to_owned(), engine));
        }
        let engine = &mut self.loaded.as_mut().unwrap().1;
        ensure!(
            engine.flow_mode() != FlowMode::MeanFlow || r.voice_caption.is_none(),
            "MeanFlow does not support voice_caption, use a reference"
        );
        let rate = engine.sample_rate();
        let mut audio = Vec::new();
        for segment in split_long_text(&req.text, 72) {
            r.text = segment;
            let result = engine.synthesize(&r, None, None)?;
            let samples = &result.candidates.first().context("no candidate")?.audio;
            ensure!(
                !samples.is_empty() && samples.iter().all(|x| x.is_finite()),
                "invalid audio"
            );
            if !audio.is_empty() {
                audio.resize(audio.len() + rate as usize / 8, 0.);
            }
            audio.extend_from_slice(samples);
        }
        ensure!(audio.iter().any(|x| x.abs() > 0.0001), "silent audio");
        write_wav_pcm16(&req.output, &audio, rate)?;
        Ok(json!({"ok":true,"backend":self.backend,"sample_rate":rate,"samples":audio.len()}))
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--version" {
        println!("haidass-irodori-tts {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.len() == 2 && args[0] == "--probe" {
        println!(
            "{}",
            json!({"backend":select_backend(args[1].to_str().context("backend")?)?})
        );
        return Ok(());
    }
    ensure!(
        args.len() == 3 && (args[0] == "serve" || args[0] == "check") && args[1] == "--config",
        "usage: haidass-irodori-tts serve|check --config irodori.json | --probe auto|cpu|mlx"
    );
    let path = fs::canonicalize(&args[2])?;
    let config: Config = serde_json::from_slice(&fs::read(&path)?)?;
    config.validate()?;
    env::set_current_dir(path.parent().unwrap())?;
    let backend = select_backend(config.backend.as_deref().unwrap_or("auto"))?;
    if args[0] == "check" {
        println!("{}", json!({"ok":true,"backend":backend}));
        return Ok(());
    }
    let mut worker = Worker {
        config,
        backend,
        loaded: None,
    };
    for line in io::stdin().lock().lines() {
        let line = line?;
        let result = serde_json::from_str(&line)
            .map_err(anyhow::Error::from)
            .and_then(|r| worker.synth(r));
        println!(
            "{}",
            result.unwrap_or_else(|e| json!({"ok":false,"error":format!("{e:#}")}))
        );
        io::stdout().flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Config {
        serde_json::from_value(json!({"checkpoint":"mf", "codec":"codec", "tokenizer":"tokenizer", "zh_checkpoint":"zh", "default_voice":"reader", "voices":{"reader":{"reference":"voice.irospk","style_caption":"calm"}}})).unwrap()
    }
    #[test]
    fn language_voice_and_speed() {
        let c = config();
        c.validate().unwrap();
        let mut req: Request =
            serde_json::from_value(json!({"text":"你好", "output":"a.wav","speed":2})).unwrap();
        let r = c.prepare(&req).unwrap();
        assert_eq!(c.checkpoint_for(r.text_lang), Path::new("zh"));
        assert_eq!(r.duration_scale, 0.5);
        assert_eq!(r.ref_latents, vec![PathBuf::from("voice.irospk")]);
        assert_eq!(r.style_caption.as_deref(), Some("calm"));
        req.text = "こんにちは".into();
        assert_eq!(c.prepare(&req).unwrap().text_lang, TextLang::Ja);
        req.voice = Some("../unknown.wav".into());
        assert!(c.prepare(&req).is_err());
    }
    #[test]
    fn invalid_settings_fail_early() {
        let mut c = config();
        c.steps = Some(0);
        assert!(c.validate().is_err());
        assert!(select_backend("typo").is_err());
    }
}
