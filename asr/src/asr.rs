use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};

use crate::align::RawTimedToken;

pub const MODEL_SAMPLE_RATE: u32 = 16_000;
const MIN_SAMPLE_RATE: u32 = 8_000;
const MAX_SAMPLE_RATE: u32 = 48_000;

pub fn validate_sample_rate(sample_rate: u32) -> Result<()> {
    ensure!(
        (MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate),
        "sample rate must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz"
    );
    Ok(())
}

pub fn open_model(
    model_dir: &Path,
    threads: u8,
    hotwords_file: Option<&Path>,
) -> Result<OnlineRecognizer> {
    let model_file = |name: &str| {
        let path = model_dir.join(name);
        let metadata = fs::metadata(&path)
            .with_context(|| format!("cannot find model file {}", path.display()))?;
        ensure!(
            metadata.is_file() && metadata.len() > 0,
            "empty or invalid model file: {}",
            path.display()
        );
        path.into_os_string()
            .into_string()
            .map_err(|path| anyhow!("model path must be UTF-8: {}", path.to_string_lossy()))
    };

    let mut config = OnlineRecognizerConfig::default();
    config.model_config.transducer.encoder = Some(model_file("encoder.int8.onnx")?);
    config.model_config.transducer.decoder = Some(model_file("decoder.onnx")?);
    config.model_config.transducer.joiner = Some(model_file("joiner.int8.onnx")?);
    let tokens_path = model_file("tokens.txt")?;
    config.model_config.tokens = Some(tokens_path.clone());
    config.model_config.model_type = Some("zipformer2".into());
    config.model_config.num_threads = i32::from(threads);
    config.enable_endpoint = true;
    config.rule1_min_trailing_silence = 2.4;
    config.rule2_min_trailing_silence = 1.2;
    config.rule3_min_utterance_length = 30.0;
    config.decoding_method = Some("greedy_search".into());

    if let Some(path) = hotwords_file {
        let hotwords = fs::read_to_string(path)
            .with_context(|| format!("cannot read UTF-8 hotwords from {}", path.display()))?;
        ensure!(
            !hotwords.trim_ascii().is_empty(),
            "hotwords file must contain at least one token sequence"
        );
        let tokens = fs::read_to_string(tokens_path).context("cannot read model token table")?;
        let vocabulary: HashSet<_> = tokens
            .lines()
            .filter_map(|line| line.split_ascii_whitespace().next())
            .collect();
        for (index, line) in hotwords.lines().enumerate() {
            let line = line.trim_ascii();
            ensure!(
                line.is_empty()
                    || (line.starts_with('▁')
                        && line
                            .split_ascii_whitespace()
                            .all(|token| vocabulary.contains(token))),
                "hotwords line {} must start with a word-start piece (▁) and use model tokens",
                index + 1
            );
        }
        config.decoding_method = Some("modified_beam_search".into());
        config.max_active_paths = 4;
        config.hotwords_score = 1.5;
        config.hotwords_buf = Some(hotwords.into_bytes());
    }

    OnlineRecognizer::create(&config)
        .ok_or_else(|| anyhow!("failed to initialize X-ASR in {}", model_dir.display()))
}

pub struct Utterance<'a> {
    // The borrow also keeps the native recognizer alive until its stream is dropped.
    recognizer: &'a OnlineRecognizer,
    stream: OnlineStream,
    sample_rate: u32,
    samples: usize,
    committed: String,
    draft: String,
    committed_tokens: Vec<RawTimedToken>,
    draft_tokens: Vec<RawTimedToken>,
}

impl<'a> Utterance<'a> {
    pub fn new(recognizer: &'a OnlineRecognizer, sample_rate: u32) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        Ok(Self {
            recognizer,
            stream: recognizer.create_stream(),
            sample_rate,
            samples: 0,
            committed: String::new(),
            draft: String::new(),
            committed_tokens: Vec::new(),
            draft_tokens: Vec::new(),
        })
    }

    pub fn audio_seconds(&self) -> f64 {
        self.samples as f64 / f64::from(self.sample_rate)
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<bool> {
        self.samples += samples.len();
        self.stream
            .accept_waveform(self.sample_rate as i32, samples);
        let mut changed = false;
        while self.recognizer.is_ready(&self.stream) {
            self.recognizer.decode(&self.stream);
            if self.recognizer.is_endpoint(&self.stream) {
                self.update_draft()?;
                if !self.draft.is_empty() {
                    self.commit_draft();
                    changed = true;
                }
                self.recognizer.reset(&self.stream);
            } else {
                changed |= self.update_draft()?;
            }
        }
        Ok(changed)
    }

    pub fn stable_prefix(&self) -> &str {
        &self.committed
    }

    pub fn text(&self) -> Cow<'_, str> {
        if self.committed.is_empty() {
            Cow::Borrowed(&self.draft)
        } else if self.draft.is_empty() {
            Cow::Borrowed(&self.committed)
        } else {
            let mut text = self.committed.clone();
            append_segment(&mut text, &self.draft);
            Cow::Owned(text)
        }
    }

    pub fn finish(self) -> Result<String> {
        Ok(self.finish_with_tokens()?.0)
    }

    pub fn finish_with_tokens(mut self) -> Result<(String, Vec<RawTimedToken>)> {
        if self.samples != 0 {
            // Supply the final encoder chunk and feature lookahead even if the
            // caller stops immediately after the last spoken sound.
            let tail = vec![0.0; (self.sample_rate * 4 / 5) as usize];
            self.stream.accept_waveform(self.sample_rate as i32, &tail);
            self.stream.input_finished();
            if self.recognizer.is_ready(&self.stream) {
                while self.recognizer.is_ready(&self.stream) {
                    self.recognizer.decode(&self.stream);
                }
                self.update_draft()?;
            }
            self.commit_draft();
        }
        Ok((self.committed, self.committed_tokens))
    }

    fn update_draft(&mut self) -> Result<bool> {
        let result = self
            .recognizer
            .get_result(&self.stream)
            .context("ASR returned an unreadable result")?;
        let text = result.text.trim();
        let seg_start = f64::from(result.start_time.unwrap_or(0.0));
        self.draft_tokens.clear();
        if let Some(timestamps) = result.timestamps {
            for (token, ts) in result.tokens.into_iter().zip(timestamps.into_iter()) {
                self.draft_tokens.push(RawTimedToken {
                    token,
                    timestamp: seg_start + f64::from(ts),
                });
            }
        }
        if text == self.draft {
            return Ok(false);
        }
        self.draft.clear();
        self.draft.push_str(text);
        Ok(true)
    }

    fn commit_draft(&mut self) {
        append_segment(&mut self.committed, &self.draft);
        self.draft.clear();
        self.committed_tokens.append(&mut self.draft_tokens);
    }
}

fn append_segment(text: &mut String, segment: &str) {
    if !text.is_empty() && !segment.is_empty() {
        text.push(' ');
    }
    text.push_str(segment);
}
