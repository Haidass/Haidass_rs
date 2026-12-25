//! Clean-room model loading, tokenizer, text normalization, duration layout,
//! PyTorch ZIP/Pickle reader, and audio/latent I/O for Irodori-TTS v5.

pub mod audio;
pub mod config;
pub mod duration_units;
pub mod pth;
pub mod safetensors_loader;
pub mod text;
pub mod zh_g2p;

pub use audio::{
    coerce_latent_layout, evaluate_audio_qc, find_flattening_point, format_srt_timestamp,
    is_irospk_path, load_precomputed_latent, load_reference_wav_48k, normalize_loudness_48k,
    read_irospk, read_wav_mono, render_srt, resample_mono, stitch_dialogue_segments, write_irospk,
    write_wav_pcm16, AudioQcReport, DialogueAudioSegment, DialogueTimingCue, IroSpeakerMeta,
    IROSPK_MAGIC,
};
pub use config::{
    build_meanflow_schedule, build_pdd_schedule, build_rf_schedule, CfgGuidance, FlowMode,
    ModelConfig, SamplingRequest, TextBackboneConfig, FRAMES_PER_SECOND, HOP_LENGTH, SAMPLE_RATE,
    V5_SPECIAL_TOKENS,
};
pub use duration_units::{build_duration_token_layout, DurationTokenLayout};
pub use pth::{PtArchive, PtArchiveReader, PtDType, PtTensorDesc};
pub use safetensors_loader::{
    LogicalWeight, OwnedLogicalWeight, SafeTensorsCheckpoint, TensorMeta, WeightDType,
};
pub use text::{
    normalize_text, split_long_text, strip_annotation_tags, tag_dropout_text, IrodoriTokenizer,
};
pub use zh_g2p::{
    detect_auto_lang, init_zh_g2p, load_zh_user_dict, prepare_transcript_text, zh_to_pinyin,
    G2pMode, TextLang, ZhG2p,
};
