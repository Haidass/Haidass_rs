use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Unified `.qvoice` voice pack format supporting both built-in speakers (CustomVoice / community fine-tunes)
/// and zero-shot cloned voices (Base speaker embedding + optional ICL reference codec tokens).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QVoicePack {
    pub schema_version: u32,
    pub id: String,
    pub display_name: String,
    /// "builtin" or "cloned"
    pub kind: String,
    /// Recommended talker GGUF filename (optional hint for Umeko Provider / CLI)
    #[serde(default)]
    pub talker_file: Option<String>,
    /// Default synthesis language ("auto", "chinese", "english", "japanese", ...)
    #[serde(default = "default_lang")]
    pub default_language: String,

    // --- Built-in speaker fields ---
    #[serde(default)]
    pub speaker_name: Option<String>,
    #[serde(default)]
    pub speaker_id: Option<i32>,
    #[serde(default)]
    pub dialect: Option<String>,

    // --- Cloned voice fields ---
    #[serde(default)]
    pub speaker_dim: Option<usize>,
    /// Little-endian f32 speaker embedding encoded in base64
    #[serde(default)]
    pub speaker_embedding_b64: Option<String>,
    /// Reference transcript for ICL cloning (optional; omit for x-vector-only cloning)
    #[serde(default)]
    pub ref_text: Option<String>,
    /// Number of 12.5 Hz reference frames
    #[serde(default)]
    pub ref_codes_frames: Option<usize>,
    /// Number of codebooks (16)
    #[serde(default)]
    pub ref_codes_groups: Option<usize>,
    /// Little-endian i32 `[groups, frames]` row-major encoded in base64
    #[serde(default)]
    pub ref_codes_b64: Option<String>,
}

fn default_lang() -> String {
    "auto".to_string()
}

impl QVoicePack {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read voice pack {}", path.display()))?;
        let pack: Self = serde_json::from_str(&text)
            .with_context(|| format!("Invalid .qvoice JSON in {}", path.display()))?;
        Ok(pack)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path, text)?;
        Ok(())
    }

    pub fn new_cloned(
        id: String,
        display_name: String,
        talker_file: Option<String>,
        default_language: String,
        speaker_emb: &[f32],
        ref_text: Option<String>,
        ref_codes: Option<(&[i32], usize, usize)>,
    ) -> Self {
        let emb_bytes: &[u8] = bytemuck::cast_slice(speaker_emb);
        let (frames, groups, codes_b64) = match ref_codes {
            Some((codes, g, t)) => {
                let cbytes: &[u8] = bytemuck::cast_slice(codes);
                (Some(t), Some(g), Some(B64.encode(cbytes)))
            }
            None => (None, None, None),
        };
        Self {
            schema_version: 1,
            id,
            display_name,
            kind: "cloned".to_string(),
            talker_file,
            default_language,
            speaker_name: None,
            speaker_id: None,
            dialect: None,
            speaker_dim: Some(speaker_emb.len()),
            speaker_embedding_b64: Some(B64.encode(emb_bytes)),
            ref_text,
            ref_codes_frames: frames,
            ref_codes_groups: groups,
            ref_codes_b64: codes_b64,
        }
    }

    pub fn decode_speaker_embedding(&self) -> Result<Option<Vec<f32>>> {
        let Some(b64) = &self.speaker_embedding_b64 else {
            return Ok(None);
        };
        let bytes = B64.decode(b64)?;
        if bytes.len() % 4 != 0 {
            bail!("Invalid speaker_embedding_b64 byte length {}", bytes.len());
        }
        let mut out = vec![0.0f32; bytes.len() / 4];
        for (i, c) in bytes.chunks_exact(4).enumerate() {
            out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(Some(out))
    }

    pub fn decode_ref_codes(&self) -> Result<Option<(Vec<i32>, usize, usize)>> {
        let Some(b64) = &self.ref_codes_b64 else {
            return Ok(None);
        };
        let frames = self.ref_codes_frames.unwrap_or(0);
        let groups = self.ref_codes_groups.unwrap_or(16);
        let bytes = B64.decode(b64)?;
        if bytes.len() != frames * groups * 4 {
            bail!(
                "ref_codes_b64 size mismatch: got {} bytes, expected {}",
                bytes.len(),
                frames * groups * 4
            );
        }
        let mut out = vec![0i32; frames * groups];
        for (i, c) in bytes.chunks_exact(4).enumerate() {
            out[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(Some((out, groups, frames)))
    }
}
