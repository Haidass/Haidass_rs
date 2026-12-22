use crate::bpe::BpeTokenizer;
use crate::gguf::{GgufFile, MatrixView};
use crate::nn::{gqa_attn_single, rms_norm_inplace, rms_norm_into, rope_neox_1d_inplace, silu};
use crate::sampling::{Rng, apply_suppress, sample_top_k_p};
use anyhow::{Result, bail};

#[derive(Debug, Clone)]
pub struct SpeakerEntry {
    pub name: String,
    pub id: i32,
    pub dialect: String,
}

#[derive(Debug, Clone)]
pub struct LanguageEntry {
    pub name: String,
    pub id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct CodecSpecials {
    pub pad_id: i32,
    pub bos_id: i32,
    pub eos_id: i32,
    pub think_id: i32,
    pub nothink_id: i32,
    pub think_bos_id: i32,
    pub think_eos_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct TextSpecials {
    pub im_start_id: i32,
    pub im_end_id: i32,
    pub tts_pad_id: i32,
    pub tts_bos_id: i32,
    pub tts_eos_id: i32,
}

struct Qwen3Layer<'a> {
    input_norm: Vec<f32>,
    q_w: MatrixView<'a>,
    k_w: MatrixView<'a>,
    v_w: MatrixView<'a>,
    o_w: MatrixView<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    gate_w: MatrixView<'a>,
    up_w: MatrixView<'a>,
    down_w: MatrixView<'a>,
}

struct CodePredictor<'a> {
    hidden: usize,
    n_layers: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    hd: usize,
    ffn: usize,
    vocab: usize,
    rope_theta: f32,
    eps: f32,
    mtp_proj_w: Option<MatrixView<'a>>,
    mtp_proj_b: Option<Vec<f32>>,
    codec_embds: Vec<MatrixView<'a>>, // 15 tables, [vocab, talker_hidden]
    lm_heads: Vec<MatrixView<'a>>,    // 15 heads, [vocab, cp_hidden]
    layers: Vec<Qwen3Layer<'a>>,
    norm_w: Vec<f32>,
}

pub struct TalkerModel<'a> {
    pub model_size: String,
    pub model_type: String,
    pub num_code_groups: usize,
    pub hidden: usize,
    pub text_hidden: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub hd: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,

    pub codec_specials: CodecSpecials,
    pub text_specials: TextSpecials,
    pub languages: Vec<LanguageEntry>,
    pub speakers: Vec<SpeakerEntry>,
    pub tokenizer: BpeTokenizer,

    text_embd: MatrixView<'a>,
    text_proj_fc1_w: MatrixView<'a>,
    text_proj_fc1_b: Vec<f32>,
    text_proj_fc2_w: MatrixView<'a>,
    text_proj_fc2_b: Vec<f32>,
    codec_embd: MatrixView<'a>,
    codec_head: MatrixView<'a>,
    layers: Vec<Qwen3Layer<'a>>,
    norm_w: Vec<f32>,

    cp: CodePredictor<'a>,
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            max_new_tokens: 2048,
            seed: 42,
        }
    }
}

pub struct PromptData {
    pub input_embed: Vec<f32>, // [T_ctx, hidden]
    pub t_ctx: usize,
    pub trailing_text_hidden: Vec<f32>, // [T_trailing, hidden]
    pub t_trailing: usize,
    pub tts_pad_embed: Vec<f32>, // [hidden]
}

struct KvCache {
    k: Vec<Vec<f32>>, // [n_layers][max_seq * kv_dim]
    v: Vec<Vec<f32>>,
    cur_len: usize,
}

impl KvCache {
    fn new(n_layers: usize, kv_dim: usize, max_seq: usize) -> Self {
        Self {
            k: (0..n_layers).map(|_| vec![0.0f32; max_seq * kv_dim]).collect(),
            v: (0..n_layers).map(|_| vec![0.0f32; max_seq * kv_dim]).collect(),
            cur_len: 0,
        }
    }

    fn reset(&mut self) {
        self.cur_len = 0;
    }
}

impl<'a> TalkerModel<'a> {
    pub fn load(gguf: &'a GgufFile) -> Result<Self> {
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        if arch != "qwen3-tts" {
            bail!(
                "Expected GGUF general.architecture='qwen3-tts', got '{}'",
                arch
            );
        }

        let model_size = gguf
            .get_str("qwen3-tts.model_size")
            .unwrap_or("unknown")
            .to_string();
        let model_type = gguf
            .get_str("qwen3-tts.model_type")
            .unwrap_or("unknown")
            .to_string();
        let num_code_groups = gguf.get_u32("qwen3-tts.num_code_groups")? as usize;

        let hidden = gguf.get_u32("qwen3-tts.talker.embedding_length")? as usize;
        let text_hidden = gguf.get_u32("qwen3-tts.talker.text_hidden_size")? as usize;
        let n_layers = gguf.get_u32("qwen3-tts.talker.block_count")? as usize;
        let n_q_heads = gguf.get_u32("qwen3-tts.talker.attention.head_count")? as usize;
        let n_kv_heads = gguf.get_u32("qwen3-tts.talker.attention.head_count_kv")? as usize;
        let hd = gguf.get_u32("qwen3-tts.talker.attention.key_length")? as usize;
        let ffn = gguf.get_u32("qwen3-tts.talker.feed_forward_length")? as usize;
        let vocab = gguf.get_u32("qwen3-tts.talker.vocab_size")? as usize;
        let rope_theta = gguf.get_f32("qwen3-tts.talker.rope.freq_base")?;
        let eps = gguf.get_f32("qwen3-tts.talker.attention.layer_norm_rms_epsilon")?;

        let codec_specials = CodecSpecials {
            pad_id: gguf.get_u32("qwen3-tts.codec.pad_id")? as i32,
            bos_id: gguf.get_u32("qwen3-tts.codec.bos_id")? as i32,
            eos_id: gguf.get_u32("qwen3-tts.codec.eos_id")? as i32,
            think_id: gguf.get_u32("qwen3-tts.codec.think_id")? as i32,
            nothink_id: gguf.get_u32("qwen3-tts.codec.nothink_id")? as i32,
            think_bos_id: gguf.get_u32("qwen3-tts.codec.think_bos_id")? as i32,
            think_eos_id: gguf.get_u32("qwen3-tts.codec.think_eos_id")? as i32,
        };
        let text_specials = TextSpecials {
            im_start_id: gguf.get_u32("qwen3-tts.text.im_start_id")? as i32,
            im_end_id: gguf.get_u32("qwen3-tts.text.im_end_id")? as i32,
            tts_pad_id: gguf.get_u32("qwen3-tts.text.tts_pad_id")? as i32,
            tts_bos_id: gguf.get_u32("qwen3-tts.text.tts_bos_id")? as i32,
            tts_eos_id: gguf.get_u32("qwen3-tts.text.tts_eos_id")? as i32,
        };

        let mut languages = Vec::new();
        if let (Some(names), Some(ids)) = (
            gguf.get_arr_str("qwen3-tts.codec.language_names"),
            gguf.get_arr_u32("qwen3-tts.codec.language_ids"),
        ) {
            for (n, &id) in names.iter().zip(ids.iter()) {
                languages.push(LanguageEntry {
                    name: n.clone(),
                    id: id as i32,
                });
            }
        }

        let mut speakers = Vec::new();
        if let (Some(names), Some(ids)) = (
            gguf.get_arr_str("qwen3-tts.codec.speaker_names"),
            gguf.get_arr_u32("qwen3-tts.codec.speaker_ids"),
        ) {
            let dialects = gguf.get_arr_str("qwen3-tts.codec.speaker_dialects");
            for (i, (n, &id)) in names.iter().zip(ids.iter()).enumerate() {
                let d = dialects
                    .and_then(|ds| ds.get(i))
                    .cloned()
                    .unwrap_or_default();
                speakers.push(SpeakerEntry {
                    name: n.clone(),
                    id: id as i32,
                    dialect: d,
                });
            }
        }

        let tokenizer = BpeTokenizer::from_gguf(gguf)?;

        let text_embd = gguf.matrix_view("talker.text_embd.weight")?;
        let text_proj_fc1_w = gguf.matrix_view("talker.text_proj.fc1.weight")?;
        let text_proj_fc1_b = gguf.load_f32("talker.text_proj.fc1.bias")?;
        let text_proj_fc2_w = gguf.matrix_view("talker.text_proj.fc2.weight")?;
        let text_proj_fc2_b = gguf.load_f32("talker.text_proj.fc2.bias")?;
        let codec_embd = gguf.matrix_view("talker.codec_embd.weight")?;
        let codec_head = gguf.matrix_view("talker.codec_head.weight")?;
        let norm_w = gguf.load_f32("talker.output_norm.weight")?;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(load_qwen3_layer(gguf, &format!("talker.blk.{}", l))?);
        }

        // Load 5-layer Code Predictor
        let cp_hidden = gguf.get_u32("qwen3-tts.code_pred.embedding_length")? as usize;
        let cp_n_layers = gguf.get_u32("qwen3-tts.code_pred.block_count")? as usize;
        let cp_q_heads =
            gguf.get_u32("qwen3-tts.code_pred.attention.head_count")? as usize;
        let cp_kv_heads =
            gguf.get_u32("qwen3-tts.code_pred.attention.head_count_kv")? as usize;
        let cp_hd = gguf.get_u32("qwen3-tts.code_pred.attention.key_length")? as usize;
        let cp_ffn = gguf.get_u32("qwen3-tts.code_pred.feed_forward_length")? as usize;
        let cp_vocab = gguf.get_u32("qwen3-tts.code_pred.vocab_size")? as usize;
        let cp_rope_theta = gguf.get_f32("qwen3-tts.code_pred.rope.freq_base")?;
        let cp_eps =
            gguf.get_f32("qwen3-tts.code_pred.attention.layer_norm_rms_epsilon")?;

        let mtp_proj_w = if gguf.has_tensor("code_pred.mtp_proj.weight") {
            Some(gguf.matrix_view("code_pred.mtp_proj.weight")?)
        } else {
            None
        };
        let mtp_proj_b = if gguf.has_tensor("code_pred.mtp_proj.bias") {
            Some(gguf.load_f32("code_pred.mtp_proj.bias")?)
        } else {
            None
        };

        let n_acoustic = num_code_groups - 1;
        let mut cp_embds = Vec::with_capacity(n_acoustic);
        let mut cp_heads = Vec::with_capacity(n_acoustic);
        for g in 0..n_acoustic {
            cp_embds.push(gguf.matrix_view(&format!("code_pred.codec_embd.{}.weight", g))?);
            cp_heads.push(gguf.matrix_view(&format!("code_pred.lm_head.{}.weight", g))?);
        }
        let mut cp_layers = Vec::with_capacity(cp_n_layers);
        for l in 0..cp_n_layers {
            cp_layers.push(load_qwen3_layer(gguf, &format!("code_pred.blk.{}", l))?);
        }
        let cp_norm_w = gguf.load_f32("code_pred.output_norm.weight")?;

        let cp = CodePredictor {
            hidden: cp_hidden,
            n_layers: cp_n_layers,
            n_q_heads: cp_q_heads,
            n_kv_heads: cp_kv_heads,
            hd: cp_hd,
            ffn: cp_ffn,
            vocab: cp_vocab,
            rope_theta: cp_rope_theta,
            eps: cp_eps,
            mtp_proj_w,
            mtp_proj_b,
            codec_embds: cp_embds,
            lm_heads: cp_heads,
            layers: cp_layers,
            norm_w: cp_norm_w,
        };

        Ok(Self {
            model_size,
            model_type,
            num_code_groups,
            hidden,
            text_hidden,
            n_layers,
            n_q_heads,
            n_kv_heads,
            hd,
            ffn,
            vocab,
            rope_theta,
            eps,
            codec_specials,
            text_specials,
            languages,
            speakers,
            tokenizer,
            text_embd,
            text_proj_fc1_w,
            text_proj_fc1_b,
            text_proj_fc2_w,
            text_proj_fc2_b,
            codec_embd,
            codec_head,
            layers,
            norm_w,
            cp,
        })
    }

    fn project_text_id(&self, id: i32) -> Vec<f32> {
        let mut raw = vec![0.0f32; self.text_hidden];
        self.text_embd.dequant_row_into(id as usize, &mut raw);
        let mut h1 = vec![0.0f32; self.text_proj_fc1_w.rows];
        self.text_proj_fc1_w.matvec(&raw, &mut h1);
        for (v, &b) in h1.iter_mut().zip(self.text_proj_fc1_b.iter()) {
            *v = silu(*v + b);
        }
        let mut out = vec![0.0f32; self.hidden];
        self.text_proj_fc2_w.matvec(&h1, &mut out);
        for (v, &b) in out.iter_mut().zip(self.text_proj_fc2_b.iter()) {
            *v += b;
        }
        out
    }

    fn codec_embed(&self, id: i32) -> Vec<f32> {
        let mut out = vec![0.0f32; self.hidden];
        self.codec_embd.dequant_row_into(id as usize, &mut out);
        out
    }

    pub fn build_prompt(
        &self,
        text: &str,
        language: &str,
        instruct: &str,
        speaker_name: Option<&str>,
        speaker_id_override: Option<i32>,
        ref_spk_emb: Option<&[f32]>,
        ref_text: Option<&str>,
        ref_codes: Option<(&[i32], usize)>, // ([16, T_ref], T_ref)
    ) -> Result<PromptData> {
        let icl = ref_text.map(|s| !s.is_empty()).unwrap_or(false) && ref_codes.is_some();
        if icl && ref_spk_emb.is_none() {
            bail!("ICL voice clone requires speaker embedding");
        }

        let full_text = format!(
            "<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n",
            text
        );
        let ids = self.tokenizer.encode(&full_text);
        if ids.len() < 8 {
            bail!("Tokenized prompt too short ({} tokens)", ids.len());
        }
        let n_text = ids.len() - 3 - 5;
        if n_text == 0 {
            bail!("Empty utterance text");
        }

        let lang_lc = language.to_ascii_lowercase();
        let mut language_id: Option<i32> = None;
        if lang_lc != "auto" && !lang_lc.is_empty() {
            language_id = self
                .languages
                .iter()
                .find(|l| l.name.eq_ignore_ascii_case(&lang_lc))
                .map(|l| l.id);
            if language_id.is_none() {
                bail!("Unknown language '{}'", language);
            }
        }

        let mut speaker_id: Option<i32> = speaker_id_override;
        if speaker_id.is_none() {
            if let Some(sname) = speaker_name {
                if !sname.is_empty() {
                    let found = self
                        .speakers
                        .iter()
                        .find(|s| s.name.eq_ignore_ascii_case(sname))
                        .ok_or_else(|| anyhow::anyhow!("Unknown speaker '{}'", sname))?;
                    speaker_id = Some(found.id);
                    if !found.dialect.is_empty() && (lang_lc == "chinese" || lang_lc == "auto") {
                        if let Some(d_entry) = self
                            .languages
                            .iter()
                            .find(|l| l.name.eq_ignore_ascii_case(&found.dialect))
                        {
                            language_id = Some(d_entry.id);
                        }
                    }
                }
            }
        }

        let tts_bos_emb = self.project_text_id(self.text_specials.tts_bos_id);
        let tts_eos_emb = self.project_text_id(self.text_specials.tts_eos_id);
        let tts_pad_emb = self.project_text_id(self.text_specials.tts_pad_id);
        let codec_pad_emb = self.codec_embed(self.codec_specials.pad_id);
        let codec_bos_emb = self.codec_embed(self.codec_specials.bos_id);

        let mut codec_prefill: Vec<i32> = match language_id {
            None => vec![
                self.codec_specials.nothink_id,
                self.codec_specials.think_bos_id,
                self.codec_specials.think_eos_id,
            ],
            Some(lid) => vec![
                self.codec_specials.think_id,
                self.codec_specials.think_bos_id,
                lid,
                self.codec_specials.think_eos_id,
            ],
        };
        if let Some(sid) = speaker_id {
            codec_prefill.push(sid);
        } else if ref_spk_emb.is_some() {
            codec_prefill.push(-2);
        }
        let mut codec_left = codec_prefill;
        codec_left.push(self.codec_specials.pad_id);

        let instruct_ids = if !instruct.is_empty() {
            let wrapped = format!("<|im_start|>user\n{}<|im_end|>\n", instruct);
            self.tokenizer.encode(&wrapped)
        } else {
            Vec::new()
        };

        let mut rows: Vec<Vec<f32>> = Vec::new();
        // Instruct + role [0..3]
        for &id in &instruct_ids {
            rows.push(self.project_text_id(id));
        }
        for &id in &ids[0..3] {
            rows.push(self.project_text_id(id));
        }

        // Codec prefix: tts_pad * (n-1) + tts_bos summed with codec_left
        for (i, &cid) in codec_left.iter().enumerate() {
            let mut r = if i + 1 == codec_left.len() {
                tts_bos_emb.clone()
            } else {
                tts_pad_emb.clone()
            };
            if cid == -2 {
                let spk = ref_spk_emb.unwrap();
                for (dst, &s) in r.iter_mut().zip(spk.iter()) {
                    *dst += s;
                }
            } else {
                let ce = self.codec_embed(cid);
                for (dst, &s) in r.iter_mut().zip(ce.iter()) {
                    *dst += s;
                }
            }
            rows.push(r);
        }

        let mut trailing_rows: Vec<Vec<f32>> = Vec::new();
        if !icl {
            // Standard layout: utterance text + tts_eos (summed with codec_pad), then tts_pad + codec_bos
            for i in 0..n_text {
                let mut r = self.project_text_id(ids[3 + i]);
                for (dst, &c) in r.iter_mut().zip(codec_pad_emb.iter()) {
                    *dst += c;
                }
                rows.push(r);
            }
            let mut eos_r = tts_eos_emb.clone();
            for (dst, &c) in eos_r.iter_mut().zip(codec_pad_emb.iter()) {
                *dst += c;
            }
            rows.push(eos_r);

            let mut final_r = tts_pad_emb.clone();
            for (dst, &c) in final_r.iter_mut().zip(codec_bos_emb.iter()) {
                *dst += c;
            }
            rows.push(final_r);
            trailing_rows.push(tts_pad_emb.clone());
        } else {
            let (rcodes, t_ref) = ref_codes.unwrap();
            let rtext = ref_text.unwrap();
            let ref_full = format!(
                "<|im_start|>assistant\n{}<|im_end|>\n<|im_start|>assistant\n",
                rtext
            );
            let ref_ids = self.tokenizer.encode(&ref_full);
            if ref_ids.len() < 8 {
                bail!("ref_text tokenized too short");
            }
            let n_ref_text = ref_ids.len() - 3 - 5;

            // Codec stream: codec_bos + sum of 16 codebook embeddings per ref frame
            let t_icl = 1 + t_ref;
            let mut codec_stream: Vec<Vec<f32>> = Vec::with_capacity(t_icl);
            codec_stream.push(codec_bos_emb.clone());
            let mut tmp = vec![0.0f32; self.hidden];
            for t in 0..t_ref {
                let mut acc = vec![0.0f32; self.hidden];
                let c0 = rcodes[t];
                self.codec_embd.dequant_row_into(c0 as usize, &mut tmp);
                for d in 0..self.hidden {
                    acc[d] += tmp[d];
                }
                for g in 0..(self.num_code_groups - 1) {
                    let cg = rcodes[(g + 1) * t_ref + t];
                    self.cp.codec_embds[g].dequant_row_into(cg as usize, &mut tmp);
                    for d in 0..self.hidden {
                        acc[d] += tmp[d];
                    }
                }
                codec_stream.push(acc);
            }

            // Text stream: [ref_text ; utterance_text ; tts_eos]
            let mut text_stream: Vec<Vec<f32>> = Vec::with_capacity(n_ref_text + n_text + 1);
            for i in 0..n_ref_text {
                text_stream.push(self.project_text_id(ref_ids[3 + i]));
            }
            for i in 0..n_text {
                text_stream.push(self.project_text_id(ids[3 + i]));
            }
            text_stream.push(tts_eos_emb.clone());

            for t in 0..t_icl {
                let mut r = codec_stream[t].clone();
                let tv = if t < text_stream.len() {
                    &text_stream[t]
                } else {
                    &tts_pad_emb
                };
                for (dst, &s) in r.iter_mut().zip(tv.iter()) {
                    *dst += s;
                }
                rows.push(r);
            }
            if text_stream.len() > t_icl {
                for r in &text_stream[t_icl..] {
                    trailing_rows.push(r.clone());
                }
            } else {
                trailing_rows.push(tts_pad_emb.clone());
            }
        }

        let t_ctx = rows.len();
        let mut input_embed = Vec::with_capacity(t_ctx * self.hidden);
        for r in rows {
            input_embed.extend_from_slice(&r);
        }
        let t_trailing = trailing_rows.len();
        let mut trailing_text_hidden = Vec::with_capacity(t_trailing * self.hidden);
        for r in trailing_rows {
            trailing_text_hidden.extend_from_slice(&r);
        }

        Ok(PromptData {
            input_embed,
            t_ctx,
            trailing_text_hidden,
            t_trailing,
            tts_pad_embed: tts_pad_emb,
        })
    }

    /// Run Talker prefill + autoregressive decode loop -> `Vec<[i32; 16]>` audio codec frames.
    pub fn generate(&self, prompt: &PromptData, params: &GenParams) -> Result<Vec<[i32; 16]>> {
        let max_seq = prompt.t_ctx + params.max_new_tokens + 4;
        let mut talker_kv = KvCache::new(self.n_layers, self.n_kv_heads * self.hd, max_seq);
        let mut cp_kv = KvCache::new(self.cp.n_layers, self.cp.n_kv_heads * self.cp.hd, 20);
        let mut cp_hidden = vec![0.0; self.cp.hidden];
        self.generate_with(
            prompt,
            params,
            |input, hidden, logits| {
                for x in input.chunks_exact(self.hidden) {
                    self.talker_step(x, &mut talker_kv, hidden);
                }
                self.codec_head.matvec(hidden, logits);
                Ok(())
            },
            |group, input, logits| {
                if group == 0 {
                    cp_kv.reset();
                }
                for x in input.chunks_exact(self.hidden) {
                    self.cp_step(&self.project_to_cp(x), &mut cp_kv, &mut cp_hidden);
                }
                self.cp.lm_heads[group].matvec(&cp_hidden, logits);
                Ok(())
            },
        )
    }

    // Both backends share RNG consumption, repetition suppression, prompt overlays
    // and codec embedding lookup. The first call to each network is batched.
    fn generate_with(
        &self,
        prompt: &PromptData,
        params: &GenParams,
        mut talker: impl FnMut(&[f32], &mut [f32], &mut [f32]) -> Result<()>,
        mut predict: impl FnMut(usize, &[f32], &mut [f32]) -> Result<()>,
    ) -> Result<Vec<[i32; 16]>> {
        let mut rng = Rng::new(params.seed);
        let mut last_hidden = vec![0.0f32; self.hidden];
        let mut logits = vec![0.0f32; self.vocab];
        let mut cp_logits = vec![0.0f32; self.cp.vocab];
        let mut cp_input = vec![0.0f32; 2 * self.hidden];
        talker(&prompt.input_embed, &mut last_hidden, &mut logits)?;

        let mut all_codes: Vec<[i32; 16]> = Vec::new();
        let mut history: Vec<i32> = Vec::new();
        let mut next_emb = vec![0.0f32; self.hidden];
        let mut tmp_emb = vec![0.0f32; self.hidden];

        for step in 0..params.max_new_tokens {
            // Suppress [vocab - 1024, vocab) except codec_eos_id
            apply_suppress(
                &mut logits,
                self.vocab - 1024,
                self.vocab,
                self.codec_specials.eos_id as usize,
            );
            let c0 = sample_top_k_p(
                &mut logits,
                params.temperature,
                params.top_k,
                params.top_p,
                params.repetition_penalty,
                &history,
                &mut rng,
            ) as i32;

            if c0 == self.codec_specials.eos_id {
                break;
            }
            history.push(c0);

            // 2. Code Predictor: produce c1..c15 from last_hidden + embed(c0)
            let mut frame = [0i32; 16];
            frame[0] = c0;
            self.codec_embd.dequant_row_into(c0 as usize, &mut next_emb);
            cp_input[..self.hidden].copy_from_slice(&last_hidden);
            cp_input[self.hidden..].copy_from_slice(&next_emb);
            for g in 0..self.num_code_groups - 1 {
                let input = if g == 0 { &cp_input } else { &tmp_emb };
                predict(g, input, &mut cp_logits)?;
                let token = sample_top_k_p(
                    &mut cp_logits,
                    params.subtalker_temperature,
                    params.subtalker_top_k,
                    params.subtalker_top_p,
                    1.0,
                    &[],
                    &mut rng,
                );
                frame[g + 1] = token as i32;
                self.cp.codec_embds[g].dequant_row_into(token, &mut tmp_emb);
                for d in 0..self.hidden {
                    next_emb[d] += tmp_emb[d];
                }
            }
            all_codes.push(frame);

            // 3. Overlay trailing text (or padding) on the next Talker input.
            let overlay = if step < prompt.t_trailing {
                &prompt.trailing_text_hidden[step * self.hidden..(step + 1) * self.hidden]
            } else {
                &prompt.tts_pad_embed
            };
            for d in 0..self.hidden {
                next_emb[d] += overlay[d];
            }

            // 4. Talker decode step
            if step + 1 < params.max_new_tokens {
                talker(&next_emb, &mut last_hidden, &mut logits)?;
            }
        }

        Ok(all_codes)
    }

    fn talker_step(&self, x_in: &[f32], kv: &mut KvCache, out_hidden: &mut [f32]) {
        let pos = kv.cur_len;
        let h = self.hidden;
        let q_dim = self.n_q_heads * self.hd;
        let kv_dim = self.n_kv_heads * self.hd;

        let mut x = x_in.to_vec();
        let mut norm = vec![0.0f32; h];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn = vec![0.0f32; q_dim];
        let mut o = vec![0.0f32; h];
        let mut gate = vec![0.0f32; self.ffn];
        let mut up = vec![0.0f32; self.ffn];
        let mut mlp = vec![0.0f32; h];

        for (l, layer) in self.layers.iter().enumerate() {
            rms_norm_into(&x, &layer.input_norm, self.eps, &mut norm);
            layer.q_w.matvec(&norm, &mut q);
            layer.k_w.matvec(&norm, &mut k);
            layer.v_w.matvec(&norm, &mut v);

            for qh in 0..self.n_q_heads {
                let sl = &mut q[qh * self.hd..(qh + 1) * self.hd];
                rms_norm_inplace(sl, &layer.q_norm, self.eps);
                rope_neox_1d_inplace(sl, pos, self.rope_theta);
            }
            for kvh in 0..self.n_kv_heads {
                let sl = &mut k[kvh * self.hd..(kvh + 1) * self.hd];
                rms_norm_inplace(sl, &layer.k_norm, self.eps);
                rope_neox_1d_inplace(sl, pos, self.rope_theta);
            }

            kv.k[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            kv.v[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            gqa_attn_single(
                &q,
                &kv.k[l],
                &kv.v[l],
                pos,
                self.n_q_heads,
                self.n_kv_heads,
                self.hd,
                None,
                &mut attn,
            );
            layer.o_w.matvec(&attn, &mut o);
            for i in 0..h {
                x[i] += o[i];
            }

            rms_norm_into(&x, &layer.post_attn_norm, self.eps, &mut norm);
            layer.gate_w.matvec(&norm, &mut gate);
            layer.up_w.matvec(&norm, &mut up);
            for i in 0..self.ffn {
                gate[i] = silu(gate[i]) * up[i];
            }
            layer.down_w.matvec(&gate, &mut mlp);
            for i in 0..h {
                x[i] += mlp[i];
            }
        }
        kv.cur_len = pos + 1;
        rms_norm_into(&x, &self.norm_w, self.eps, out_hidden);
    }

    fn project_to_cp(&self, vec_talker: &[f32]) -> Vec<f32> {
        if let Some(w) = &self.cp.mtp_proj_w {
            let mut out = vec![0.0f32; self.cp.hidden];
            w.matvec(vec_talker, &mut out);
            if let Some(b) = &self.cp.mtp_proj_b {
                for (dst, &bv) in out.iter_mut().zip(b.iter()) {
                    *dst += bv;
                }
            }
            out
        } else {
            vec_talker.to_vec()
        }
    }

    fn cp_step(&self, x_in: &[f32], kv: &mut KvCache, out_hidden: &mut [f32]) {
        let pos = kv.cur_len;
        let h = self.cp.hidden;
        let q_dim = self.cp.n_q_heads * self.cp.hd;
        let kv_dim = self.cp.n_kv_heads * self.cp.hd;

        let mut x = x_in.to_vec();
        let mut norm = vec![0.0f32; h];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn = vec![0.0f32; q_dim];
        let mut o = vec![0.0f32; h];
        let mut gate = vec![0.0f32; self.cp.ffn];
        let mut up = vec![0.0f32; self.cp.ffn];
        let mut mlp = vec![0.0f32; h];

        for (l, layer) in self.cp.layers.iter().enumerate() {
            rms_norm_into(&x, &layer.input_norm, self.cp.eps, &mut norm);
            layer.q_w.matvec(&norm, &mut q);
            layer.k_w.matvec(&norm, &mut k);
            layer.v_w.matvec(&norm, &mut v);

            for qh in 0..self.cp.n_q_heads {
                let sl = &mut q[qh * self.cp.hd..(qh + 1) * self.cp.hd];
                rms_norm_inplace(sl, &layer.q_norm, self.cp.eps);
                rope_neox_1d_inplace(sl, pos, self.cp.rope_theta);
            }
            for kvh in 0..self.cp.n_kv_heads {
                let sl = &mut k[kvh * self.cp.hd..(kvh + 1) * self.cp.hd];
                rms_norm_inplace(sl, &layer.k_norm, self.cp.eps);
                rope_neox_1d_inplace(sl, pos, self.cp.rope_theta);
            }

            kv.k[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            kv.v[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            gqa_attn_single(
                &q,
                &kv.k[l],
                &kv.v[l],
                pos,
                self.cp.n_q_heads,
                self.cp.n_kv_heads,
                self.cp.hd,
                None,
                &mut attn,
            );
            layer.o_w.matvec(&attn, &mut o);
            for i in 0..h {
                x[i] += o[i];
            }

            rms_norm_into(&x, &layer.post_attn_norm, self.cp.eps, &mut norm);
            layer.gate_w.matvec(&norm, &mut gate);
            layer.up_w.matvec(&norm, &mut up);
            for i in 0..self.cp.ffn {
                gate[i] = silu(gate[i]) * up[i];
            }
            layer.down_w.matvec(&gate, &mut mlp);
            for i in 0..h {
                x[i] += mlp[i];
            }
        }
        kv.cur_len = pos + 1;
        rms_norm_into(&x, &self.cp.norm_w, self.cp.eps, out_hidden);
    }
}

fn load_qwen3_layer<'a>(gguf: &'a GgufFile, p: &str) -> Result<Qwen3Layer<'a>> {
    Ok(Qwen3Layer {
        input_norm: gguf.load_f32(&format!("{}.attn_norm.weight", p))?,
        q_w: gguf.matrix_view(&format!("{}.attn_q.weight", p))?,
        k_w: gguf.matrix_view(&format!("{}.attn_k.weight", p))?,
        v_w: gguf.matrix_view(&format!("{}.attn_v.weight", p))?,
        o_w: gguf.matrix_view(&format!("{}.attn_output.weight", p))?,
        q_norm: gguf.load_f32(&format!("{}.attn_q_norm.weight", p))?,
        k_norm: gguf.load_f32(&format!("{}.attn_k_norm.weight", p))?,
        post_attn_norm: gguf.load_f32(&format!("{}.ffn_norm.weight", p))?,
        gate_w: gguf.matrix_view(&format!("{}.ffn_gate.weight", p))?,
        up_w: gguf.matrix_view(&format!("{}.ffn_up.weight", p))?,
        down_w: gguf.matrix_view(&format!("{}.ffn_down.weight", p))?,
    })
}

#[cfg(haidass_mlx)]
pub struct MlxTalker<'m, 'a> {
    model: &'m TalkerModel<'a>,
    talker: crate::mlx::Model,
    predictor: crate::mlx::Model,
}

#[cfg(haidass_mlx)]
impl<'a> TalkerModel<'a> {
    pub fn mlx(&self) -> Result<MlxTalker<'_, 'a>> {
        use crate::mlx::Model;

        fn upload(model: &mut Model, layers: &[Qwen3Layer<'_>], norm: &[f32]) -> Result<()> {
            model.vector("norm", norm)?;
            for (i, layer) in layers.iter().enumerate() {
                for (name, data) in [
                    ("norm", &layer.input_norm),
                    ("q_norm", &layer.q_norm),
                    ("k_norm", &layer.k_norm),
                    ("ffn_norm", &layer.post_attn_norm),
                ] {
                    model.vector(&format!("{i}.{name}"), data)?;
                }
                for (name, data) in [
                    ("q", &layer.q_w),
                    ("k", &layer.k_w),
                    ("v", &layer.v_w),
                    ("o", &layer.o_w),
                    ("gate", &layer.gate_w),
                    ("up", &layer.up_w),
                    ("down", &layer.down_w),
                ] {
                    model.matrix(&format!("{i}.{name}"), data)?;
                }
            }
            Ok(())
        }

        let mut talker = Model::new(self.hd, self.rope_theta, self.eps, 0)?;
        upload(&mut talker, &self.layers, &self.norm_w)?;
        talker.matrix("head0", &self.codec_head)?;
        let cp = &self.cp;
        let mut predictor = Model::new(cp.hd, cp.rope_theta, cp.eps, 0)?;
        upload(&mut predictor, &cp.layers, &cp.norm_w)?;
        if let Some(w) = &cp.mtp_proj_w {
            predictor.matrix("mtp", w)?;
            if let Some(b) = &cp.mtp_proj_b {
                predictor.vector("mtp.bias", b)?;
            }
        }
        for (group, head) in cp.lm_heads.iter().enumerate() {
            predictor.matrix(&format!("head{group}"), head)?;
        }
        Ok(MlxTalker {
            model: self,
            talker,
            predictor,
        })
    }
}

#[cfg(haidass_mlx)]
impl MlxTalker<'_, '_> {
    pub fn generate(&mut self, prompt: &PromptData, params: &GenParams) -> Result<Vec<[i32; 16]>> {
        let dim = self.model.hidden;
        self.talker.reset();
        self.model.generate_with(
            prompt,
            params,
            |x, h, logits| self.talker.forward(0, x, dim, h, logits),
            |g, x, logits| {
                if g == 0 {
                    self.predictor.reset();
                }
                self.predictor.forward(g as i32, x, dim, &mut [], logits)
            },
        )
    }
}
