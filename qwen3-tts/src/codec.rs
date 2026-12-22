use crate::gguf::{GgufFile, dot_f32};
use crate::nn::{
    PadMode, causal_conv1d_ct, causal_trans_conv1d_ct, elu, gelu, gqa_attn_single, layer_norm_into,
    rms_norm_into, rope_neox_1d_inplace, silu, snake_beta_ct,
};
use anyhow::Result;
use rayon::prelude::*;

pub const CODEC_HOP_LENGTH: usize = 1920; // 24000 Hz / 12.5 Hz

struct RvQGroup {
    codebooks: Vec<Vec<f32>>, // each [codebook_size, cb_dim]
    out_proj: Vec<f32>,       // [hidden, cb_dim]
}

struct PreTfmLayer {
    attn_norm: Vec<f32>,
    q_w: Vec<f32>,
    k_w: Vec<f32>,
    v_w: Vec<f32>,
    o_w: Vec<f32>,
    attn_scale: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
    ffn_scale: Vec<f32>,
}

struct UpsampleStage {
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    conv_k: usize,
    conv_ic: usize,
    conv_oc: usize,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    dw_k: usize,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    pw1_w: Vec<f32>,
    pw1_b: Vec<f32>,
    pw2_w: Vec<f32>,
    pw2_b: Vec<f32>,
    gamma: Vec<f32>,
    hidden: usize,
    pw_dim: usize,
}

struct DacResUnit {
    act1_a: Vec<f32>,
    act1_b: Vec<f32>,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    act2_a: Vec<f32>,
    act2_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    dilation: usize,
}

struct DacBlock {
    snake_a: Vec<f32>,
    snake_b: Vec<f32>,
    conv_t_w: Vec<f32>,
    conv_t_b: Vec<f32>,
    conv_t_k: usize,
    ic: usize,
    oc: usize,
    stride: usize,
    res_units: [DacResUnit; 3],
}

// --- Encoder structures (for offline ICL voice cloning) ---
struct SeaNetRes {
    c0_w: Vec<f32>,
    c0_b: Vec<f32>,
    c1_w: Vec<f32>,
    c1_b: Vec<f32>,
}

struct SeaNetStage {
    res: SeaNetRes,
    down_w: Vec<f32>,
    down_b: Vec<f32>,
    ratio: usize,
    in_ch: usize,
    out_ch: usize,
}

struct EncTfmLayer {
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    q_w: Vec<f32>,
    k_w: Vec<f32>,
    v_w: Vec<f32>,
    o_w: Vec<f32>,
    attn_scale: Vec<f32>,
    ffn_norm_w: Vec<f32>,
    ffn_norm_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc2_w: Vec<f32>,
    ffn_scale: Vec<f32>,
}

struct EncRvqSide {
    in_proj: Vec<f32>, // [cb_dim, hidden]
    codebooks: Vec<Vec<f32>>,
    sqsum: Vec<Vec<f32>>,
}

struct CodecEncoder {
    init_w: Vec<f32>,
    init_b: Vec<f32>,
    init_k: usize,
    num_filters: usize,
    res_k: usize,
    last_k: usize,
    stages: Vec<SeaNetStage>,
    last_w: Vec<f32>,
    last_b: Vec<f32>,
    enc_hidden: usize,
    enc_heads: usize,
    enc_kv_heads: usize,
    enc_hd: usize,
    enc_ffn: usize,
    enc_rope_theta: f32,
    enc_norm_eps: f32,
    enc_layers: Vec<EncTfmLayer>,
    down_w: Vec<f32>,
    vq_sem: EncRvqSide,
    vq_ac: EncRvqSide,
    cb_size: usize,
    cb_dim: usize,
}

pub struct Codec12Hz {
    // Quantizer decoder
    pub num_quantizers: usize,
    pub num_semantic: usize,
    pub cb_size: usize,
    pub cb_dim: usize,
    pub vq_hidden: usize,
    sem_group: RvQGroup,
    ac_group: RvQGroup,

    // pre_conv
    pre_conv_w: Vec<f32>,
    pre_conv_b: Vec<f32>,
    pre_conv_k: usize,
    pre_conv_ic: usize,
    pre_conv_oc: usize,

    // pre_transformer
    tfm_hidden: usize,
    tfm_latent: usize,
    tfm_heads: usize,
    tfm_kv_heads: usize,
    tfm_hd: usize,
    tfm_ffn: usize,
    pub tfm_sliding_window: usize,
    tfm_rope_theta: f32,
    tfm_eps: f32,
    tfm_in_w: Vec<f32>,
    tfm_in_b: Vec<f32>,
    tfm_layers: Vec<PreTfmLayer>,
    tfm_norm_w: Vec<f32>,
    tfm_out_w: Vec<f32>,
    tfm_out_b: Vec<f32>,

    // 2x upsample + ConvNeXt
    upsamples: Vec<UpsampleStage>,

    // DAC decoder v2
    dec_pre_w: Vec<f32>,
    dec_pre_b: Vec<f32>,
    dec_pre_k: usize,
    dec_pre_ic: usize,
    dec_pre_oc: usize,
    dec_blocks: Vec<DacBlock>,
    dec_post_a: Vec<f32>,
    dec_post_b: Vec<f32>,
    dec_post_w: Vec<f32>,
    dec_post_bias: Vec<f32>,
    dec_post_k: usize,
    dec_post_ic: usize,

    // Optional encoder (for ICL clone)
    encoder: Option<CodecEncoder>,
}

impl Codec12Hz {
    pub fn load(gguf: &GgufFile, load_encoder: bool) -> Result<Self> {
        let num_quantizers = gguf.get_u32("qwen3-tts-tokenizer.decoder.num_quantizers")? as usize;
        let num_semantic =
            gguf.get_u32("qwen3-tts-tokenizer.decoder.num_semantic_quantizers")? as usize;
        let num_acoustic = num_quantizers - num_semantic;
        let cb_size = gguf.get_u32("qwen3-tts-tokenizer.decoder.codebook_size")? as usize;
        let cb_dim =
            gguf.get_u32("qwen3-tts-tokenizer.decoder.codebook_dim_internal")? as usize;
        let vq_hidden = gguf
            .get_u32("qwen3-tts-tokenizer.decoder.vector_quantization_hidden_dim")?
            as usize;

        let mut sem_cbs = Vec::with_capacity(num_semantic);
        for k in 0..num_semantic {
            sem_cbs.push(gguf.load_f32(&format!("tok_dec.vq_first.{}.codebook", k))?);
        }
        let sem_group = RvQGroup {
            codebooks: sem_cbs,
            out_proj: gguf.load_f32("tok_dec.vq_first.output_proj.weight")?,
        };

        let mut ac_cbs = Vec::with_capacity(num_acoustic);
        for k in 0..num_acoustic {
            ac_cbs.push(gguf.load_f32(&format!("tok_dec.vq_rest.{}.codebook", k))?);
        }
        let ac_group = RvQGroup {
            codebooks: ac_cbs,
            out_proj: gguf.load_f32("tok_dec.vq_rest.output_proj.weight")?,
        };

        let pc_info = gguf.tensor_info("tok_dec.pre_conv.weight")?;
        let pre_conv_k = pc_info.dims[0];
        let pre_conv_ic = pc_info.dims[1];
        let pre_conv_oc = pc_info.dims[2];
        let pre_conv_w = gguf.load_f32("tok_dec.pre_conv.weight")?;
        let pre_conv_b = gguf.load_f32("tok_dec.pre_conv.bias")?;

        let tfm_hidden = gguf.get_u32("qwen3-tts-tokenizer.decoder.hidden_size")? as usize;
        let tfm_latent = gguf.get_u32("qwen3-tts-tokenizer.decoder.latent_dim")? as usize;
        let tfm_n_layers = gguf.get_u32("qwen3-tts-tokenizer.decoder.num_hidden_layers")? as usize;
        let tfm_heads = gguf.get_u32("qwen3-tts-tokenizer.decoder.num_attention_heads")? as usize;
        let tfm_kv_heads =
            gguf.get_u32("qwen3-tts-tokenizer.decoder.num_key_value_heads")? as usize;
        let tfm_hd = gguf.get_u32("qwen3-tts-tokenizer.decoder.head_dim")? as usize;
        let tfm_ffn = gguf.get_u32("qwen3-tts-tokenizer.decoder.intermediate_size")? as usize;
        let tfm_sliding_window =
            gguf.get_u32("qwen3-tts-tokenizer.decoder.sliding_window")? as usize;
        let tfm_rope_theta = gguf.get_f32("qwen3-tts-tokenizer.decoder.rope_theta")?;
        let tfm_eps = gguf.get_f32("qwen3-tts-tokenizer.decoder.rms_norm_eps")?;

        let tfm_in_w = gguf.load_f32("tok_dec.pre_tfm.input_proj.weight")?;
        let tfm_in_b = gguf.load_f32("tok_dec.pre_tfm.input_proj.bias")?;
        let tfm_norm_w = gguf.load_f32("tok_dec.pre_tfm.norm.weight")?;
        let tfm_out_w = gguf.load_f32("tok_dec.pre_tfm.output_proj.weight")?;
        let tfm_out_b = gguf.load_f32("tok_dec.pre_tfm.output_proj.bias")?;

        let mut tfm_layers = Vec::with_capacity(tfm_n_layers);
        for l in 0..tfm_n_layers {
            let p = format!("tok_dec.pre_tfm.blk.{}", l);
            tfm_layers.push(PreTfmLayer {
                attn_norm: gguf.load_f32(&format!("{}.attn_norm.weight", p))?,
                q_w: gguf.load_f32(&format!("{}.attn_q.weight", p))?,
                k_w: gguf.load_f32(&format!("{}.attn_k.weight", p))?,
                v_w: gguf.load_f32(&format!("{}.attn_v.weight", p))?,
                o_w: gguf.load_f32(&format!("{}.attn_output.weight", p))?,
                attn_scale: gguf.load_f32(&format!("{}.attn_scale", p))?,
                ffn_norm: gguf.load_f32(&format!("{}.ffn_norm.weight", p))?,
                gate_w: gguf.load_f32(&format!("{}.ffn_gate.weight", p))?,
                up_w: gguf.load_f32(&format!("{}.ffn_up.weight", p))?,
                down_w: gguf.load_f32(&format!("{}.ffn_down.weight", p))?,
                ffn_scale: gguf.load_f32(&format!("{}.ffn_scale", p))?,
            });
        }

        // 2x upsample stages
        let mut upsamples = Vec::new();
        for i in 0..2 {
            let p = format!("tok_dec.upsample.{}", i);
            let cinfo = gguf.tensor_info(&format!("{}.conv.weight", p))?;
            let dwinfo = gguf.tensor_info(&format!("{}.dwconv.weight", p))?;
            let pw1info = gguf.tensor_info(&format!("{}.pwconv1.weight", p))?;
            upsamples.push(UpsampleStage {
                conv_w: gguf.load_f32(&format!("{}.conv.weight", p))?,
                conv_b: gguf.load_f32(&format!("{}.conv.bias", p))?,
                conv_k: cinfo.dims[0],
                conv_oc: cinfo.dims[1],
                conv_ic: cinfo.dims[2],
                dw_w: gguf.load_f32(&format!("{}.dwconv.weight", p))?,
                dw_b: gguf.load_f32(&format!("{}.dwconv.bias", p))?,
                dw_k: dwinfo.dims[0],
                norm_w: gguf.load_f32(&format!("{}.norm.weight", p))?,
                norm_b: gguf.load_f32(&format!("{}.norm.bias", p))?,
                pw1_w: gguf.load_f32(&format!("{}.pwconv1.weight", p))?,
                pw1_b: gguf.load_f32(&format!("{}.pwconv1.bias", p))?,
                pw2_w: gguf.load_f32(&format!("{}.pwconv2.weight", p))?,
                pw2_b: gguf.load_f32(&format!("{}.pwconv2.bias", p))?,
                gamma: gguf.load_f32(&format!("{}.gamma", p))?,
                hidden: pw1info.dims[0],
                pw_dim: pw1info.dims[1],
            });
        }

        // DAC decoder v2
        let dp_info = gguf.tensor_info("tok_dec.dec.0.conv.weight")?;
        let dec_pre_k = dp_info.dims[0];
        let dec_pre_ic = dp_info.dims[1];
        let dec_pre_oc = dp_info.dims[2];
        let dec_pre_w = gguf.load_f32("tok_dec.dec.0.conv.weight")?;
        let dec_pre_b = gguf.load_f32("tok_dec.dec.0.conv.bias")?;

        let strides = [8usize, 5, 4, 3];
        let dilations = [1usize, 3, 9];
        let mut dec_blocks = Vec::with_capacity(4);
        for b in 0..4 {
            let idx = b + 1;
            let p = format!("tok_dec.dec.{}", idx);
            let ct_info = gguf.tensor_info(&format!("{}.conv_t.weight", p))?;
            let load_ru = |ru: usize| -> Result<DacResUnit> {
                let rp = format!("{}.res.{}", p, ru);
                Ok(DacResUnit {
                    act1_a: gguf.load_f32(&format!("{}.act1.alpha", rp))?,
                    act1_b: gguf.load_f32(&format!("{}.act1.beta", rp))?,
                    conv1_w: gguf.load_f32(&format!("{}.conv1.weight", rp))?,
                    conv1_b: gguf.load_f32(&format!("{}.conv1.bias", rp))?,
                    act2_a: gguf.load_f32(&format!("{}.act2.alpha", rp))?,
                    act2_b: gguf.load_f32(&format!("{}.act2.beta", rp))?,
                    conv2_w: gguf.load_f32(&format!("{}.conv2.weight", rp))?,
                    conv2_b: gguf.load_f32(&format!("{}.conv2.bias", rp))?,
                    dilation: dilations[ru],
                })
            };
            dec_blocks.push(DacBlock {
                snake_a: gguf.load_f32(&format!("{}.snake.alpha", p))?,
                snake_b: gguf.load_f32(&format!("{}.snake.beta", p))?,
                conv_t_w: gguf.load_f32(&format!("{}.conv_t.weight", p))?,
                conv_t_b: gguf.load_f32(&format!("{}.conv_t.bias", p))?,
                conv_t_k: ct_info.dims[0],
                oc: ct_info.dims[1],
                ic: ct_info.dims[2],
                stride: strides[b],
                res_units: [load_ru(0)?, load_ru(1)?, load_ru(2)?],
            });
        }

        let dec_post_a = gguf.load_f32("tok_dec.dec.5.snake.alpha")?;
        let dec_post_b = gguf.load_f32("tok_dec.dec.5.snake.beta")?;
        let dpost_info = gguf.tensor_info("tok_dec.dec.6.conv.weight")?;
        let dec_post_k = dpost_info.dims[0];
        let dec_post_ic = dpost_info.dims[1];
        let dec_post_w = gguf.load_f32("tok_dec.dec.6.conv.weight")?;
        let dec_post_bias = gguf.load_f32("tok_dec.dec.6.conv.bias")?;

        let encoder = if load_encoder && gguf.has_tensor("tok_enc.conv.0.weight") {
            Some(Self::load_encoder(gguf)?)
        } else {
            None
        };

        Ok(Self {
            num_quantizers,
            num_semantic,
            cb_size,
            cb_dim,
            vq_hidden,
            sem_group,
            ac_group,
            pre_conv_w,
            pre_conv_b,
            pre_conv_k,
            pre_conv_ic,
            pre_conv_oc,
            tfm_hidden,
            tfm_latent,
            tfm_heads,
            tfm_kv_heads,
            tfm_hd,
            tfm_ffn,
            tfm_sliding_window,
            tfm_rope_theta,
            tfm_eps,
            tfm_in_w,
            tfm_in_b,
            tfm_layers,
            tfm_norm_w,
            tfm_out_w,
            tfm_out_b,
            upsamples,
            dec_pre_w,
            dec_pre_b,
            dec_pre_k,
            dec_pre_ic,
            dec_pre_oc,
            dec_blocks,
            dec_post_a,
            dec_post_b,
            dec_post_w,
            dec_post_bias,
            dec_post_k,
            dec_post_ic,
            encoder,
        })
    }

    fn load_encoder(gguf: &GgufFile) -> Result<CodecEncoder> {
        let init_k = gguf.get_u32("qwen3-tts-tokenizer.encoder.kernel_size")? as usize;
        let res_k = gguf.get_u32("qwen3-tts-tokenizer.encoder.residual_kernel_size")? as usize;
        let last_k = gguf.get_u32("qwen3-tts-tokenizer.encoder.last_kernel_size")? as usize;
        let num_filters = gguf.get_u32("qwen3-tts-tokenizer.encoder.num_filters")? as usize;
        let ratios_raw = gguf
            .get_arr_u32("qwen3-tts-tokenizer.encoder.upsampling_ratios")
            .ok_or_else(|| anyhow::anyhow!("Missing upsampling_ratios"))?;
        let ratios: Vec<usize> = ratios_raw.iter().rev().map(|&x| x as usize).collect();

        let init_w = gguf.load_f32("tok_enc.conv.0.weight")?;
        let init_b = gguf.load_f32("tok_enc.conv.0.bias")?;
        let res_idx = [1, 4, 7, 10];
        let down_idx = [3, 6, 9, 12];
        let mut stages = Vec::with_capacity(4);
        let mut dim = num_filters;
        for i in 0..4 {
            let r = ratios[i];
            stages.push(SeaNetStage {
                res: SeaNetRes {
                    c0_w: gguf.load_f32(&format!("tok_enc.res.{}.blk.1.weight", res_idx[i]))?,
                    c0_b: gguf.load_f32(&format!("tok_enc.res.{}.blk.1.bias", res_idx[i]))?,
                    c1_w: gguf.load_f32(&format!("tok_enc.res.{}.blk.3.weight", res_idx[i]))?,
                    c1_b: gguf.load_f32(&format!("tok_enc.res.{}.blk.3.bias", res_idx[i]))?,
                },
                down_w: gguf.load_f32(&format!("tok_enc.conv.{}.weight", down_idx[i]))?,
                down_b: gguf.load_f32(&format!("tok_enc.conv.{}.bias", down_idx[i]))?,
                ratio: r,
                in_ch: dim,
                out_ch: dim * 2,
            });
            dim *= 2;
        }
        let last_w = gguf.load_f32("tok_enc.conv.14.weight")?;
        let last_b = gguf.load_f32("tok_enc.conv.14.bias")?;

        let enc_hidden = gguf.get_u32("qwen3-tts-tokenizer.encoder.hidden_size")? as usize;
        let enc_n_layers = gguf.get_u32("qwen3-tts-tokenizer.encoder.num_hidden_layers")? as usize;
        let enc_heads = gguf.get_u32("qwen3-tts-tokenizer.encoder.num_attention_heads")? as usize;
        let enc_kv_heads =
            gguf.get_u32("qwen3-tts-tokenizer.encoder.num_key_value_heads")? as usize;
        let enc_hd = gguf.get_u32("qwen3-tts-tokenizer.encoder.head_dim")? as usize;
        let enc_ffn = gguf.get_u32("qwen3-tts-tokenizer.encoder.intermediate_size")? as usize;
        let enc_rope_theta = gguf.get_f32("qwen3-tts-tokenizer.encoder.rope_theta")?;
        let enc_norm_eps = gguf.get_f32("qwen3-tts-tokenizer.encoder.norm_eps")?;

        let mut enc_layers = Vec::with_capacity(enc_n_layers);
        for l in 0..enc_n_layers {
            let p = format!("tok_enc.blk.{}", l);
            enc_layers.push(EncTfmLayer {
                attn_norm_w: gguf.load_f32(&format!("{}.attn_norm.weight", p))?,
                attn_norm_b: gguf.load_f32(&format!("{}.attn_norm.bias", p))?,
                q_w: gguf.load_f32(&format!("{}.attn_q.weight", p))?,
                k_w: gguf.load_f32(&format!("{}.attn_k.weight", p))?,
                v_w: gguf.load_f32(&format!("{}.attn_v.weight", p))?,
                o_w: gguf.load_f32(&format!("{}.attn_output.weight", p))?,
                attn_scale: gguf.load_f32(&format!("{}.attn_scale", p))?,
                ffn_norm_w: gguf.load_f32(&format!("{}.ffn_norm.weight", p))?,
                ffn_norm_b: gguf.load_f32(&format!("{}.ffn_norm.bias", p))?,
                fc1_w: gguf.load_f32(&format!("{}.ffn_up.weight", p))?,
                fc2_w: gguf.load_f32(&format!("{}.ffn_down.weight", p))?,
                ffn_scale: gguf.load_f32(&format!("{}.ffn_scale", p))?,
            });
        }

        let down_w = gguf.load_f32("tok_enc.downsample.weight")?;
        let cb_size = gguf.get_u32("qwen3-tts-tokenizer.encoder.codebook_size")? as usize;
        let cb_dim =
            gguf.get_u32("qwen3-tts-tokenizer.encoder.vector_quantization_hidden_dim")? as usize;

        let load_vq_side = |prefix: &str, n_layers: usize| -> Result<EncRvqSide> {
            let in_proj = gguf.load_f32(&format!("{}.input_proj.weight", prefix))?;
            let mut codebooks = Vec::with_capacity(n_layers);
            let mut sqsum = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let cb = gguf.load_f32(&format!("{}.{}.codebook", prefix, l))?;
                let mut sq = vec![0.0f32; cb_size];
                for e in 0..cb_size {
                    let row = &cb[e * cb_dim..(e + 1) * cb_dim];
                    sq[e] = dot_f32(row, row);
                }
                codebooks.push(cb);
                sqsum.push(sq);
            }
            Ok(EncRvqSide {
                in_proj,
                codebooks,
                sqsum,
            })
        };

        let vq_sem = load_vq_side("tok_enc.vq_semantic", 1)?;
        let vq_ac = load_vq_side("tok_enc.vq_acoustic", 15)?;

        Ok(CodecEncoder {
            init_w,
            init_b,
            init_k,
            num_filters,
            res_k,
            last_k,
            stages,
            last_w,
            last_b,
            enc_hidden,
            enc_heads,
            enc_kv_heads,
            enc_hd,
            enc_ffn,
            enc_rope_theta,
            enc_norm_eps,
            enc_layers,
            down_w,
            vq_sem,
            vq_ac,
            cb_size,
            cb_dim,
        })
    }

    /// Decode `[T, 16]` codes into 24 kHz mono PCM samples in `[-1, 1]`.
    /// Uses chunked decoding with left context for bounded memory on long sequences.
    pub fn decode_codes(&self, codes_tk: &[[i32; 16]]) -> Vec<f32> {
        self.decode_chunks(codes_tk, |codes| Ok(self.decode_slice(codes)))
            .expect("infallible CPU decoder")
    }

    fn decode_chunks(
        &self,
        codes_tk: &[[i32; 16]],
        mut decode: impl FnMut(&[[i32; 16]]) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let chunk_frames = 250usize; // 20 seconds per chunk
        if codes_tk.is_empty() {
            return Ok(Vec::new());
        }
        if codes_tk.len() <= chunk_frames {
            return decode(codes_tk);
        }
        let mut audio = Vec::with_capacity(codes_tk.len() * CODEC_HOP_LENGTH);
        for pos in (0..codes_tk.len()).step_by(chunk_frames) {
            let end = (pos + chunk_frames).min(codes_tk.len());
            let start = pos.saturating_sub(2 * self.tfm_sliding_window);
            let chunk = decode(&codes_tk[start..end])?;
            audio.extend_from_slice(&chunk[(pos - start) * CODEC_HOP_LENGTH..]);
        }
        Ok(audio)
    }

    fn decode_rvq(&self, codes_tk: &[[i32; 16]]) -> Vec<f32> {
        let t_len = codes_tk.len();
        // 1. RVQ decode -> [vq_hidden=512, T] channel-major
        let mut q_ct = vec![0.0f32; self.vq_hidden * t_len];
        for t in 0..t_len {
            let mut sem_acc = vec![0.0f32; self.cb_dim];
            for k in 0..self.num_semantic {
                let id = codes_tk[t][k].clamp(0, (self.cb_size - 1) as i32) as usize;
                let row = &self.sem_group.codebooks[k][id * self.cb_dim..(id + 1) * self.cb_dim];
                for d in 0..self.cb_dim {
                    sem_acc[d] += row[d];
                }
            }
            let mut ac_acc = vec![0.0f32; self.cb_dim];
            for k in 0..self.ac_group.codebooks.len() {
                let id = codes_tk[t][self.num_semantic + k].clamp(0, (self.cb_size - 1) as i32)
                    as usize;
                let row = &self.ac_group.codebooks[k][id * self.cb_dim..(id + 1) * self.cb_dim];
                for d in 0..self.cb_dim {
                    ac_acc[d] += row[d];
                }
            }
            // Project 256 -> 512 and sum
            for o in 0..self.vq_hidden {
                let sw = &self.sem_group.out_proj[o * self.cb_dim..(o + 1) * self.cb_dim];
                let aw = &self.ac_group.out_proj[o * self.cb_dim..(o + 1) * self.cb_dim];
                q_ct[o * t_len + t] = dot_f32(sw, &sem_acc) + dot_f32(aw, &ac_acc);
            }
        }

        q_ct
    }

    fn decode_slice(&self, codes_tk: &[[i32; 16]]) -> Vec<f32> {
        let t_len = codes_tk.len();
        let q_ct = self.decode_rvq(codes_tk);
        // 2. pre_conv: causal k=3, 512 -> 1024
        let (x_ct, t1) = causal_conv1d_ct(
            &q_ct,
            &self.pre_conv_w,
            Some(&self.pre_conv_b),
            self.pre_conv_ic,
            self.pre_conv_oc,
            t_len,
            self.pre_conv_k,
            1,
            1,
            1,
            PadMode::ConstantZero,
        );

        // 3. pre_transformer: [1024, T] -> [T, 1024] -> [T, 512] -> 8L -> [T, 1024] -> [1024, T]
        let x_ct = self.run_pre_transformer(&x_ct, t1);

        // 4. 2x upsample + ConvNeXt (4x total)
        let mut cur = x_ct;
        let mut cur_t = t1;
        for stage in &self.upsamples {
            let (u, nt) = causal_trans_conv1d_ct(
                &cur,
                &stage.conv_w,
                Some(&stage.conv_b),
                stage.conv_ic,
                stage.conv_oc,
                cur_t,
                stage.conv_k,
                stage.conv_k,
            );
            cur_t = nt;
            cur = run_convnext_stage(stage, &u, cur_t);
        }

        // 5. DAC decoder v2
        let (mut y, mut yt) = causal_conv1d_ct(
            &cur,
            &self.dec_pre_w,
            Some(&self.dec_pre_b),
            self.dec_pre_ic,
            self.dec_pre_oc,
            cur_t,
            self.dec_pre_k,
            1,
            1,
            1,
            PadMode::ConstantZero,
        );

        for blk in &self.dec_blocks {
            snake_beta_ct(&mut y, &blk.snake_a, &blk.snake_b, blk.ic, yt);
            let (mut h, nt) = causal_trans_conv1d_ct(
                &y,
                &blk.conv_t_w,
                Some(&blk.conv_t_b),
                blk.ic,
                blk.oc,
                yt,
                blk.conv_t_k,
                blk.stride,
            );
            yt = nt;
            for ru in &blk.res_units {
                let mut r = h.clone();
                snake_beta_ct(&mut r, &ru.act1_a, &ru.act1_b, blk.oc, yt);
                let (mut r1, _) = causal_conv1d_ct(
                    &r,
                    &ru.conv1_w,
                    Some(&ru.conv1_b),
                    blk.oc,
                    blk.oc,
                    yt,
                    7,
                    1,
                    ru.dilation,
                    1,
                    PadMode::ConstantZero,
                );
                snake_beta_ct(&mut r1, &ru.act2_a, &ru.act2_b, blk.oc, yt);
                let (r2, _) = causal_conv1d_ct(
                    &r1,
                    &ru.conv2_w,
                    Some(&ru.conv2_b),
                    blk.oc,
                    blk.oc,
                    yt,
                    1,
                    1,
                    1,
                    1,
                    PadMode::ConstantZero,
                );
                for (dst, &add) in h.iter_mut().zip(r2.iter()) {
                    *dst += add;
                }
            }
            y = h;
        }

        snake_beta_ct(&mut y, &self.dec_post_a, &self.dec_post_b, self.dec_post_ic, yt);
        let (mut pcm, _) = causal_conv1d_ct(
            &y,
            &self.dec_post_w,
            Some(&self.dec_post_bias),
            self.dec_post_ic,
            1,
            yt,
            self.dec_post_k,
            1,
            1,
            1,
            PadMode::ConstantZero,
        );
        for s in pcm.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
        pcm
    }

    fn run_pre_transformer(&self, x_ct: &[f32], t_len: usize) -> Vec<f32> {
        let h_dim = self.tfm_hidden;
        let lat = self.tfm_latent;
        let n_q = self.tfm_heads;
        let n_kv = self.tfm_kv_heads;
        let hd = self.tfm_hd;
        let ffn = self.tfm_ffn;

        // Transpose [lat, T] -> [T, lat] and project to [T, h_dim]
        let mut h = vec![0.0f32; t_len * h_dim];
        for t in 0..t_len {
            let mut x_t = vec![0.0f32; lat];
            for c in 0..lat {
                x_t[c] = x_ct[c * t_len + t];
            }
            let out_t = &mut h[t * h_dim..(t + 1) * h_dim];
            for o in 0..h_dim {
                out_t[o] =
                    dot_f32(&self.tfm_in_w[o * lat..(o + 1) * lat], &x_t) + self.tfm_in_b[o];
            }
        }

        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let mut norm_buf = vec![0.0f32; t_len * h_dim];
        let mut q_all = vec![0.0f32; t_len * q_dim];
        let mut k_all = vec![0.0f32; t_len * kv_dim];
        let mut v_all = vec![0.0f32; t_len * kv_dim];
        let mut attn_out = vec![0.0f32; t_len * q_dim];

        for layer in &self.tfm_layers {
            for t in 0..t_len {
                rms_norm_into(
                    &h[t * h_dim..(t + 1) * h_dim],
                    &layer.attn_norm,
                    self.tfm_eps,
                    &mut norm_buf[t * h_dim..(t + 1) * h_dim],
                );
            }
            linear_f32_batch(&layer.q_w, h_dim, q_dim, &norm_buf, t_len, &mut q_all);
            linear_f32_batch(&layer.k_w, h_dim, kv_dim, &norm_buf, t_len, &mut k_all);
            linear_f32_batch(&layer.v_w, h_dim, kv_dim, &norm_buf, t_len, &mut v_all);

            for t in 0..t_len {
                for qh in 0..n_q {
                    rope_neox_1d_inplace(
                        &mut q_all[t * q_dim + qh * hd..t * q_dim + (qh + 1) * hd],
                        t,
                        self.tfm_rope_theta,
                    );
                }
                for kvh in 0..n_kv {
                    rope_neox_1d_inplace(
                        &mut k_all[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd],
                        t,
                        self.tfm_rope_theta,
                    );
                }
            }

            for t in 0..t_len {
                gqa_attn_single(
                    &q_all[t * q_dim..(t + 1) * q_dim],
                    &k_all,
                    &v_all,
                    t,
                    n_q,
                    n_kv,
                    hd,
                    Some(self.tfm_sliding_window),
                    &mut attn_out[t * q_dim..(t + 1) * q_dim],
                );
            }

            let mut o_proj = vec![0.0f32; t_len * h_dim];
            linear_f32_batch(&layer.o_w, q_dim, h_dim, &attn_out, t_len, &mut o_proj);
            for t in 0..t_len {
                for c in 0..h_dim {
                    h[t * h_dim + c] += o_proj[t * h_dim + c] * layer.attn_scale[c];
                }
            }

            // SwiGLU MLP + LayerScale
            for t in 0..t_len {
                rms_norm_into(
                    &h[t * h_dim..(t + 1) * h_dim],
                    &layer.ffn_norm,
                    self.tfm_eps,
                    &mut norm_buf[t * h_dim..(t + 1) * h_dim],
                );
            }
            let mut gate = vec![0.0f32; t_len * ffn];
            let mut up = vec![0.0f32; t_len * ffn];
            linear_f32_batch(&layer.gate_w, h_dim, ffn, &norm_buf, t_len, &mut gate);
            linear_f32_batch(&layer.up_w, h_dim, ffn, &norm_buf, t_len, &mut up);
            for i in 0..gate.len() {
                gate[i] = silu(gate[i]) * up[i];
            }
            let mut down = vec![0.0f32; t_len * h_dim];
            linear_f32_batch(&layer.down_w, ffn, h_dim, &gate, t_len, &mut down);
            for t in 0..t_len {
                for c in 0..h_dim {
                    h[t * h_dim + c] += down[t * h_dim + c] * layer.ffn_scale[c];
                }
            }
        }

        // Final norm + output_proj -> channel-major [lat, T]
        let mut out_ct = vec![0.0f32; lat * t_len];
        for t in 0..t_len {
            let mut n_t = vec![0.0f32; h_dim];
            rms_norm_into(
                &h[t * h_dim..(t + 1) * h_dim],
                &self.tfm_norm_w,
                self.tfm_eps,
                &mut n_t,
            );
            for o in 0..lat {
                out_ct[o * t_len + t] =
                    dot_f32(&self.tfm_out_w[o * h_dim..(o + 1) * h_dim], &n_t) + self.tfm_out_b[o];
            }
        }
        out_ct
    }

    /// Encode 24 kHz mono audio (length must be multiple of 1920) into `[16, T]` row-major codes.
    pub fn encode_audio(&self, audio_24k: &[f32]) -> Result<(Vec<i32>, usize)> {
        let enc = self
            .encoder
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Codec encoder weights not loaded"))?;
        let aligned = (audio_24k.len() / CODEC_HOP_LENGTH) * CODEC_HOP_LENGTH;
        if aligned == 0 {
            anyhow::bail!("Reference audio too short (< 1920 samples at 24 kHz)");
        }
        let wav = &audio_24k[..aligned];

        // 1. SEANet encoder: [1, T] -> [512, T/960]
        let (mut x, mut t) = causal_conv1d_ct(
            wav,
            &enc.init_w,
            Some(&enc.init_b),
            1,
            enc.num_filters,
            aligned,
            enc.init_k,
            1,
            1,
            1,
            PadMode::ConstantZero,
        );
        for stg in &enc.stages {
            // ResNet block
            let skip = x.clone();
            let mut r: Vec<f32> = x.iter().map(|&v| elu(v)).collect();
            let (r1, _) = causal_conv1d_ct(
                &r,
                &stg.res.c0_w,
                Some(&stg.res.c0_b),
                stg.in_ch,
                stg.in_ch / 2,
                t,
                enc.res_k,
                1,
                1,
                1,
                PadMode::ConstantZero,
            );
            r = r1.iter().map(|&v| elu(v)).collect();
            let (r2, _) = causal_conv1d_ct(
                &r,
                &stg.res.c1_w,
                Some(&stg.res.c1_b),
                stg.in_ch / 2,
                stg.in_ch,
                t,
                1,
                1,
                1,
                1,
                PadMode::ConstantZero,
            );
            for (dst, (&s, &a)) in x.iter_mut().zip(skip.iter().zip(r2.iter())) {
                *dst = elu(s + a);
            }
            let (dn, nt) = causal_conv1d_ct(
                &x,
                &stg.down_w,
                Some(&stg.down_b),
                stg.in_ch,
                stg.out_ch,
                t,
                2 * stg.ratio,
                stg.ratio,
                1,
                1,
                PadMode::ConstantZero,
            );
            x = dn;
            t = nt;
        }
        for v in x.iter_mut() {
            *v = elu(*v);
        }
        let (x_25hz, t25) = causal_conv1d_ct(
            &x,
            &enc.last_w,
            Some(&enc.last_b),
            enc.stages.last().unwrap().out_ch,
            enc.enc_hidden,
            t,
            enc.last_k,
            1,
            1,
            1,
            PadMode::ConstantZero,
        );

        // 2. 8-layer Mimi Encoder Transformer at 25 Hz
        let h_dim = enc.enc_hidden;
        let mut h = vec![0.0f32; t25 * h_dim];
        for ti in 0..t25 {
            for c in 0..h_dim {
                h[ti * h_dim + c] = x_25hz[c * t25 + ti];
            }
        }
        let q_dim = enc.enc_heads * enc.enc_hd;
        let kv_dim = enc.enc_kv_heads * enc.enc_hd;
        let mut ln_buf = vec![0.0f32; t25 * h_dim];
        let mut q_all = vec![0.0f32; t25 * q_dim];
        let mut k_all = vec![0.0f32; t25 * kv_dim];
        let mut v_all = vec![0.0f32; t25 * kv_dim];
        let mut attn_out = vec![0.0f32; t25 * q_dim];

        for layer in &enc.enc_layers {
            for ti in 0..t25 {
                layer_norm_into(
                    &h[ti * h_dim..(ti + 1) * h_dim],
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    enc.enc_norm_eps,
                    &mut ln_buf[ti * h_dim..(ti + 1) * h_dim],
                );
            }
            linear_f32_batch(&layer.q_w, h_dim, q_dim, &ln_buf, t25, &mut q_all);
            linear_f32_batch(&layer.k_w, h_dim, kv_dim, &ln_buf, t25, &mut k_all);
            linear_f32_batch(&layer.v_w, h_dim, kv_dim, &ln_buf, t25, &mut v_all);
            for ti in 0..t25 {
                for qh in 0..enc.enc_heads {
                    rope_neox_1d_inplace(
                        &mut q_all[ti * q_dim + qh * enc.enc_hd..ti * q_dim + (qh + 1) * enc.enc_hd],
                        ti,
                        enc.enc_rope_theta,
                    );
                }
                for kvh in 0..enc.enc_kv_heads {
                    rope_neox_1d_inplace(
                        &mut k_all
                            [ti * kv_dim + kvh * enc.enc_hd..ti * kv_dim + (kvh + 1) * enc.enc_hd],
                        ti,
                        enc.enc_rope_theta,
                    );
                }
            }
            for ti in 0..t25 {
                gqa_attn_single(
                    &q_all[ti * q_dim..(ti + 1) * q_dim],
                    &k_all,
                    &v_all,
                    ti,
                    enc.enc_heads,
                    enc.enc_kv_heads,
                    enc.enc_hd,
                    None,
                    &mut attn_out[ti * q_dim..(ti + 1) * q_dim],
                );
            }
            let mut o_proj = vec![0.0f32; t25 * h_dim];
            linear_f32_batch(&layer.o_w, q_dim, h_dim, &attn_out, t25, &mut o_proj);
            for ti in 0..t25 {
                for c in 0..h_dim {
                    h[ti * h_dim + c] += o_proj[ti * h_dim + c] * layer.attn_scale[c];
                }
            }
            for ti in 0..t25 {
                layer_norm_into(
                    &h[ti * h_dim..(ti + 1) * h_dim],
                    &layer.ffn_norm_w,
                    &layer.ffn_norm_b,
                    enc.enc_norm_eps,
                    &mut ln_buf[ti * h_dim..(ti + 1) * h_dim],
                );
            }
            let mut fc1 = vec![0.0f32; t25 * enc.enc_ffn];
            linear_f32_batch(&layer.fc1_w, h_dim, enc.enc_ffn, &ln_buf, t25, &mut fc1);
            for v in fc1.iter_mut() {
                *v = gelu(*v);
            }
            let mut fc2 = vec![0.0f32; t25 * h_dim];
            linear_f32_batch(&layer.fc2_w, enc.enc_ffn, h_dim, &fc1, t25, &mut fc2);
            for ti in 0..t25 {
                for c in 0..h_dim {
                    h[ti * h_dim + c] += fc2[ti * h_dim + c] * layer.ffn_scale[c];
                }
            }
        }

        // Transpose back [T25, 512] -> [512, T25] and downsample k=4 s=2 replicate -> [512, T12]
        let mut h_ct = vec![0.0f32; h_dim * t25];
        for ti in 0..t25 {
            for c in 0..h_dim {
                h_ct[c * t25 + ti] = h[ti * h_dim + c];
            }
        }
        let (d_ct, t12) = causal_conv1d_ct(
            &h_ct,
            &enc.down_w,
            None,
            h_dim,
            h_dim,
            t25,
            4,
            2,
            1,
            1,
            PadMode::Replicate,
        );

        // Transpose to [T12, 512] for RVQ encode
        let mut d_tc = vec![0.0f32; t12 * h_dim];
        for ti in 0..t12 {
            for c in 0..h_dim {
                d_tc[ti * h_dim + c] = d_ct[c * t12 + ti];
            }
        }

        let mut codes = Vec::with_capacity(16 * t12);
        rvq_encode_side(&enc.vq_sem, &d_tc, t12, h_dim, enc.cb_size, enc.cb_dim, &mut codes);
        rvq_encode_side(&enc.vq_ac, &d_tc, t12, h_dim, enc.cb_size, enc.cb_dim, &mut codes);
        Ok((codes, t12))
    }
}

fn rvq_encode_side(
    side: &EncRvqSide,
    x_tc: &[f32],
    t_len: usize,
    in_dim: usize,
    cb_size: usize,
    cb_dim: usize,
    codes_out: &mut Vec<i32>,
) {
    let mut res = vec![0.0f32; t_len * cb_dim];
    linear_f32_batch(&side.in_proj, in_dim, cb_dim, x_tc, t_len, &mut res);
    for l in 0..side.codebooks.len() {
        let cb = &side.codebooks[l];
        let sq = &side.sqsum[l];
        let layer_codes: Vec<i32> = (0..t_len)
            .into_par_iter()
            .map(|t| {
                let rt = &res[t * cb_dim..(t + 1) * cb_dim];
                let mut best_e = 0usize;
                let mut best_d = f32::INFINITY;
                for e in 0..cb_size {
                    let ce = &cb[e * cb_dim..(e + 1) * cb_dim];
                    let dist = sq[e] - 2.0 * dot_f32(rt, ce);
                    if dist < best_d {
                        best_d = dist;
                        best_e = e;
                    }
                }
                best_e as i32
            })
            .collect();
        for t in 0..t_len {
            let e = layer_codes[t] as usize;
            let ce = &cb[e * cb_dim..(e + 1) * cb_dim];
            let rt = &mut res[t * cb_dim..(t + 1) * cb_dim];
            for d in 0..cb_dim {
                rt[d] -= ce[d];
            }
        }
        codes_out.extend_from_slice(&layer_codes);
    }
}

fn run_convnext_stage(stg: &UpsampleStage, x_ct: &[f32], t_len: usize) -> Vec<f32> {
    let c = stg.hidden;
    let pw = stg.pw_dim;
    // Depthwise causal conv k=7, groups=c
    let (dw_ct, _) = causal_conv1d_ct(
        x_ct,
        &stg.dw_w,
        Some(&stg.dw_b),
        c,
        c,
        t_len,
        stg.dw_k,
        1,
        1,
        c,
        PadMode::ConstantZero,
    );
    let mut out = x_ct.to_vec();
    let per_t: Vec<Vec<f32>> = (0..t_len)
        .into_par_iter()
        .map(|t| {
            let mut v = vec![0.0f32; c];
            for ch in 0..c {
                v[ch] = dw_ct[ch * t_len + t];
            }
            let mut ln = vec![0.0f32; c];
            layer_norm_into(&v, &stg.norm_w, &stg.norm_b, 1e-6, &mut ln);
            let mut h = vec![0.0f32; pw];
            for o in 0..pw {
                h[o] = gelu(dot_f32(&stg.pw1_w[o * c..(o + 1) * c], &ln) + stg.pw1_b[o]);
            }
            let mut y = vec![0.0f32; c];
            for o in 0..c {
                y[o] = (dot_f32(&stg.pw2_w[o * pw..(o + 1) * pw], &h) + stg.pw2_b[o])
                    * stg.gamma[o];
            }
            y
        })
        .collect();
    for t in 0..t_len {
        for ch in 0..c {
            out[ch * t_len + t] += per_t[t][ch];
        }
    }
    out
}

fn linear_f32_batch(w: &[f32], in_d: usize, out_d: usize, x: &[f32], _t_len: usize, y: &mut [f32]) {
    y.par_chunks_mut(out_d).enumerate().for_each(|(t, yt)| {
        let xt = &x[t * in_d..(t + 1) * in_d];
        for o in 0..out_d {
            yt[o] = dot_f32(&w[o * in_d..(o + 1) * in_d], xt);
        }
    });
}

#[cfg(haidass_mlx)]
pub struct MlxDecoder<'a> {
    codec: &'a Codec12Hz,
    model: crate::mlx::Model,
}

#[cfg(haidass_mlx)]
impl Codec12Hz {
    pub fn mlx(&self) -> Result<MlxDecoder<'_>> {
        let mut m = crate::mlx::Model::new(
            self.tfm_hd,
            self.tfm_rope_theta,
            self.tfm_eps,
            self.tfm_sliding_window,
        )?;
        m.put(
            "pre",
            &self.pre_conv_w,
            &[self.pre_conv_oc, self.pre_conv_ic, self.pre_conv_k],
        )?;
        m.vector("pre.bias", &self.pre_conv_b)?;
        let h = self.tfm_hidden;
        m.put("in", &self.tfm_in_w, &[h, self.tfm_latent])?;
        m.vector("in.bias", &self.tfm_in_b)?;
        for (i, layer) in self.tfm_layers.iter().enumerate() {
            for (key, v) in [
                ("norm", &layer.attn_norm),
                ("attn_scale", &layer.attn_scale),
                ("ffn_norm", &layer.ffn_norm),
                ("ffn_scale", &layer.ffn_scale),
            ] {
                m.vector(&format!("{i}.{key}"), v)?;
            }
            for (key, v, cols) in [
                ("q", &layer.q_w, h),
                ("k", &layer.k_w, h),
                ("v", &layer.v_w, h),
                ("o", &layer.o_w, self.tfm_heads * self.tfm_hd),
                ("gate", &layer.gate_w, h),
                ("up", &layer.up_w, h),
                ("down", &layer.down_w, self.tfm_ffn),
            ] {
                m.put(&format!("{i}.{key}"), v, &[v.len() / cols, cols])?;
            }
        }
        m.vector("norm", &self.tfm_norm_w)?;
        m.put("out", &self.tfm_out_w, &[self.tfm_latent, h])?;
        m.vector("out.bias", &self.tfm_out_b)?;
        for (i, st) in self.upsamples.iter().enumerate() {
            let p = format!("up{i}");
            m.put(
                &format!("{p}.conv"),
                &st.conv_w,
                &[st.conv_ic, st.conv_oc, st.conv_k],
            )?;
            m.put(&format!("{p}.dw"), &st.dw_w, &[st.hidden, 1, st.dw_k])?;
            m.put(&format!("{p}.pw1"), &st.pw1_w, &[st.pw_dim, st.hidden])?;
            m.put(&format!("{p}.pw2"), &st.pw2_w, &[st.hidden, st.pw_dim])?;
            for (key, v) in [
                ("conv.bias", &st.conv_b),
                ("dw.bias", &st.dw_b),
                ("norm", &st.norm_w),
                ("norm.bias", &st.norm_b),
                ("pw1.bias", &st.pw1_b),
                ("pw2.bias", &st.pw2_b),
                ("gamma", &st.gamma),
            ] {
                m.vector(&format!("{p}.{key}"), v)?;
            }
        }
        m.put(
            "dec_pre",
            &self.dec_pre_w,
            &[self.dec_pre_oc, self.dec_pre_ic, self.dec_pre_k],
        )?;
        m.vector("dec_pre.bias", &self.dec_pre_b)?;
        for (i, block) in self.dec_blocks.iter().enumerate() {
            let p = format!("dac{i}");
            m.vector(&format!("{p}.a"), &block.snake_a)?;
            m.vector(&format!("{p}.b"), &block.snake_b)?;
            m.put(
                &format!("{p}.conv"),
                &block.conv_t_w,
                &[block.ic, block.oc, block.conv_t_k],
            )?;
            m.vector(&format!("{p}.conv.bias"), &block.conv_t_b)?;
            for ru in &block.res_units {
                let r = format!("{p}.{}", ru.dilation);
                m.put(&format!("{r}.conv1"), &ru.conv1_w, &[block.oc, block.oc, 7])?;
                m.put(&format!("{r}.conv2"), &ru.conv2_w, &[block.oc, block.oc, 1])?;
                for (key, v) in [
                    ("act1.a", &ru.act1_a),
                    ("act1.b", &ru.act1_b),
                    ("conv1.bias", &ru.conv1_b),
                    ("act2.a", &ru.act2_a),
                    ("act2.b", &ru.act2_b),
                    ("conv2.bias", &ru.conv2_b),
                ] {
                    m.vector(&format!("{r}.{key}"), v)?;
                }
            }
        }
        m.vector("post.a", &self.dec_post_a)?;
        m.vector("post.b", &self.dec_post_b)?;
        m.put(
            "post",
            &self.dec_post_w,
            &[1, self.dec_post_ic, self.dec_post_k],
        )?;
        m.vector("post.bias", &self.dec_post_bias)?;
        Ok(MlxDecoder {
            codec: self,
            model: m,
        })
    }
}

#[cfg(haidass_mlx)]
impl MlxDecoder<'_> {
    pub fn decode(&mut self, codes: &[[i32; 16]]) -> Result<Vec<f32>> {
        self.codec.decode_chunks(codes, |chunk| {
            let input = self.codec.decode_rvq(chunk);
            let mut pcm = vec![0.; chunk.len() * CODEC_HOP_LENGTH];
            self.model
                .forward(0, &input, chunk.len(), &mut [], &mut pcm)?;
            Ok(pcm)
        })
    }
}
