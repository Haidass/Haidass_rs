use haidass_qwen3_tts::bpe::BpeTokenizer;
use haidass_qwen3_tts::gguf::{GgmlType, dequant_row, dot_f32, dot_row};
use haidass_qwen3_tts::nn::{
    PadMode, causal_conv1d_ct, causal_trans_conv1d_ct, rms_norm_into, rope_neox_1d_inplace,
    snake_beta_ct,
};
use haidass_qwen3_tts::sampling::{Rng, apply_repetition_penalty, apply_suppress, sample_top_k_p};
use haidass_qwen3_tts::speaker_encoder::compute_log_mel_128;
use haidass_qwen3_tts::voice::QVoicePack;
use haidass_qwen3_tts::wav::{SAMPLE_RATE, read_wav_mono_resampled, write_wav_pcm16};
use half::{bf16, f16};

#[test]
fn test_gguf_dequant_and_dot_consistency() {
    let n = 256usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031 - 1.5).sin()).collect();

    // F16
    let f16_bytes: Vec<u8> = (0..n)
        .flat_map(|i| f16::from_f32(((i as f32) * 0.07).cos()).to_le_bytes())
        .collect();
    let mut deq = vec![0.0f32; n];
    dequant_row(GgmlType::F16, &f16_bytes, &mut deq);
    assert!((dot_f32(&deq, &x) - dot_row(GgmlType::F16, &f16_bytes, &x)).abs() < 1e-4);

    // BF16
    let bf16_bytes: Vec<u8> = (0..n)
        .flat_map(|i| bf16::from_f32(((i as f32) * 0.09).sin()).to_le_bytes())
        .collect();
    dequant_row(GgmlType::BF16, &bf16_bytes, &mut deq);
    assert!((dot_f32(&deq, &x) - dot_row(GgmlType::BF16, &bf16_bytes, &x)).abs() < 1e-4);

    // Q8_0 (8 blocks of 34 bytes)
    let mut q8_bytes = Vec::new();
    for b in 0..8 {
        q8_bytes.extend_from_slice(&f16::from_f32(0.05 * (b + 1) as f32).to_le_bytes());
        for j in 0..32 {
            q8_bytes.push((((b * 13 + j * 7) % 200) as i32 - 100) as i8 as u8);
        }
    }
    dequant_row(GgmlType::Q8_0, &q8_bytes, &mut deq);
    assert!((dot_f32(&deq, &x) - dot_row(GgmlType::Q8_0, &q8_bytes, &x)).abs() < 1e-3);

    // Q4_K (1 block = 144 bytes)
    let mut q4k = vec![0u8; 144];
    q4k[0..2].copy_from_slice(&f16::from_f32(0.12).to_le_bytes());
    q4k[2..4].copy_from_slice(&f16::from_f32(0.04).to_le_bytes());
    for i in 4..144 {
        q4k[i] = ((i * 37 + 11) % 251) as u8;
    }
    dequant_row(GgmlType::Q4K, &q4k, &mut deq);
    assert!((dot_f32(&deq, &x) - dot_row(GgmlType::Q4K, &q4k, &x)).abs() < 1e-3);

    // Q5_K (1 block = 176 bytes)
    let mut q5k = vec![0u8; 176];
    q5k[0..2].copy_from_slice(&f16::from_f32(0.08).to_le_bytes());
    q5k[2..4].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
    for i in 4..176 {
        q5k[i] = ((i * 29 + 7) % 251) as u8;
    }
    dequant_row(GgmlType::Q5K, &q5k, &mut deq);
    assert!((dot_f32(&deq, &x) - dot_row(GgmlType::Q5K, &q5k, &x)).abs() < 1e-3);

    // Q6_K (1 block = 210 bytes)
    let mut q6k = vec![0u8; 210];
    for i in 0..208 {
        q6k[i] = ((i * 41 + 3) % 251) as u8;
    }
    q6k[208..210].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
    dequant_row(GgmlType::Q6K, &q6k, &mut deq);
    assert!((dot_f32(&deq, &x) - dot_row(GgmlType::Q6K, &q6k, &x)).abs() < 1e-3);
}

#[test]
fn test_bpe_specials_and_merges() {
    let tokens: Vec<String> = vec![
        "a".into(),
        "b".into(),
        "ab".into(),
        "c".into(),
        "<|im_start|>".into(),
        "<|im_end|>".into(),
    ];
    let merges: Vec<String> = vec!["a b".into()];
    let tok = BpeTokenizer::from_vocab_merges(&tokens, &merges);
    let ids = tok.encode("<|im_start|>abc<|im_end|>");
    assert_eq!(ids, vec![4, 2, 3, 5]);
}

#[test]
fn test_sampling_suppress_and_rep_penalty() {
    let mut logits = vec![1.0f32; 3072];
    logits[2150] = 5.0; // eos
    logits[2500] = 10.0; // reserved, must be suppressed
    apply_suppress(&mut logits, 2048, 3072, 2150);
    assert!(logits[2500].is_infinite() && logits[2500].is_sign_negative());
    assert!((logits[2150] - 5.0).abs() < 1e-6);

    let mut rng = Rng::new(42);
    let greedy = sample_top_k_p(&mut logits.clone(), 0.0, 50, 1.0, 1.0, &[], &mut rng);
    assert_eq!(greedy, 2150);

    let mut l2 = vec![2.0, -2.0, 1.0];
    apply_repetition_penalty(&mut l2, &[0, 1], 2.0);
    assert!((l2[0] - 1.0).abs() < 1e-6);
    assert!((l2[1] - (-4.0)).abs() < 1e-6);
}

#[test]
fn test_nn_primitives_and_mel() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let w = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    rms_norm_into(&x, &w, 1e-6, &mut out);
    let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
    assert!((mean_sq - 1.0).abs() < 1e-4);

    let mut head = [1.0f32, 0.0, 0.0, 1.0];
    rope_neox_1d_inplace(&mut head, 0, 1_000_000.0);
    assert!((head[0] - 1.0).abs() < 1e-6);

    let mut sb = vec![0.5f32; 8];
    snake_beta_ct(&mut sb, &[0.0, 0.0], &[0.0, 0.0], 2, 4);
    assert!(sb[0] > 0.5);

    // Causal conv1d & trans_conv1d shape check
    let (c_out, t_out) = causal_conv1d_ct(
        &vec![1.0f32; 4 * 10],
        &vec![0.1f32; 8 * 4 * 3],
        None,
        4,
        8,
        10,
        3,
        1,
        1,
        1,
        PadMode::ConstantZero,
    );
    assert_eq!(t_out, 10);
    assert_eq!(c_out.len(), 8 * 10);

    let (tc_out, t_up) = causal_trans_conv1d_ct(
        &vec![1.0f32; 4 * 5],
        &vec![0.1f32; 4 * 2 * 4],
        None,
        4,
        2,
        5,
        4,
        2,
    );
    assert_eq!(t_up, 10);
    assert_eq!(tc_out.len(), 2 * 10);

    // Mel spectrogram on 0.5s sine wave
    let wav: Vec<f32> = (0..12000)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24000.0).sin() * 0.5)
        .collect();
    let (mel, frames) = compute_log_mel_128(&wav, 24000);
    assert!(frames > 40);
    assert_eq!(mel.len(), 128 * frames);
    assert!(mel.iter().all(|v| v.is_finite()));
}

#[test]
fn test_qvoice_and_wav_roundtrip() {
    let dir = std::env::temp_dir().join("haidass_qwen3_tts_test");
    std::fs::create_dir_all(&dir).unwrap();

    let emb: Vec<f32> = (0..1024).map(|i| i as f32 * 0.001).collect();
    let codes: Vec<i32> = (0..(16 * 5)).map(|i| i as i32).collect();
    let pack = QVoicePack::new_cloned(
        "test_clone".into(),
        "Test Clone".into(),
        Some("qwen-talker-0.6b-base-Q4_K_M.gguf".into()),
        "chinese".into(),
        &emb,
        Some("测试语音克隆".into()),
        Some((&codes, 16, 5)),
    );
    let vp = dir.join("test_clone.qvoice");
    pack.save(&vp).unwrap();
    let loaded = QVoicePack::load(&vp).unwrap();
    assert_eq!(loaded.decode_speaker_embedding().unwrap().unwrap(), emb);
    let (lc, lg, lf) = loaded.decode_ref_codes().unwrap().unwrap();
    assert_eq!((lg, lf), (16, 5));
    assert_eq!(lc, codes);

    let wav_path = dir.join("test.wav");
    let samples: Vec<f32> = (0..4800)
        .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / SAMPLE_RATE as f32).sin() * 0.4)
        .collect();
    write_wav_pcm16(&wav_path, &samples, SAMPLE_RATE).unwrap();
    let read_back = read_wav_mono_resampled(&wav_path, SAMPLE_RATE).unwrap();
    assert_eq!(read_back.len(), samples.len());
    for (a, b) in samples.iter().zip(read_back.iter()) {
        assert!((a - b).abs() < 1e-3);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
