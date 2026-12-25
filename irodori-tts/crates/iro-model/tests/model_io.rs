use iro_model::{
    build_duration_token_layout, build_pdd_schedule, build_rf_schedule, load_precomputed_latent,
    load_reference_wav_48k, normalize_text, tag_dropout_text, FlowMode, IrodoriTokenizer,
    LogicalWeight, PtArchive, SafeTensorsCheckpoint, WeightDType,
};
use std::path::PathBuf;

fn env_path(key: &str, default: &str) -> PathBuf {
    std::env::var_os(key)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default))
}

#[test]
fn test_load_all_three_safetensors_checkpoints() {
    let rf_ckpt = env_path("IRO_RF_CHECKPOINT", "models/Irodori-TTS-v5-Small/model.safetensors");
    let pdd_ckpt = env_path("IRO_PDD_CHECKPOINT", "models/dena-pdd/4step/model.safetensors");
    let pdd_int8_ckpt = env_path("IRO_PDD_INT8_CHECKPOINT", "models/dena-pdd/4step-int8wo/model.safetensors");
    if !rf_ckpt.is_file() || !pdd_ckpt.is_file() || !pdd_int8_ckpt.is_file() {
        eprintln!("skipping checkpoint IO test: local model weights not present");
        return;
    }

    let rf = SafeTensorsCheckpoint::open(&rf_ckpt).expect("open RF40");
    assert_eq!(rf.flow_mode, FlowMode::RfVelocity);
    assert!(!rf.is_int8_wo);
    assert_eq!(rf.tensor_count(), 1027);
    assert_eq!(rf.model_config.model_dim, 1280);
    assert_eq!(rf.text_config.num_hidden_layers, 25);
    assert_eq!(rf.text_config.global_rope_theta, 160_000.0);
    assert_eq!(rf.text_config.local_rope_theta, 10_000.0);

    let pdd = SafeTensorsCheckpoint::open(&pdd_ckpt).expect("open PDD4");
    assert_eq!(pdd.flow_mode, FlowMode::Pdd4Step);
    assert!(!pdd.is_int8_wo);
    assert_eq!(pdd.tensor_count(), 1027);
    let (shape, dtype, _) = pdd.raw_bytes("out_proj.weight").unwrap();
    assert_eq!(shape, &[128, 1280]);
    assert_eq!(dtype, WeightDType::F32);

    let int8 = SafeTensorsCheckpoint::open(&pdd_int8_ckpt).expect("open PDD4-INT8");
    assert_eq!(int8.flow_mode, FlowMode::Pdd4Step);
    assert!(int8.is_int8_wo);
    assert_eq!(int8.tensor_count(), 1571);
    match int8.logical_weight("blocks.0.attention.wq.weight").unwrap() {
        LogicalWeight::Int8WeightOnly {
            shape,
            qdata,
            scale_bf16,
        } => {
            assert_eq!(shape, vec![1280, 1280]);
            assert_eq!(qdata.len(), 1280 * 1280);
            assert_eq!(scale_bf16.len(), 1280);
        }
        _ => panic!("expected Int8WeightOnly for blocks.0.attention.wq.weight"),
    }
    let (sh, deq) = int8.read_bf16("blocks.0.attention.wq.weight").unwrap();
    assert_eq!(sh, vec![1280, 1280]);
    assert!(deq.iter().all(|v| v.to_f32().is_finite()));

    // On-demand embedding row read
    let (dim, emb) = rf
        .read_embedding_rows_bf16(
            "pretrained_text_backbone.backbone.embeddings.tok_embeddings.weight",
            &[1, 3570, 102400],
        )
        .unwrap();
    assert_eq!(dim, 768);
    assert_eq!(emb.len(), 3 * 768);
    assert!(emb.iter().all(|v| v.to_f32().is_finite()));
}

#[test]
fn test_tokenizer_matches_pytorch_golden_bit_exact() {
    let tok_dir = env_path("IRO_TOKENIZER_DIR", "models/Irodori-TTS-v5-Small/tokenizer");
    if !tok_dir.is_dir() {
        eprintln!("skipping tokenizer test: set IRO_TOKENIZER_DIR");
        return;
    }
    let tok = IrodoriTokenizer::from_dir(&tok_dir, true).expect("load tokenizer");
    assert_eq!(tok.bos_token_id, 1);
    assert_eq!(tok.pad_token_id, 3);
    assert_eq!(tok.vocab_size(), 102_414);

    let cases: [(&str, &str, &[u32], Option<&[u32]>); 4] = [
        (
            "こんにちは。今日はいい天気ですね。",
            "こんにちは。今日はいい天気ですね。",
            &[1, 3570, 278, 1707, 89754, 875, 278],
            None,
        ),
        (
            "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>！",
            "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>!",
            &[
                1, 376, 18680, 6888, 421, 90358, 379, 12943, 275, 102400, 25056, 22749, 311, 661,
                102401, 393,
            ],
            Some(&[1, 12943, 275, 25056, 22749, 311, 661, 393]),
        ),
        (
            "「えっ……本当に！？」",
            "えっ……本当に!?",
            &[1, 21470, 1759, 1385, 6898],
            None,
        ),
        (
            "Voice: 落ち着いた低めの声の男性",
            "Voice: 落ち着いた低めの声の男性",
            &[1, 32832, 287, 271, 14494, 39917, 8458, 32697],
            None,
        ),
    ];

    for (raw, exp_norm, exp_ids, exp_td_ids) in cases {
        let norm = normalize_text(raw, true);
        assert_eq!(norm, exp_norm, "norm mismatch for {raw}");
        let ids = tok.encode_raw(&norm, None).unwrap();
        assert_eq!(ids.as_slice(), exp_ids, "token ids mismatch for {raw}");
        let td = tag_dropout_text(&norm);
        match (td, exp_td_ids) {
            (Some(t), Some(e)) => {
                let tids = tok.encode_raw(&t, None).unwrap();
                assert_eq!(tids.as_slice(), e, "tag_dropout ids mismatch for {raw}");
            }
            (None, None) => {}
            other => panic!("tag_dropout mismatch for {raw}: {other:?}"),
        }
    }
}

#[test]
fn test_duration_token_layout_scopes_and_brackets() {
    let rf_ckpt = env_path("IRO_RF_CHECKPOINT", "models/Irodori-TTS-v5-Small/model.safetensors");
    if !rf_ckpt.is_file() {
        eprintln!("skipping duration layout test: set IRO_RF_CHECKPOINT");
        return;
    }
    let rf = SafeTensorsCheckpoint::open(&rf_ckpt).unwrap();
    let (_, bracket_codes) = rf.read_i8("duration_predictor.bracket_codes").unwrap();
    assert_eq!(bracket_codes.len(), 102_414);
    let pairs = rf.model_config.scope_token_pairs();
    assert_eq!(pairs.len(), 7);
    assert_eq!(pairs[0], (102_400, 102_401));

    let ids = [
        1, 376, 18680, 6888, 421, 90358, 379, 12943, 275, 102400, 25056, 22749, 311, 661, 102401,
        393,
    ];
    let layout = build_duration_token_layout(&ids, &bracket_codes, &pairs);
    assert_eq!(layout.num_units, 1);
    assert_eq!(layout.unit[0], -1);
    for i in 1..=6 {
        assert_eq!(layout.unit[i], 0, "idx {i} should be in unit 0");
        assert!(layout.silent[i]);
    }
    assert!(layout.silent[9] && layout.silent[14]);
    for i in 10..=13 {
        assert!(!layout.silent[i]);
        assert_eq!(layout.scope_source[i][0], 9);
    }
    assert_eq!(layout.scope_source[15][0], -1);
}

#[test]
fn test_dacvae_pth_archive_and_golden_audio_latents() {
    // Schedules sanity (always runs without external weights)
    let rf_t = build_rf_schedule(40, "linear", -1.0).unwrap();
    assert_eq!(rf_t.len(), 41);
    assert!((rf_t[0] - 0.999).abs() < 1e-6 && rf_t[40] == 0.0);
    let pdd_t = build_pdd_schedule(4).unwrap();
    assert_eq!(pdd_t.len(), 5);
    assert!((pdd_t[0] - 1.0).abs() < 1e-6);
    assert!((pdd_t[2] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    assert_eq!(pdd_t[4], 0.0);

    let dacvae_pth = env_path("IRO_CODEC_PATH", "models/Semantic-DACVAE-Japanese-32dim/weights.pth");
    let golden_dir = env_path("IRO_GOLDEN_DIR", "golden");
    let golden_ref_wav = golden_dir.join("ref_2s.wav");
    let golden_ref_lat = golden_dir.join("ref_2s_latent.f32");
    if !dacvae_pth.is_file() || !golden_ref_wav.is_file() || !golden_ref_lat.is_file() {
        eprintln!("skipping DACVAE archive test: local codec weights or golden fixtures not present");
        return;
    }

    let pt = PtArchive::open(&dacvae_pth).expect("open DACVAE weights.pth");
    assert_eq!(pt.tensor_count(), 317);
    let (sh, wv) = pt.read_f32("decoder.model.0.weight_v").unwrap();
    assert_eq!(sh, vec![1536, 1024, 7]);
    assert_eq!(wv.len(), 1536 * 1024 * 7);
    assert!(wv.iter().all(|v| v.is_finite()));

    let (sh_a, alpha) = pt.read_f32("decoder.wm_model.encoder_block.pre.0.alpha").unwrap();
    assert_eq!(sh_a, vec![1, 96, 1]);
    assert!(alpha.iter().all(|v| v.is_finite()));

    let wav = load_reference_wav_48k(&golden_ref_wav, Some(-16.0), true, Some(120.0))
        .expect("load ref wav");
    assert_eq!(wav.len(), 96_000);
    let peak = wav.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(peak > 0.1 && peak <= 1.0, "unexpected normalized peak {peak}");

    let (frames, lat) = load_precomputed_latent(&golden_ref_lat, 32).unwrap();
    assert_eq!(frames, 50);
    assert_eq!(lat.len(), 50 * 32);
}
