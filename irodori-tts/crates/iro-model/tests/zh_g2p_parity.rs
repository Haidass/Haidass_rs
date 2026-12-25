use iro_model::{
    detect_auto_lang, init_zh_g2p, prepare_transcript_text, strip_annotation_tags, zh_to_pinyin,
    G2pMode, IrodoriTokenizer, TextLang, ZhG2p,
};
use serde::Deserialize;
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct ParityVector {
    input: String,
    expected_auto_lang: String,
    c_glued: String,
    a_space: String,
    token_ids_c: Vec<u32>,
}

#[test]
fn test_zh_g2p_parity_and_speed() {
    let t_init = Instant::now();
    init_zh_g2p();
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    println!("Rust ZhG2p cold init: {init_ms:.2} ms");

    // 1. Core unit sanity (always runs even without external files)
    let demo = "喂！<whisper>这只猫开心得不得了</whisper>，我第一名顺路得去买一点儿东西[laughs]，真的不会错啦！";
    let demo_out = prepare_transcript_text(demo, TextLang::Auto);
    assert_eq!(
        demo_out,
        "wei4! <whisper>zhe4zhi1 mao1 kai1xin1de5 bu4de2liao3</whisper>, wo3 di4yi1ming2 shun4lu4dei3 qu4 mai3 yi4dianr3 dong1xi5[laughs], zhen1de5 bu2hui4cuo4 la5!"
    );

    // Tag invariance check
    let stripped_in = strip_annotation_tags(demo);
    assert_eq!(
        strip_annotation_tags(&demo_out),
        zh_to_pinyin(&stripped_in, G2pMode::CGlued)
    );

    // Auto routing check
    assert_eq!(detect_auto_lang("こんにちは！今日もいい天気ですね。"), TextLang::Ja);
    assert_eq!(detect_auto_lang("ni3 hao3, zhe4 shi4 pin1yin1."), TextLang::Raw);
    assert_eq!(detect_auto_lang("今天天气真好！"), TextLang::Zh);
    assert_eq!(
        prepare_transcript_text("大丈夫", TextLang::Ja),
        "大丈夫"
    );

    // User dict hot override check
    let tmp_dict = std::env::temp_dir().join("iro_test_zh_user_dict.tsv");
    std::fs::write(&tmp_dict, "# custom test\n重云\tchong2 yun2\n长离\tchang2 li2\n").unwrap();
    let mut custom = ZhG2p::new();
    assert_eq!(custom.load_user_dict_file(&tmp_dict).unwrap(), 2);
    let _ = std::fs::remove_file(&tmp_dict);
    let custom_out = custom.convert("重云和长离一起出门了。", G2pMode::CGlued);
    assert!(
        custom_out.contains("chong2yun2") && custom_out.contains("chang2li2"),
        "user dict override failed: {custom_out}"
    );

    // 2. Optional full parity vector + ModernBERT token ID equality check (set IRO_ZH_PARITY_VECTORS / IRO_TOKENIZER_DIR)
    let Some(vec_env) = std::env::var_os("IRO_ZH_PARITY_VECTORS") else {
        println!("Skipping external parity vectors (IRO_ZH_PARITY_VECTORS not set)");
        return;
    };
    let vec_path = Path::new(&vec_env);
    if !vec_path.is_file() {
        println!("Skipping external parity vectors (file not present)");
        return;
    }
    let raw = std::fs::read_to_string(vec_path).expect("read vectors");
    let vectors: Vec<ParityVector> = serde_json::from_str(&raw).expect("parse vectors");

    let tok = std::env::var_os("IRO_TOKENIZER_DIR")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_dir())
        .map(|p| IrodoriTokenizer::from_dir(&p, false).expect("load tokenizer"));

    let mut mismatches = 0usize;
    let mut tok_mismatches = 0usize;
    for (idx, v) in vectors.iter().enumerate() {
        let got_lang = match detect_auto_lang(&v.input) {
            TextLang::Zh => "zh",
            TextLang::Ja => "ja",
            TextLang::Raw | TextLang::Auto => "raw",
        };
        assert_eq!(
            got_lang, v.expected_auto_lang,
            "auto lang mismatch #{idx}: input={:?}",
            v.input
        );

        let got_c = prepare_transcript_text(&v.input, TextLang::Auto);
        if got_c != v.c_glued {
            mismatches += 1;
            println!(
                "  [MISMATCH C #{idx}]\n    in  = {}\n    py  = {}\n    rs  = {}",
                v.input, v.c_glued, got_c
            );
        }
        if v.expected_auto_lang == "zh" {
            let got_a = zh_to_pinyin(&v.input, G2pMode::ASpace);
            if got_a != v.a_space {
                mismatches += 1;
                println!(
                    "  [MISMATCH A #{idx}]\n    in  = {}\n    py  = {}\n    rs  = {}",
                    v.input, v.a_space, got_a
                );
            }
        }
        if let Some(ref t) = tok {
            let got_ids = t.encode_raw(&got_c, Some(false)).unwrap();
            if got_ids != v.token_ids_c {
                tok_mismatches += 1;
                println!(
                    "  [TOKEN MISMATCH #{idx}] in={} py_len={} rs_len={}",
                    v.input,
                    v.token_ids_c.len(),
                    got_ids.len()
                );
            }
        }
    }

    // 3. Warm throughput benchmark (release mode!)
    let bench_iters = 2000usize;
    let t0 = Instant::now();
    let mut sink = 0usize;
    for _ in 0..bench_iters {
        let s = prepare_transcript_text(demo, TextLang::Auto);
        sink += s.len();
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1e6 / bench_iters as f64;
    println!(
        "PARITY SUMMARY: vectors={}, str_mismatches={}, tok_mismatches={}, warm_latency={:.1} us/sentence ({:.4} ms) [sink={}]",
        vectors.len(),
        mismatches,
        tok_mismatches,
        avg_us,
        avg_us / 1000.0,
        sink
    );
    assert_eq!(mismatches, 0, "{mismatches} string parity mismatches!");
    assert_eq!(tok_mismatches, 0, "{tok_mismatches} ModernBERT token ID mismatches!");
}
