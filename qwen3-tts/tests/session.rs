//! Optional end-to-end check using installed weights. Does not fetch models.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
};

#[test]
#[ignore = "requires QWEN3_TTS_TEST_{TALKER,CODEC,VOICE} paths"]
fn session_recovers_and_resets_between_utterances() -> Result<()> {
    let dir = env::temp_dir().join(format!("qwen3-tts-serve-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let mut child = Command::new(env!("CARGO_BIN_EXE_haidass-qwen3-tts"))
        .args(["synth", "--serve", "--max-tokens", "4", "--talker"])
        .arg(env::var("QWEN3_TTS_TEST_TALKER")?)
        .arg("--tokenizer")
        .arg(env::var("QWEN3_TTS_TEST_CODEC")?)
        .arg("--voice")
        .arg(env::var("QWEN3_TTS_TEST_VOICE")?)
        .args(["--backend", if cfg!(haidass_mlx) { "mlx" } else { "cpu" }])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    for (i, text) in ["早上好。", "", "今天想聊点什么？", "早上好。"]
        .iter()
        .enumerate()
    {
        let output = dir.join(format!("{i}.wav"));
        let request = json!({"text":text, "output":output});
        writeln!(input, "{request}")?;
        let response: Value = serde_json::from_str(&lines.next().expect("missing response")?)?;
        ensure!(response["ok"] == !text.is_empty(), "{response}");
        ensure!(output.is_file() == !text.is_empty());
    }
    drop(input);
    ensure!(child.wait()?.success());
    let first = fs::read(dir.join("0.wav"))?;
    ensure!(first == fs::read(dir.join("3.wav"))?);
    ensure!(first != fs::read(dir.join("2.wav"))?);
    fs::remove_dir_all(dir)?;
    Ok(())
}
