//! Process-local JSON Lines protocol for a single, fixed synthesis configuration.
use anyhow::Result;
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    text: String,
    output: PathBuf,
}

fn reply(result: Result<()>) -> Result<()> {
    let response = match result {
        Ok(()) => json!({"ok": true}),
        Err(err) => json!({"ok": false, "error": format!("{err:#}")}),
    };
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{response}")?;
    stdout.flush()?;
    Ok(())
}

pub fn run(
    first: Option<(&str, &Path)>,
    timeout: u64,
    mut synthesize: impl FnMut(&str, &Path) -> Result<()>,
) -> Result<()> {
    if let Some((text, output)) = first {
        reply(synthesize(text, output))?;
    }
    // Only the reader blocks on stdin. Model and GPU stream ownership stay on
    // the main thread, and the idle timer never expires during generation.
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    loop {
        let line = match rx.recv_timeout(Duration::from_secs(timeout)) {
            Ok(line) => line?,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => {
                eprintln!("[synth] idle timeout, unloading models");
                return Ok(());
            }
        };
        let result = serde_json::from_str::<Request>(&line)
            .map_err(anyhow::Error::from)
            .and_then(|request| synthesize(&request.text, &request.output));
        reply(result)?;
    }
}
