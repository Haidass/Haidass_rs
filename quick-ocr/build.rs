use std::{env, fs, path::PathBuf};

use sha2::{Digest, Sha256};

#[path = "src/model_specs.rs"]
mod model_specs;

fn main() {
    println!("cargo:rerun-if-env-changed=HAIDASS_QUICK_OCR_MODEL_DIR");
    if env::var_os("CARGO_FEATURE_EMBED_MODELS").is_none() {
        return;
    }
    let model_dir = PathBuf::from(
        env::var_os("HAIDASS_QUICK_OCR_MODEL_DIR")
            .expect("set HAIDASS_QUICK_OCR_MODEL_DIR to the directory with the three ONNX files"),
    );
    let output = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    for (name, checksum) in model_specs::MODELS {
        let path = model_dir.join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        let data =
            fs::read(&path).unwrap_or_else(|err| panic!("cannot read {}: {err}", path.display()));
        assert_eq!(
            format!("{:x}", Sha256::digest(&data)),
            checksum,
            "SHA256 of {name}"
        );
        fs::write(output.join(name), data)
            .expect("copy verified model into Cargo output directory");
    }
}
