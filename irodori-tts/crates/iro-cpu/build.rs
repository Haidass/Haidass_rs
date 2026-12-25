use std::{env, fs, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    assert!(
        command
            .status()
            .expect("failed to start build tool")
            .success(),
        "failed to run {command:?}"
    );
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(haidass_mlx)");
    println!("cargo:rerun-if-changed=../../../qwen3-tts/mlx/build.py");
    println!("cargo:rerun-if-changed=mlx/inference.cpp");
    if env::var_os("CARGO_FEATURE_MLX").is_none()
        || env::var("TARGET").unwrap() != "aarch64-apple-darwin"
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let native = out.join("native");
    let script = fs::read("../../../qwen3-tts/mlx/build.py").unwrap();
    if fs::read(native.join("build.py")).ok().as_ref() != Some(&script)
        || !native.join("libmlx.a").is_file()
        || !native.join("include").is_file()
    {
        run(Command::new("python3").arg("../../../qwen3-tts/mlx/build.py").arg(&native));
        fs::write(native.join("build.py"), script).unwrap();
    }
    let include = fs::read_to_string(native.join("include")).unwrap();
    run(Command::new("clang++")
        .args([
            "-arch",
            "arm64",
            "-std=c++20",
            "-mmacosx-version-min=14.0",
            "-DMLX_STATIC",
            "-O3",
            "-DNDEBUG",
            "-I",
            &include,
            "-c",
            "mlx/inference.cpp",
            "-o",
        ])
        .arg(out.join("inference.o")));
    run(Command::new("libtool")
        .args(["-static", "-o"])
        .arg(out.join("libinference.a"))
        .arg(out.join("inference.o")));
    println!("cargo:rustc-cfg=haidass_mlx");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", native.display());
    println!("cargo:rustc-link-lib=static=inference");
    println!("cargo:rustc-link-lib=static=mlx");
    // rustc passes -nodefaultlibs. MLX uses Clang's availability checks.
    let resources = Command::new("clang++")
        .arg("-print-resource-dir")
        .output()
        .unwrap();
    let resources = String::from_utf8(resources.stdout).unwrap();
    println!(
        "cargo:rustc-link-search=native={}/lib/darwin",
        resources.trim()
    );
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
    println!("cargo:rustc-link-arg=-mmacosx-version-min=14.0");
    println!("cargo:rustc-link-lib=c++");
    for framework in ["Foundation", "Metal", "QuartzCore", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
