"""Build a self-contained Metal-only MLX for the macOS arm64 CLI.

Use the same core revision, JIT sources, Metal C++ headers and fmt as MLX Swift.
The stock MLX JIT still needs a separate precompiled mlx.metallib for a few
operations. Embed those shaders too and compile them via MLX's library cache.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import re
import subprocess
import sys

CORE = "ce45c52505c8158ea48d2a54e8caae05efd86bfe"
SWIFT = "0.31.2"


def source(root, repo, ref, digest):
    archive = root / (repo + ".tar.gz")
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output",
                        archive, f"https://codeload.github.com/ml-explore/{repo}/tar.gz/{ref}"],
                       check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"{repo} source digest mismatch")
    subprocess.run(["tar", "-xzf", archive, "-C", root], check=True)
    return root / f"{repo}-{ref}"


def shader(file, seen):
    file = file.resolve()
    if file in seen:
        return ""
    seen.add(file)
    return re.sub(r'^\s*#include "([^"]+)"', lambda m: shader(file.parent / m[1], seen),
                  file.read_text().replace("#pragma once", ""), flags=re.MULTILINE)


def embedded_device(mlx, generated, out):
    # Each .metal translation unit has its own function constants. Keep them
    # separate, just as xcrun metal would. Only compile kernels used by synth.
    code = (mlx / "backend/metal/device.cpp").read_text()
    # CopyAllDevices may be empty on macOS VMs, even in a Metal-enabled
    # build. Turn this into a C++ exception so auto can retry on Rayon.
    probe = "auto devices = MTL::CopyAllDevices();"
    code = code.replace(probe, probe + """
  if (!devices || !devices->count()) {
    throw std::runtime_error("No Metal devices available");
  }""")
    dispatch = []
    for prefixes, name in [(("gemv",), "gemv"), (("rope",), "rope"), (("rms",), "rms_norm"),
                           (("layer_norm",), "layer_norm"), (("sdpa",), "scaled_dot_product_attention"),
                           (("depthwise_conv", "naive_unfold", "winograd"), "conv")]:
        text = shader(generated / "metal" / (name + ".metal"), set())
        condition = " || ".join(f'base_name.starts_with("{prefix}")' for prefix in prefixes)
        dispatch.append(f'if ({condition}) return get_library('
                        f'"embedded_{name}", [] {{ return R"msl({text})msl"; }});')
    begin = "default_library_ = load_default_library(device_);"
    use = "base_name, default_library_, hash_name,"
    if not all(code.count(key) == 1 for key in (begin, use, probe)):
        raise RuntimeError("Unexpected MLX Metal device implementation")
    code = code.replace(begin, "default_library_ = nullptr;").replace(
        use, "base_name, [&]() -> MTL::Library* {\n" + "\n".join(dispatch) +
        '\nthrow std::runtime_error("Unknown Metal kernel " + base_name); }(), hash_name,')
    out.write_text(code)


def build(root):
    root.mkdir(parents=True, exist_ok=True)
    core = source(root, "mlx", CORE,
                  "cdcdb14c78ce28ef042705a6c88f6cdbf4e4b4f5da6b2281dde64fa6e1c3c23a")
    vendor = source(root, "mlx-swift", SWIFT,
                    "05d2ccf5845bee1b3903f2137b16270397869a52888a73b9138fe7a2b7c0f40b") / "Source/Cmlx"
    mlx = core / "mlx"
    generated = vendor / "mlx-generated"
    embedded_device(mlx, generated, root / "embedded.cpp")
    files = [root / "embedded.cpp", vendor / "fmt/src/format.cc",
             mlx / "backend/cpu/eval.cpp", mlx / "backend/cpu/encoder.cpp", mlx / "backend/cuda/no_cuda.cpp"]
    for pattern in ["*.cpp", "backend/common/*.cpp", "backend/gpu/*.cpp",
                    "backend/no_cpu/*.cpp", "backend/metal/*.cpp",
                    "distributed/*.cpp", "distributed/*/no_*.cpp", "io/no_*.cpp", "io/load.cpp"]:
        files.extend(f for f in sorted(mlx.glob(pattern)) if f.relative_to(mlx).as_posix() not in
                     {"backend/metal/no_metal.cpp", "backend/metal/nojit_kernels.cpp", "backend/metal/device.cpp"})
    files.extend(sorted(generated.glob("*.cpp")))
    files = [file for file in files if not file.name.startswith(".")]
    flags = ["clang++", "-arch", "arm64", "-mmacosx-version-min=14.0", "-std=c++20",
             "-Os", "-DNDEBUG", "-fvisibility=hidden", "-fvisibility-inlines-hidden",
             "-D_METAL_", "-DMLX_STATIC", '-DMLX_VERSION="0.31.1"', '-DMETAL_PATH=""',
             "-I", core, "-I", vendor / "metal-cpp", "-I", vendor / "fmt/include",
             "-I", vendor / "json/single_include/nlohmann"]

    def compile_object(file):
        obj = root / ("-".join(file.relative_to(root).parts) + ".o")
        subprocess.run([*flags, "-c", file, "-o", obj], check=True)
        return obj

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        objects = list(pool.map(compile_object, files))
    subprocess.run(["libtool", "-static", "-o", root / "libmlx.a", *objects], check=True)
    (root / "include").write_text(str(core))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
