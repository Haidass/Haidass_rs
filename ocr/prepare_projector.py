"""Prepare Xiaomi-OCR-0 vision weights for Apple Silicon CPU inference."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from gguf import (
    GGMLQuantizationType as TensorType,
    GGUFEndian,
    GGUFReader,
    GGUFWriter,
    LlamaFileType,
    dequantize,
    quantize,
)

VISION_CONFIG = {
    "general.architecture": "clip",
    "clip.projector_type": "qwen3vl_merger",
    "clip.vision.patch_size": 16,
    "clip.vision.spatial_merge_size": 2,
    "clip.vision.embedding_length": 768,
    "clip.vision.block_count": 12,
    "clip.vision.projection_dim": 1024,
}


def convert(source: Path, output: Path, precision: str) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    reader = GGUFReader(source)
    for key, expected in VISION_CONFIG.items():
        field = reader.fields.get(key)
        if field is None or field.contents() != expected:
            raise ValueError(f"Unexpected Xiaomi-OCR-0 projector metadata: {key}")
    if reader.endianess != GGUFEndian.LITTLE:
        raise ValueError("Expected a little-endian projector")

    matrix_types = (TensorType.BF16, TensorType.F16)
    matrices = [
        tensor for tensor in reader.tensors
        if len(tensor.shape) == 2 and tensor.tensor_type in matrix_types
        and tensor.name != "v.position_embd.weight"
    ]
    if len(matrices) != 50:
        raise ValueError("Expected 50 BF16/FP16 matrices in the Xiaomi-OCR-0 projector")
    matrix_names = {tensor.name for tensor in matrices}
    file_type = (
        LlamaFileType.MOSTLY_F16 if precision == "fp16" else LlamaFileType.MOSTLY_Q8_0
    )
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        writer = GGUFWriter(temp_path, VISION_CONFIG["general.architecture"])
        try:
            for key, field in reader.fields.items():
                if key.startswith("GGUF.") or key in ("general.architecture", "general.file_type"):
                    continue
                types = field.types
                if key == "general.alignment":
                    writer.add_custom_alignment(field.contents())
                else:
                    subtype = types[1] if len(types) > 1 else None
                    writer.add_key_value(key, field.contents(), types[0], subtype)
            writer.add_file_type(file_type)
            for tensor in reader.tensors:
                data = tensor.data
                tensor_type = tensor.tensor_type
                if tensor.name in matrix_names:
                    dense = dequantize(data, tensor_type)
                    if not np.isfinite(dense).all():
                        raise ValueError(f"Non-finite values in {tensor.name}")
                    if precision == "fp16":
                        if np.max(np.abs(dense)) > np.finfo(np.float16).max:
                            raise ValueError(f"Values cannot be represented as FP16: {tensor.name}")
                        data = dense.astype(np.float16)
                        tensor_type = TensorType.F16
                    else:
                        data = quantize(dense, TensorType.Q8_0)
                        tensor_type = TensorType.Q8_0
                writer.add_tensor(tensor.name, data, raw_dtype=tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists: {output}")
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original BF16/F16 vision projector GGUF")
    parser.add_argument("output", type=Path, help="New projector GGUF")
    parser.add_argument("--precision", choices=("fp16", "q8_0"), default="fp16")
    args = parser.parse_args()
    try:
        convert(args.source, args.output, args.precision)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
