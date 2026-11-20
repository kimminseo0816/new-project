"""Download models and BLiMP from Hugging Face.

Usage:  python scripts/download.py dream llada qwen gpt2 roberta blimp
Models go to the Hugging Face cache (set HF_HOME first if your home directory is small).
BLiMP goes to data/blimp/ inside the project.
"""
import os
import sys

from huggingface_hub import snapshot_download

from common import BLIMP_DIR, MODELS

# Sizes from the Hugging Face file listings on 2026-11-16.
EXPECTED_GB = {"dream": 15.24, "llada": 16.04, "qwen": 15.24, "gpt2": 0.55, "roberta": 0.50, "blimp": 0.004}
# gpt2 and roberta repos also hold TensorFlow, Flax, Rust and ONNX copies. Skip them.
SMALL_ONLY = {"allow_patterns": ["*.json", "*.txt", "model.safetensors"], "ignore_patterns": ["onnx/*"]}


def dir_size_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))  # follows cache symlinks
    return total / 1e9


def main():
    names = sys.argv[1:]
    if not names:
        raise SystemExit(__doc__)
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        if name == "blimp":
            path = snapshot_download("nyu-mll/blimp", repo_type="dataset", local_dir=BLIMP_DIR)
        elif name in ("gpt2", "gpt2m", "roberta"):
            path = snapshot_download(MODELS[name], **SMALL_ONLY)
        elif name in MODELS:
            path = snapshot_download(MODELS[name])
        else:
            raise SystemExit(f"unknown name: {name}. Choose from {list(MODELS) + ['blimp']}")
        got = dir_size_gb(path)
        print(f"path: {path}")
        if name not in EXPECTED_GB:
            print(f"size: {got:.2f} GB (no expected size on record)")
            continue
        exp = EXPECTED_GB[name]
        ok = abs(got - exp) <= max(0.05, 0.02 * exp)
        print(f"size: {got:.2f} GB (expected about {exp} GB) -> {'PASS' if ok else 'CHECK: size differs'}")


if __name__ == "__main__":
    main()
