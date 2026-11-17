"""Shared helpers for the day-1 server tests.

Written 2026-11-16 on a machine without a GPU. Syntax-checked only; not yet run
against the real models.
"""
import glob
import os

import torch

MODELS = {
    "dream": "Dream-org/Dream-v0-Base-7B",
    "llada": "GSAI-ML/LLaDA-8B-Base",
    "qwen": "Qwen/Qwen2.5-7B",
    "gpt2": "openai-community/gpt2",
    "roberta": "FacebookAI/roberta-base",
}
DIFFUSION = ("dream", "llada")
CAUSAL = ("qwen", "gpt2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLIMP_DIR = os.path.join(ROOT, "data", "blimp")
RESULTS_DIR = os.path.join(ROOT, "results")


def load_tokenizer(name):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODELS[name], trust_remote_code=True)


def load_model(name, device="cuda"):
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

    repo = MODELS[name]
    if name in DIFFUSION:
        model = AutoModel.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16)
    elif name == "qwen":
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16)
    elif name == "gpt2":
        model = AutoModelForCausalLM.from_pretrained(repo)
    elif name == "roberta":
        model = AutoModelForMaskedLM.from_pretrained(repo)
    else:
        raise ValueError(f"unknown model: {name}")
    return model.to(device).eval()


@torch.no_grad()
def get_logits(name, model, ids, shift=True):
    """ids: LongTensor of shape (batch, length).

    dream: Dream's own sampler shifts logits one position to the right before
           using them, so that position i predicts token i. shift=True does the
           same. shift=False returns the raw output (used only to confirm the
           shift in the smoke test).
    llada: position i predicts token i, no shift.
    qwen, gpt2: causal, position i predicts token i+1.
    """
    if name == "dream":
        logits = model(input_ids=ids).logits
        if shift:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits
    return model(ids).logits


def load_blimp():
    """All 67 paradigms as one DataFrame (67,000 rows)."""
    import pandas as pd

    files = sorted(glob.glob(os.path.join(BLIMP_DIR, "*", "*.parquet")))
    if len(files) != 67:
        raise SystemExit(f"expected 67 parquet files under {BLIMP_DIR}, found {len(files)}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
