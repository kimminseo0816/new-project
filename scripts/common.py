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
    "gpt2m": "openai-community/gpt2-medium",  # 345M: the GPT-2 with a published BLiMP number
    "roberta": "FacebookAI/roberta-base",
}
DIFFUSION = ("dream", "llada")
CAUSAL = ("qwen", "gpt2", "gpt2m")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLIMP_DIR = os.path.join(ROOT, "data", "blimp")
RESULTS_DIR = os.path.join(ROOT, "results")


def load_tokenizer(name):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODELS[name], trust_remote_code=True)


def start_token_candidates(tok, config):
    """Possible start tokens to put in front of a sentence, as [(source, id), ...].

    Scoring rule (decision log, 2026-11-17): every model gets one fixed start token,
    every sentence token is scored, and the start token is never masked or scored.
    The sources can disagree (Dream: the tokenizer says <|beginoftext|>, the config
    says 151643 = <|endoftext|>; Qwen's tokenizer has none), so all are listed, in
    order of preference, without duplicates.
    """
    found = []
    for source, tid in (("tokenizer.bos_token_id", tok.bos_token_id),
                        ("config.bos_token_id", getattr(config, "bos_token_id", None)),
                        ("tokenizer.eos_token_id", tok.eos_token_id)):
        if tid is not None and tid not in [t for _, t in found]:
            found.append((source, int(tid)))
    if not found:
        raise SystemExit("no start token found in the tokenizer or the config")
    return found


DEFAULT_DTYPE = {"dream": "bf16", "llada": "bf16", "qwen": "bf16", "gpt2": "fp32", "gpt2m": "fp32", "roberta": "fp32"}
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def load_model(name, device="cuda", dtype=None):
    """dtype: "bf16" or "fp32". None uses DEFAULT_DTYPE (BF16 for the 7-8B models)."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

    repo = MODELS[name]
    torch_dtype = DTYPES[dtype or DEFAULT_DTYPE[name]]
    if name in DIFFUSION:
        model = AutoModel.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch_dtype)
    elif name in CAUSAL:
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch_dtype)
    elif name == "roberta":
        model = AutoModelForMaskedLM.from_pretrained(repo, torch_dtype=torch_dtype)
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
    qwen, gpt2, gpt2m: causal, position i predicts token i+1.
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
