"""Load one model and check that it behaves sensibly.

Usage:  python scripts/smoke_test.py dream      (also: llada, qwen, gpt2)

dream, llada: mask the word "Paris" in a sentence and print the top-5 predictions.
              For dream this is done with and without the one-position logit shift.
qwen, gpt2:   next-word prediction, plus two minimal pairs scored left to right.
"""
import sys
import time

import torch

from common import CAUSAL, DIFFUSION, get_logits, load_model, load_tokenizer, start_token_candidates

SENTENCE = "The Eiffel Tower is located in the city of Paris, the capital of France."
PREFIX = "The Eiffel Tower is located in the city of"
PAIRS = [
    ("The cats are sleeping.", "The cats is sleeping."),
    ("The boy who likes the girls is tall.", "The boy who likes the girls are tall."),
]


def top5(tok, logits_row):
    probs = logits_row.float().softmax(-1)
    p, i = probs.topk(5)
    return [(tok.decode([int(t)]), round(float(pp), 3)) for pp, t in zip(p, i)]


def diffusion_test(name, model, tok):
    default_ids = tok(SENTENCE)["input_ids"]
    print("default tokenization, first 4 ids:", default_ids[:4],
          "->", [tok.decode([t]) for t in default_ids[:4]])
    print("tokenizer.bos_token_id:", tok.bos_token_id,
          "| config.bos_token_id:", getattr(model.config, "bos_token_id", None))

    mask_id = getattr(model.config, "mask_token_id", None)
    if mask_id is None:
        raise SystemExit("config has no mask_token_id")
    print("mask_token_id:", mask_id)

    candidates = start_token_candidates(tok, model.config)
    print("start token candidates:", [(src, tid, tok.decode([tid])) for src, tid in candidates])

    body = tok(SENTENCE, add_special_tokens=False)["input_ids"]
    if name == "dream":
        # With the shift, position i is predicted from the output at i-1, so the
        # first real token needs something in front of it. The tokenizer and the
        # config name different start tokens, so each candidate is tried.
        variants = [(f"start={src}", [tid] + body) for src, tid in candidates]
    else:
        # LLaDA needs no shift, and its default tokenization adds no start token.
        # Try it as it is, and with the tokenizer's BOS in front.
        variants = [("no start token", default_ids)]
        variants += [(f"start={src}", [tid] + body) for src, tid in candidates
                     if src == "tokenizer.bos_token_id" and default_ids[0] != tid]

    ok = False
    for label, ids in variants:
        pos = [i for i, t in enumerate(ids) if "Paris" in tok.decode([t])]
        if not pos:
            raise SystemExit("could not find the token 'Paris'. Tokens: " + str([tok.decode([t]) for t in ids]))
        pos = pos[0]
        x = torch.tensor([ids], device="cuda")
        x[0, pos] = mask_id
        print(f"[{label}] input:", [tok.decode([int(t)]) for t in x[0]])
        for shift in ((True, False) if name == "dream" else (True,)):
            preds = top5(tok, get_logits(name, model, x, shift=shift)[0, pos])
            tag = f"shift={shift}" if name == "dream" else "prediction"
            print(f"[{label}] top-5 at the masked position ({tag}):", preds)
            if shift and any("Paris" in w for w, _ in preds):
                ok = True
    print("RESULT:", "PASS ('Paris' in top-5)" if ok else "FAIL ('Paris' not in top-5)")
    if name == "dream":
        print("Expected: shift=True gives 'Paris'; shift=False gives the NEXT token (',').")
        print("If the start candidates give different top-5 probabilities, note which is higher.")


def causal_test(name, model, tok):
    ids = torch.tensor([tok(PREFIX, add_special_tokens=False)["input_ids"]], device="cuda")
    preds = top5(tok, get_logits(name, model, ids)[0, -1])
    print("next token after the prefix:", preds)
    ok = any("Paris" in w for w, _ in preds)

    # One start token in front, so that the first sentence token is scored too.
    # (11.9% of BLiMP pairs differ in their first word.)
    source, start = start_token_candidates(tok, model.config)[0]
    print(f"start token: {start} ({tok.decode([start])!r}, from {source})")
    for good, bad in PAIRS:
        scores = []
        for s in (good, bad):
            x = torch.tensor([[start] + tok(s, add_special_tokens=False)["input_ids"]], device="cuda")
            logp = get_logits(name, model, x)[0, :-1].float().log_softmax(-1)
            # log P(token 1..n | start token and left context).
            scores.append(float(logp.gather(1, x[0, 1:, None]).sum()))
        print(f"good={scores[0]:.2f} bad={scores[1]:.2f}  {good!r} vs {bad!r}")
        ok = ok and scores[0] > scores[1]
    print("RESULT:", "PASS" if ok else "FAIL")


def main():
    name = sys.argv[1]
    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
    import transformers
    print("transformers", transformers.__version__)
    print("gpu:", torch.cuda.get_device_name(0))

    t0 = time.time()
    tok = load_tokenizer(name)
    model = load_model(name)
    print(f"loaded {name} in {time.time() - t0:.0f} s | "
          f"parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f} B | "
          f"GPU memory after load: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    if name in DIFFUSION:
        diffusion_test(name, model, tok)
    elif name in CAUSAL:
        causal_test(name, model, tok)
    else:
        raise SystemExit("smoke test supports: dream, llada, qwen, gpt2")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
