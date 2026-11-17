"""Load one model and check that it behaves sensibly.

Usage:  python scripts/smoke_test.py dream      (also: llada, qwen, gpt2)

dream, llada: mask the word "Paris" in a sentence and print the top-5 predictions.
              For dream this is done with and without the one-position logit shift.
qwen, gpt2:   next-word prediction, plus two minimal pairs scored left to right.
"""
import sys
import time

import torch

from common import CAUSAL, DIFFUSION, get_logits, load_model, load_tokenizer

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

    ids = tok(SENTENCE, add_special_tokens=False)["input_ids"]
    if name == "dream":
        # With the shift, position i is predicted from the output at i-1, so the
        # first real token needs something in front of it.
        bos = tok.bos_token_id if tok.bos_token_id is not None else model.config.bos_token_id
        ids = [bos] + ids
    else:
        ids = default_ids  # same as the official LLaDA likelihood script

    pos = [i for i, t in enumerate(ids) if "Paris" in tok.decode([t])]
    if not pos:
        raise SystemExit("could not find the token 'Paris'. Tokens: " + str([tok.decode([t]) for t in ids]))
    pos = pos[0]
    x = torch.tensor([ids], device="cuda")
    x[0, pos] = mask_id
    print("input:", [tok.decode([int(t)]) for t in x[0]])

    ok = False
    for shift in ((True, False) if name == "dream" else (True,)):
        preds = top5(tok, get_logits(name, model, x, shift=shift)[0, pos])
        label = f"shift={shift}" if name == "dream" else "prediction"
        print(f"top-5 at the masked position ({label}):", preds)
        if shift and any("Paris" in w for w, _ in preds):
            ok = True
    print("RESULT:", "PASS ('Paris' in top-5)" if ok else "FAIL ('Paris' not in top-5)")
    if name == "dream":
        print("Expected: shift=True gives 'Paris'; shift=False gives the NEXT token (',').")


def causal_test(name, model, tok):
    ids = torch.tensor([tok(PREFIX, add_special_tokens=False)["input_ids"]], device="cuda")
    preds = top5(tok, get_logits(name, model, ids)[0, -1])
    print("next token after the prefix:", preds)
    ok = any("Paris" in w for w, _ in preds)

    for good, bad in PAIRS:
        scores = []
        for s in (good, bad):
            x = torch.tensor([tok(s, add_special_tokens=False)["input_ids"]], device="cuda")
            logp = get_logits(name, model, x)[0, :-1].float().log_softmax(-1)
            # log P(token 2..n | left context). Token 1 is identical within a pair.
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
