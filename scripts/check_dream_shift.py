"""Is Dream's one-position logit shift right under arbitrary mask patterns?

  python scripts/check_dream_shift.py [sentences per length, default 40]

Dream's own sampler reads the prediction for position i from the output at position i - 1.
The smoke test confirmed this for one sentence with one masked token. The conditional table
and the Monte Carlo ELBO mask arbitrary subsets, including runs of neighbouring masks, so this
script checks random patterns: at masked positions, how much probability does the true token
get with the shift and without it, split by whether the position to the left is masked too.
If the shift is right, "shift" must beat "no shift" by a wide margin in both cases.
"""
import sys

import numpy as np
import pandas as pd

import scoring
from common import get_logits, load_blimp, load_model, load_tokenizer
from score_blimp import apply_subset, buckets, tokenize
from score_direct import pair_masks


def main():
    per_len = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    df = apply_subset(load_blimp(), "dev")
    tok = load_tokenizer("dream")
    model = load_model("dream")
    enc = tokenize(tok, df)
    eos, mask_id = tok.eos_token_id, model.config.mask_token_id
    rows_out = []
    for n, rows in buckets(df.len_good).items():
        if n < 4 or n > 16:
            continue
        rows = rows[:per_len]
        ids = np.array([enc["good"]["input_ids"][r] for r in rows])
        masks = np.stack([pair_masks(n, 32, 0, p)[0] for p in df["pair"].values[rows]])
        left_masked = np.concatenate([np.zeros_like(masks[..., :1]), masks[..., :-1]], -1)
        for shift in (True, False):
            fn = lambda x: get_logits("dream", model, x, shift=shift)
            r = scoring.score_patterns(fn, ids, masks, mask_id, prefix=[eos], suffix=[eos])
            for name, sel in (("left neighbour visible", masks & ~left_masked), ("left neighbour masked", masks & left_masked)):
                rows_out.append({"shift": shift, "case": name, "n": n, "positions": int(sel.sum()),
                                 "sum_logp": float(r["logp"][sel].sum()), "top1": int((r["logp"][sel] >= r["conf"][sel] - 1e-6).sum())})
    d = pd.DataFrame(rows_out).groupby(["case", "shift"])[["positions", "sum_logp", "top1"]].sum()
    d["mean log p(true token)"] = (d.sum_logp / d.positions).round(3)
    d["true token is top-1 (%)"] = (d.top1 / d.positions * 100).round(1)
    print(d[["positions", "mean log p(true token)", "true token is top-1 (%)"]].to_string())
    ok = all(d.loc[(c, True), "sum_logp"] / d.loc[(c, True), "positions"] > d.loc[(c, False), "sum_logp"] / d.loc[(c, False), "positions"] + 1.0
             for c in d.index.get_level_values(0).unique())
    print("RESULT:", "PASS (the shift is right for both cases)" if ok else "FAIL")


if __name__ == "__main__":
    main()
