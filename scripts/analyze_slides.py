"""Cross-model and margin analyses for the slide deck, on the held-out equal-length pairs.

Usage:  python scripts/analyze_slides.py

No new model runs: reads results/runs/direct_{llada,dream}_test*/pairs.csv (through
analyze_plan1201.load) and writes CSV files and report.txt to results/analysis_slides/.

Pairs: held-out pairs that are equal-length under BOTH tokenizers, so every number
below compares the two models on the same pairs. Ties count as wrong (as everywhere).

  S1  judgment disagreement between every (model, score) combination: does changing
      the score change judgments as much as changing the model?
  S2  the two models on the same pairs: both right / only one right / both wrong, per score
  S3  accuracy by margin size (|good - bad| in nats) for PLL and left-to-right
  S4  example pairs: PLL right and left-to-right wrong in both models, by phenomenon
"""
import os

import numpy as np
import pandas as pd

from analyze_plan1201 import SCORES, correct, emit, load, margin, section
from common import RESULTS_DIR

MODELS = ("llada", "dream")
NAMES = {"pll": "PLL", "elbo_mc512": "ELBO", "duel_l2r": "L2R", "duel_conf": "Conf"}
BINS = [0, 0.5, 1, 2, 4, 8, np.inf]


def main():
    out_dir = os.path.join(RESULTS_DIR, "analysis_slides")
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 240)
    f = open(os.path.join(out_dir, "report.txt"), "w")

    d = {m: load(m, "test").set_index("pair") for m in MODELS}
    keep = d["llada"].index[(d["llada"].group != "unequal")].intersection(d["dream"].index[d["dream"].group != "unequal"])
    d = {m: d[m].loc[keep] for m in MODELS}
    # length group follows LLaDA's tokenizer; report how often the two tokenizers put a pair in different groups
    grp = d["llada"].group
    emit(f, f"held-out pairs equal-length under both tokenizers: {len(keep)} "
            f"(short {int((grp == 'short').sum())}, long {int((grp == 'long').sum())}; "
            f"length group differs between tokenizers on {(d['llada'].group != d['dream'].group).mean() * 100:.1f}%)")

    ok = {(m, s): correct(d[m], s) for m in MODELS for s in SCORES}
    win = {(m, s): (margin(d[m], s) > 0).values for m in MODELS for s in SCORES}

    # ------------------------------------------------------------------ S1
    section(f, "S1. Judgment disagreement (%) between every (model, score) combination")
    keys = [(m, s) for m in MODELS for s in SCORES]
    lab = [f"{m} {NAMES[s]}" for m, s in keys]
    mat = pd.DataFrame([[(win[a] != win[b]).mean() * 100 for b in keys] for a in keys], index=lab, columns=lab).round(1)
    emit(f, mat)
    mat.to_csv(os.path.join(out_dir, "S1_disagreement_matrix.csv"))
    same_model = [mat.loc[f"{m} {NAMES[a]}", f"{m} {NAMES[b]}"] for m in MODELS for i, a in enumerate(SCORES) for b in SCORES[i + 1:]]
    same_score = [mat.loc[f"llada {NAMES[s]}", f"dream {NAMES[s]}"] for s in SCORES]
    pll_l2r = [mat.loc[f"{m} PLL", f"{m} L2R"] for m in MODELS]
    summ = pd.DataFrame({"comparison": ["same model, different score (mean of 12)", "same score, different model (mean of 4)",
                                        "same model, PLL vs L2R (LLaDA, Dream)", "same score PLL, LLaDA vs Dream"],
                         "disagreement %": [round(np.mean(same_model), 1), round(np.mean(same_score), 1),
                                            f"{pll_l2r[0]:.1f}, {pll_l2r[1]:.1f}", mat.loc["llada PLL", "dream PLL"]]})
    emit(f, "\n" + summ.to_string(index=False))
    summ.to_csv(os.path.join(out_dir, "S1_summary.csv"), index=False)

    # ------------------------------------------------------------------ S2
    section(f, "S2. The two models on the same pairs (%)")
    rows = []
    for s in SCORES:
        a, b = ok[("llada", s)], ok[("dream", s)]
        rows.append({"score": NAMES[s], "both right": (a & b).mean() * 100, "only LLaDA right": (a & ~b).mean() * 100,
                     "only Dream right": (~a & b).mean() * 100, "both wrong": (~a & ~b).mean() * 100,
                     "LLaDA accuracy": a.mean() * 100, "Dream accuracy": b.mean() * 100})
    s2 = pd.DataFrame(rows).set_index("score").round(1)
    emit(f, s2)
    s2.to_csv(os.path.join(out_dir, "S2_two_models.csv"))
    allw = np.logical_and.reduce([~ok[k] for k in keys])
    emit(f, f"\nwrong under all 8 (model, score) combinations: {allw.mean() * 100:.1f}% of pairs ({int(allw.sum())})")
    byph = (pd.Series(allw, index=d["llada"].index).groupby(d["llada"].phenomenon).mean() * 100).round(1).sort_values(ascending=False)
    emit(f, "by phenomenon:\n" + byph.to_string())
    byph.rename("wrong under all 8 (%)").to_csv(os.path.join(out_dir, "S2_all_wrong_by_phenomenon.csv"))

    # ------------------------------------------------------------------ S3
    section(f, "S3. Accuracy by margin size |good - bad| (nats)")
    rows = []
    for m in MODELS:
        for s in ("pll", "duel_l2r"):
            mg = margin(d[m], s)
            b = pd.cut(mg.abs(), BINS, right=False)
            g = pd.DataFrame({"bin": b, "ok": ok[(m, s)]}).groupby("bin", observed=False).agg(pairs=("ok", "size"), acc=("ok", "mean"))
            for iv, r in g.iterrows():
                rows.append({"model": m, "score": NAMES[s], "margin bin": f"[{iv.left:g}, {iv.right:g})",
                             "share of pairs %": round(r.pairs / len(mg) * 100, 1), "accuracy %": round(r.acc * 100, 1)})
    s3 = pd.DataFrame(rows)
    emit(f, s3.pivot_table(index="margin bin", columns=["model", "score"], values=["share of pairs %", "accuracy %"], sort=False))
    s3.to_csv(os.path.join(out_dir, "S3_accuracy_by_margin.csv"), index=False)

    # ------------------------------------------------------------------ S4
    section(f, "S4. Examples: PLL right and left-to-right wrong in both models")
    sel = ok[("llada", "pll")] & ok[("dream", "pll")] & ~ok[("llada", "duel_l2r")] & ~ok[("dream", "duel_l2r")]
    emit(f, f"pairs: {int(sel.sum())} ({sel.mean() * 100:.1f}%); the reverse (L2R right, PLL wrong in both): "
            f"{int((~ok[('llada', 'pll')] & ~ok[('dream', 'pll')] & ok[('llada', 'duel_l2r')] & ok[('dream', 'duel_l2r')]).sum())}")
    x = d["llada"][sel].copy()
    x["pll margin (LLaDA)"] = margin(x, "pll").round(2)
    x["l2r margin (LLaDA)"] = margin(x, "duel_l2r").round(2)
    ex = (x.sort_values("pll margin (LLaDA)", ascending=False).groupby("phenomenon").head(3)
          [["phenomenon", "UID", "sentence_good", "sentence_bad", "pll margin (LLaDA)", "l2r margin (LLaDA)"]].sort_values("phenomenon"))
    emit(f, ex.to_string())
    ex.to_csv(os.path.join(out_dir, "S4_examples.csv"))
    f.close()


if __name__ == "__main__":
    main()
