"""Where does each score find the grammaticality signal? No GPU, no model.

Usage:  python scripts/analyze_critical.py <llada|dream> [dev|test]

Pairs whose two sentences have the same length and differ at exactly one token position c
(the critical token). Everything else in the two sentences is identical, so:

A. Decomposition of each score's margin (direct run, every length). For a score that sums
   per-token terms, margin = critical term + terms before c + terms after c.
     PLL           critical term: c predicted from the whole sentence. Other terms: tokens that see c.
     left-to-right critical term: c predicted from its left context only. Terms before c are
                   exactly zero (c is still masked, so the inputs are identical); terms after c see c.
     ELBO (MC)     per-sample terms, averaged over the 512 shared masks.
   Reports the accuracy of each part alone, how often the score's judgment follows the
   critical term, and which part changes in pairs where PLL and left-to-right disagree.

B. The critical token in different contexts (conditional tables, at most 8 tokens). With c
   masked, the two sentences give the model the same input, so
   logp_good[S, c] - alt_good[S, c] is the model's preference for the grammatical token at c
   given the visible tokens of S. Contexts: whole sentence (S = {c}), left only (c and every
   later position masked), right only (c and every earlier position masked), nothing visible,
   and by the number of visible tokens (averaged over every pattern with that number).

Writes CSV files and report.txt to results/analysis_critical_<model>_<subset>/.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from common import RESULTS_DIR
from published import MERGE

RUNS = os.path.join(RESULTS_DIR, "runs")


def one_position(g, b):
    """Index of the single differing position per row, or -1."""
    d = g != b
    return np.where(d.sum(1) == 1, d.argmax(1), -1)


def load_direct(run):
    """One row per one-position pair: terms of each score split into critical / before / after."""
    rows = []
    for f in sorted(glob.glob(os.path.join(run, "tokens_good_n*.npz"))):
        n = int(re.search(r"_n(\d+)\.npz", f).group(1))
        fb = f.replace("tokens_good_", "tokens_bad_")
        if not os.path.exists(fb):
            continue
        G, B = np.load(f), np.load(fb)
        gp, bp = G["pair"], B["pair"]
        common, gi, bi = np.intersect1d(gp, bp, return_indices=True)
        c = one_position(G["ids"][gi], B["ids"][bi])
        keep = c >= 0
        gi, bi, c, pairs = gi[keep], bi[keep], c[keep], common[keep]
        pos = np.arange(n)[None, :]
        before, at, after = pos < c[:, None], pos == c[:, None], pos > c[:, None]
        out = {"pair": pairs, "n": n, "c": c, "rel_pos": c / max(n - 1, 1)}
        for key, name in (("logp_pll", "pll"), ("logp_l2r", "l2r")):
            if key in G.files:
                d = G[key][gi].astype(np.float64) - B[key][bi].astype(np.float64)
                out.update({f"{name}_crit": (d * at).sum(1), f"{name}_before": (d * before).sum(1), f"{name}_after": (d * after).sum(1)})
        if "logp_mc" in G.files:
            assert (G["mc_masks"][gi] == B["mc_masks"][bi]).all(), "equal-length pairs must share their masks"
            w = (n / G["mc_counts"][gi].astype(np.float64))[..., None]            # (N, K, 1)
            d = (w * (G["logp_mc"][gi].astype(np.float64) - B["logp_mc"][bi].astype(np.float64))).mean(1)   # (N, n)
            out.update({"elbo_crit": (d * at).sum(1), "elbo_before": (d * before).sum(1), "elbo_after": (d * after).sum(1)})
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def load_tables(run):
    """Preference for the grammatical token at c, by context, from the conditional tables."""
    rows, by_visible = [], []
    for f in sorted(glob.glob(os.path.join(run, "tables_n*.npz"))):
        n = int(re.search(r"_n(\d+)\.npz", f).group(1))
        z = np.load(f)
        c = one_position(z["ids_good"], z["ids_bad"])
        keep = np.where(c >= 0)[0]
        if not len(keep):
            continue
        c = c[keep]
        lg, ag, lb = z["logp_good"][keep], z["alt_good"][keep], z["logp_bad"][keep]
        S = np.arange(2 ** n)
        masked = ((S[:, None] >> np.arange(n)) & 1).astype(bool)                 # (2**n, n)
        k = np.arange(len(keep))
        pref = lg[k, :, c] - ag[k, :, c]                                          # (N, 2**n), valid where c is masked
        check = np.abs(ag[k, :, c] - lb[k, :, c])                                 # equal wherever c is masked
        has_c = masked[:, c].T                                                    # (N, 2**n): c masked in S
        full = 1 << c
        left = ((1 << n) - 1) & ~((1 << c) - 1)                                   # c and everything after it
        right = (1 << (c + 1)) - 1                                                # c and everything before it
        allm = np.full(len(keep), (1 << n) - 1)
        rows.append(pd.DataFrame({"pair": z["pair"][keep], "n": n, "c": c,
                                  "full": pref[k, full], "left": pref[k, left], "right": pref[k, right], "none": pref[k, allm],
                                  "alt_check": np.where(has_c, check, 0).max(1)}))
        visible = n - masked.sum(1)                                               # (2**n,)
        for v in range(n):
            sel = has_c & (visible[None, :] == v)
            by_visible.append(pd.DataFrame({"pair": z["pair"][keep], "n": n, "visible": v,
                                            "share_right": np.where(sel, pref > 0, 0).sum(1) / sel.sum(1)}))
    return pd.concat(rows, ignore_index=True), pd.concat(by_visible, ignore_index=True)


def main():
    model = sys.argv[1]
    subset = sys.argv[2] if len(sys.argv) > 2 else "test"
    direct = os.path.join(RUNS, f"direct_{model}_{subset}__start-eos__end-eos")
    table = os.path.join(RUNS, f"table_{model}_{subset}__start-eos__end-eos" if subset == "test" else f"startopts_{model}_dev__start-eos__end-eos")
    out_dir = os.path.join(RESULTS_DIR, f"analysis_critical_{model}_{subset}")
    os.makedirs(out_dir, exist_ok=True)
    meta = pd.read_csv(os.path.join(direct, "pairs.csv"), usecols=["pair", "UID", "linguistics_term"])
    meta["phenomenon"] = meta["linguistics_term"].replace(MERGE)
    f = open(os.path.join(out_dir, "report.txt"), "w")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    def emit(x):
        x = x if isinstance(x, str) else x.to_string()
        print(x)
        f.write(x + "\n")

    def section(t):
        emit("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)

    # ------------------------------------------------------------------ A
    d = load_direct(direct).merge(meta, on="pair")
    d["group"] = np.where(d.n <= 8, "short", "long")
    emit(f"model: {model} | subset: {subset} | equal-length pairs differing at exactly one position: {len(d)} "
         f"(short {int((d.group == 'short').sum())}, long {int((d.group == 'long').sum())})")
    emit(f"check: left-to-right terms before c should be 0 (identical inputs): exactly 0 in {(d.l2r_before == 0).mean() * 100:.1f}% of pairs, "
         f"99th percentile of |value| {d.l2r_before.abs().quantile(0.99):.2e}, largest {d.l2r_before.abs().max():.2e} (BF16, sentences batched differently)")
    section("A1. Accuracy (%) of each part of the margin alone (part > 0), and of the whole margin")
    scores = [s for s in ("pll", "l2r", "elbo") if f"{s}_crit" in d]
    rows = []
    for grp, x in [("short", d[d.group == "short"]), ("long", d[d.group == "long"]), ("all", d)]:
        for s in scores:
            tot = x[f"{s}_crit"] + x[f"{s}_before"] + x[f"{s}_after"]
            ctx = x[f"{s}_before"] + x[f"{s}_after"]
            rows.append({"group": grp, "score": s, "pairs": len(x),
                         "critical token": (x[f"{s}_crit"] > 0).mean() * 100,
                         "tokens before c": (x[f"{s}_before"] > 0).mean() * 100 if s != "l2r" else np.nan,
                         "tokens after c": (x[f"{s}_after"] > 0).mean() * 100,
                         "context (before + after)": (ctx > 0).mean() * 100,
                         "whole margin": (tot > 0).mean() * 100,
                         "judgment = sign of critical term": ((tot > 0) == (x[f"{s}_crit"] > 0)).mean() * 100,
                         "mean critical term (nats)": x[f"{s}_crit"].mean(),
                         "mean context term (nats)": ctx.mean()})
    a1 = pd.DataFrame(rows).round(2)
    emit(a1.to_string(index=False))
    a1.to_csv(os.path.join(out_dir, "A1_parts.csv"), index=False)
    emit("(left-to-right has no 'before' part: those terms are zero by construction)")

    section("A2. Pairs where PLL and left-to-right disagree: which part differs in sign?")
    rows = []
    for grp, x in [("short", d[d.group == "short"]), ("long", d[d.group == "long"]), ("all", d)]:
        p = (x.pll_crit + x.pll_before + x.pll_after) > 0
        l = (x.l2r_crit + x.l2r_after) > 0
        fl = x[p != l]
        rows.append({"group": grp, "pairs": len(x), "flips": len(fl), "flip %": len(fl) / len(x) * 100,
                     "critical terms differ in sign %": ((fl.pll_crit > 0) != (fl.l2r_crit > 0)).mean() * 100,
                     "PLL right, its critical term right %": ((fl.pll_crit > 0) & p[p != l]).mean() * 100,
                     "PLL right among flips %": p[p != l].mean() * 100,
                     "l2r critical term wrong, PLL critical term right %": ((fl.l2r_crit <= 0) & (fl.pll_crit > 0)).mean() * 100})
    a2 = pd.DataFrame(rows).round(2)
    emit(a2.to_string(index=False))
    a2.to_csv(os.path.join(out_dir, "A2_flips.csv"), index=False)

    section("A3. Critical-token accuracy (%) by phenomenon: whole sentence (PLL) against left context only (left-to-right)")
    a3 = d.groupby(["phenomenon", "group"]).apply(lambda x: pd.Series({
        "pairs": len(x), "crit, whole sentence": (x.pll_crit > 0).mean() * 100, "crit, left only": (x.l2r_crit > 0).mean() * 100,
        "PLL context part": ((x.pll_before + x.pll_after) > 0).mean() * 100, "l2r after part": (x.l2r_after > 0).mean() * 100,
        "PLL": ((x.pll_crit + x.pll_before + x.pll_after) > 0).mean() * 100, "l2r": ((x.l2r_crit + x.l2r_after) > 0).mean() * 100})).round(1)
    a3["pairs"] = a3["pairs"].astype(int)
    emit(a3)
    a3.to_csv(os.path.join(out_dir, "A3_by_phenomenon.csv"))

    section("A4. Critical-token accuracy (%) by position of c (thirds), whole sentence against left context only")
    d["third"] = pd.cut(d.rel_pos, [-0.01, 0.34, 0.67, 1.0], labels=["start", "middle", "end"])
    a4 = d.groupby(["group", "third"], observed=True).apply(lambda x: pd.Series({
        "pairs": len(x), "crit, whole sentence": (x.pll_crit > 0).mean() * 100, "crit, left only": (x.l2r_crit > 0).mean() * 100,
        "gap": ((x.pll_crit > 0).mean() - (x.l2r_crit > 0).mean()) * 100})).round(1)
    a4["pairs"] = a4["pairs"].astype(int)
    emit(a4)
    a4.to_csv(os.path.join(out_dir, "A4_by_position.csv"))
    # same, paradigm means removed (position is mostly a property of the paradigm)
    gap = (d.pll_crit > 0).astype(float) - (d.l2r_crit > 0).astype(float)
    d["gap_within"] = gap - gap.groupby(d.UID).transform("mean") + gap.mean()
    a4w = (d.groupby(["group", "third"], observed=True).gap_within.mean() * 100).round(1)
    emit("\ngap (whole sentence minus left only, points) with paradigm means removed:")
    emit(a4w.unstack())

    # ------------------------------------------------------------------ B
    if os.path.exists(table):
        t, v = load_tables(table)
        t = t.merge(meta, on="pair")
        section("B1. Preference for the grammatical token at c, by what the model sees (tables, <= 8 tokens)")
        emit(f"pairs: {len(t)} | check: alt_good equals logp_bad wherever c is masked, largest difference {t.alt_check.max():.2e}")
        ctx = ["full", "left", "right", "none"]
        b1 = pd.DataFrame({"accuracy %": {k: (t[k] > 0).mean() * 100 for k in ctx},
                           "mean preference (nats)": {k: t[k].mean() for k in ctx}}).round(2)
        b1.index = ["whole sentence (PLL's critical term)", "left context only (left-to-right's)", "right context only", "nothing visible"]
        emit(b1)
        b1.to_csv(os.path.join(out_dir, "B1_context.csv"))
        emit(f"\nleft only right while whole sentence wrong: {((t.left > 0) & (t.full <= 0)).mean() * 100:.1f}% | "
             f"whole sentence right while left only wrong: {((t.full > 0) & (t.left <= 0)).mean() * 100:.1f}%")
        section("B2. By phenomenon (accuracy %, tables)")
        b2 = t.groupby("phenomenon").apply(lambda x: pd.Series({"pairs": len(x), **{k: (x[k] > 0).mean() * 100 for k in ctx}})).round(1)
        b2["pairs"] = b2["pairs"].astype(int)
        emit(b2)
        b2.to_csv(os.path.join(out_dir, "B2_by_phenomenon.csv"))
        section("B3. Share of mask patterns under which the grammatical token is preferred at c, by number of visible tokens (mean over pairs, %)")
        b3 = (v.groupby(["n", "visible"]).share_right.mean() * 100).round(1).unstack()
        emit(b3)
        b3.to_csv(os.path.join(out_dir, "B3_by_visible.csv"))


if __name__ == "__main__":
    main()
