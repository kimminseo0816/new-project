"""E1-E3 of test_plan_2026-12-01.md. No GPU, no model: reads saved development-subset runs.

Usage:  python scripts/analyze_plan1201.py <llada|dream> [dev|test]

  E1  Is the larger flip rate on long sentences a length effect, or a different mix of paradigms?
  E2  How much of the flip rate against the Monte Carlo ELBO is sampling noise?
  E3  Why does PLL break on pairs of unequal length? (sum against per-token mean)

Writes CSV files and report.txt to results/analysis_plan1201_<model>/.
"""
import glob
import os
import sys
from math import comb, erf, sqrt

import numpy as np
import pandas as pd

from common import RESULTS_DIR
from published import MERGE

BOOT = 2000
TH = 0.5
MC = "elbo_mc512"
PAIRS_OF_SCORES = [("pll", "duel_l2r"), ("pll", MC), (MC, "duel_l2r")]
SCORES = ["pll", MC, "duel_l2r", "duel_conf"]


def run(name):
    return os.path.join(RESULTS_DIR, "runs", name)


def margin(d, s):
    return d[f"{s}_good"] - d[f"{s}_bad"]


def correct(d, s):
    return (margin(d, s) > 0).values


def phi(x):
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(x, dtype=float) / sqrt(2)))


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return f"[{lo:+.1f}, {hi:+.1f}]"


def sign_test(k, n):
    """Two-sided binomial test of k successes in n against 1/2."""
    if n == 0:
        return float("nan")
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def table_run(model, subset):
    return f"startopts_{model}_dev__start-eos__end-eos" if subset == "dev" else f"table_{model}_{subset}__start-eos__end-eos"


def load(model, subset="dev"):
    d = pd.read_csv(os.path.join(run(f"direct_{model}_{subset}__start-eos__end-eos"), "pairs.csv"))
    c = pd.read_csv(os.path.join(run(f"direct_{model}_{subset}_fp32conf__start-eos__end-eos"), "pairs.csv"))
    d = d.drop(columns=["duel_conf_good", "duel_conf_bad"]).merge(c[["pair", "duel_conf_good", "duel_conf_bad"]], on="pair")
    q = pd.read_csv(os.path.join(run("ar_qwen"), "pairs.csv"))
    q = q.rename(columns={"ar_good": "qwen_good", "ar_bad": "qwen_bad", "len_good": "qlen_good", "len_bad": "qlen_bad"})
    d = d.merge(q[["pair", "qwen_good", "qwen_bad", "qlen_good", "qlen_bad"]], on="pair", how="left")
    t = os.path.join(run(table_run(model, subset)), "pairs.csv")
    if os.path.exists(t):
        t = pd.read_csv(t)
        d = d.merge(t[["pair", "elbo_exact_good", "elbo_exact_bad"]], on="pair", how="left")
    d["phenomenon"] = d["linguistics_term"].replace(MERGE)
    d["group"] = np.where(d.len_good != d.len_bad, "unequal", np.where(d.len_good <= 8, "short", "long"))
    return d


def load_mc(model, subset="dev"):
    """{pair: samples (512,)} for the good and the bad sentence."""
    out = {"good": {}, "bad": {}}
    for w in out:
        for f in glob.glob(os.path.join(run(f"direct_{model}_{subset}__start-eos__end-eos"), f"tokens_{w}_n*.npz")):
            z = np.load(f)
            out[w].update(zip(z["pair"].tolist(), z["mc_samples"]))
    return out


def section(f, title):
    line = "\n" + "=" * 118 + f"\n{title}\n" + "=" * 118
    print(line)
    f.write(line + "\n")


def emit(f, obj):
    text = obj if isinstance(obj, str) else obj.to_string()
    print(text)
    f.write(text + "\n")


# ---------------------------------------------------------------------------------------- E1
def e1(f, d, out_dir, rng):
    section(f, "E1. Length effect or paradigm mix? Equal-length pairs, short (<= 8 tokens) against long (> 8)")
    eq = d[d.group != "unequal"].copy()
    counts = eq.groupby(["UID", "group"]).size().unstack(fill_value=0)
    shared = counts.index[(counts["short"] >= 20) & (counts["long"] >= 20)]
    emit(f, f"paradigms with at least 20 short and 20 long pairs: {len(shared)} of {eq.UID.nunique()} "
            f"({int(counts.loc[shared, 'short'].sum())} short pairs, {int(counts.loc[shared, 'long'].sum())} long pairs)")
    outcomes = {f"flip {x}|{y}": correct(eq, x) != correct(eq, y) for x, y in PAIRS_OF_SCORES}
    outcomes.update({f"accuracy {s}": correct(eq, s) for s in SCORES})
    w = (counts.loc[shared, "short"] / counts.loc[shared, "short"].sum()).values
    rows, per_paradigm = [], pd.DataFrame(index=shared)
    per_paradigm["short pairs"], per_paradigm["long pairs"] = counts.loc[shared, "short"], counts.loc[shared, "long"]
    for name, y in outcomes.items():
        eq["_y"] = y
        g = eq.groupby(["UID", "group"])["_y"].agg(["sum", "count"]).unstack()
        k = {grp: g["sum"][grp].reindex(shared).values for grp in ("short", "long")}
        n = {grp: g["count"][grp].reindex(shared).values for grp in ("short", "long")}
        rate = {grp: k[grp] / n[grp] * 100 for grp in k}
        diff = rate["long"] - rate["short"]
        boot = {grp: rng.binomial(n[grp].astype(int), k[grp] / n[grp], size=(BOOT, len(shared))) / n[grp] * 100 for grp in k}
        bdiff = boot["long"] - boot["short"]
        up = int((diff > 0).sum())
        # slope per token, paradigm fixed effects removed by demeaning
        x = eq.len_good - eq.groupby("UID").len_good.transform("mean")
        yy = eq["_y"] * 100 - (eq["_y"] * 100).groupby(eq.UID).transform("mean")
        xv, yv = x.values, yy.values
        slope = (xv * yv).sum() / (xv ** 2).sum()
        bslope = np.empty(400)
        for b in range(400):                       # one resample at a time: the held-out set is large
            idx = rng.integers(0, len(xv), size=len(xv))
            bslope[b] = (xv[idx] * yv[idx]).sum() / (xv[idx] ** 2).sum()
        rows.append({"outcome (%)": name,
                     "all short": round(y[eq.group.values == "short"].mean() * 100, 1), "all long": round(y[eq.group.values == "long"].mean() * 100, 1),
                     "shared short": round((w * rate["short"]).sum(), 1), "shared long, short's mix": round((w * rate["long"]).sum(), 1),
                     "standardised diff": round((w * diff).sum(), 1), "95% CI": ci((bdiff * w).sum(1)),
                     "mean within-paradigm diff": round(diff.mean(), 1), "95% CI ": ci(bdiff.mean(1)),
                     "paradigms long > short": f"{up}/{len(shared)}", "sign test p": round(sign_test(up, int((diff != 0).sum())), 3),
                     "points per extra token": round(slope, 2), "95% CI  ": ci(bslope)})
        per_paradigm[f"{name} short"], per_paradigm[f"{name} long"] = rate["short"].round(1), rate["long"].round(1)
    t = pd.DataFrame(rows).set_index("outcome (%)")
    emit(f, t)
    emit(f, "\n'all' = every equal-length pair. 'shared' = the paradigms above, weighted by their share of the short pairs."
            "\nstandardised diff = long minus short with the paradigm mix held fixed. Slope: all equal-length pairs, paradigm means removed.")
    t.to_csv(os.path.join(out_dir, "E1_length_vs_mix.csv"))
    per_paradigm.to_csv(os.path.join(out_dir, "E1_per_paradigm.csv"))
    key = "flip pll|duel_l2r"
    emit(f, f"\nPer paradigm, {key} (%):")
    emit(f, per_paradigm[["short pairs", "long pairs", f"{key} short", f"{key} long"]])


# ---------------------------------------------------------------------------------------- E2
def e2(f, d, mc, out_dir):
    section(f, "E2. Flips against the Monte Carlo ELBO with the sampling noise taken out")
    m, s = margin(d, MC).values, d[f"{MC}_margin_se"].values
    with np.errstate(divide="ignore", invalid="ignore"):
        p_pos = np.nan_to_num(phi(m / s), nan=0.5)        # chance that the noise-free ELBO margin is positive; 0.5 for exact ties
    have_exact = "elbo_exact_good" in d
    rows = []
    for other in ("pll", "duel_l2r", "duel_conf"):
        oc, om = correct(d, other), margin(d, other).abs().values
        for grp in ("short", "long", "unequal"):
            sel = (d.group == grp).values
            raw = (correct(d, MC) != oc)[sel]
            corrected = np.where(oc, 1 - p_pos, p_pos)[sel]
            sure = raw & (np.abs(m[sel]) > 2 * s[sel]) & (om[sel] > TH)
            row = {"other score": other, "group": grp, "pairs": int(sel.sum()), "raw flips %": round(raw.mean() * 100, 1),
                   "noise-corrected %": round(corrected.mean() * 100, 1), f"sure flips % (|ELBO margin| > 2 SE, other > {TH})": round(sure.mean() * 100, 1)}
            if have_exact and grp == "short":
                row["flips against the exact ELBO %"] = round((correct(d, "elbo_exact") != oc)[sel].mean() * 100, 1)
            rows.append(row)
    t = pd.DataFrame(rows).set_index(["other score", "group"])
    emit(f, t)
    emit(f, "\nnoise-corrected = expected share of pairs where the noise-free ELBO and the other score disagree, taking the ELBO margin as"
            "\nnormal with its paired standard error. Check: on short pairs it should match the last column (the exact ELBO from the table).")
    t.to_csv(os.path.join(out_dir, "E2_noise_corrected_flips.csv"))

    # raw flip rate as a function of the number of samples
    G = np.stack([mc["good"][p] for p in d["pair"]])
    B = np.stack([mc["bad"][p] for p in d["pair"]])
    rows = []
    for K in (32, 64, 128, 256, 512):
        c = 512 // K
        est = G.reshape(len(d), c, K).mean(2, dtype=np.float64) > B.reshape(len(d), c, K).mean(2, dtype=np.float64)       # (pairs, chunks)
        for grp in ("short", "long", "unequal"):
            sel = (d.group == grp).values
            row = {"K": K, "group": grp, "ELBO accuracy %": round(est[sel].mean() * 100, 1)}
            for other in ("pll", "duel_l2r"):
                row[f"flips vs {other} %"] = round((est[sel] != correct(d, other)[sel, None]).mean() * 100, 1)
            rows.append(row)
    k = pd.DataFrame(rows).pivot(index="K", columns="group").round(1)
    emit(f, "\nRaw numbers by the number of Monte Carlo samples K (the 512 samples cut into 512/K chunks, averaged over chunks):")
    emit(f, k)
    k.to_csv(os.path.join(out_dir, "E2_by_K.csv"))


# ---------------------------------------------------------------------------------------- E3
def e3(f, d, out_dir, rng):
    section(f, "E3-1. Pairs of unequal length: score sums against per-token means")
    u = d[d.group == "unequal"].copy()
    u["which"] = np.where(u.len_good > u.len_bad, "good sentence longer", "bad sentence longer")
    rows = []
    for s in SCORES + ["qwen"]:
        lg, lb = (u["qlen_good"], u["qlen_bad"]) if s == "qwen" else (u["len_good"], u["len_bad"])
        for kind, ok in (("sum", u[f"{s}_good"] > u[f"{s}_bad"]), ("mean per token", u[f"{s}_good"] / lg > u[f"{s}_bad"] / lb)):
            acc = ok.groupby(u.which).mean() * 100
            n = ok.groupby(u.which).size()
            b = {w: rng.binomial(int(n[w]), acc[w] / 100, BOOT) / n[w] * 100 for w in acc.index}
            gap = acc["bad sentence longer"] - acc["good sentence longer"]
            rows.append({"score": s, "compared as": kind, "good sentence longer": round(acc["good sentence longer"], 1),
                         "bad sentence longer": round(acc["bad sentence longer"], 1), "all unequal": round(ok.mean() * 100, 1),
                         "gap (bad longer - good longer)": round(gap, 1), "95% CI": ci(b["bad sentence longer"] - b["good sentence longer"])})
    t = pd.DataFrame(rows).set_index(["score", "compared as"])
    n = u.which.value_counts()
    emit(f, f"pairs: good sentence longer {n['good sentence longer']}, bad sentence longer {n['bad sentence longer']}")
    emit(f, t)
    emit(f, "\nAccuracy (%). A score with no length bias has a gap near the one that comes from the paradigms alone; qwen (a true"
            "\nleft-to-right probability, compared as a sum) shows what that looks like. The two subsets hold different paradigms.")
    t.to_csv(os.path.join(out_dir, "E3_unequal_length.csv"))

    eqacc = {s: correct(d[d.group != "unequal"], s).mean() * 100 for s in SCORES}
    emit(f, "\nFor reference, accuracy on equal-length pairs: " + ", ".join(f"{s} {v:.1f}" for s, v in eqacc.items()))
    by_par = u.groupby("UID").apply(lambda x: pd.Series({"pairs": len(x), "good longer %": (x.len_good > x.len_bad).mean() * 100,
                                                         **{s: (x[f"{s}_good"] > x[f"{s}_bad"]).mean() * 100 for s in SCORES + ["qwen"]}})).round(1)
    by_par = by_par[by_par.pairs >= 20].sort_values("pairs", ascending=False)
    emit(f, "\nParadigms with at least 20 unequal-length pairs (accuracy %, scores compared as sums):")
    emit(f, by_par)
    by_par.to_csv(os.path.join(out_dir, "E3_unequal_by_paradigm.csv"))


def main():
    model = sys.argv[1]
    subset = sys.argv[2] if len(sys.argv) > 2 else "dev"
    rng = np.random.default_rng(0)
    d = load(model, subset)
    out_dir = os.path.join(RESULTS_DIR, f"analysis_plan1201_{model}" + ("" if subset == "dev" else f"_{subset}"))
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 50)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        emit(f, f"model: {model} | subset: {subset}, start and end <|endoftext|> | pairs: {len(d)} | confidence-first in float32"
                f"\nbootstrap: {BOOT} resamples of pairs, 95% intervals")
        e1(f, d, out_dir, rng)
        e2(f, d, load_mc(model, subset), out_dir)
        e3(f, d, out_dir, rng)
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
