"""The recommendation rule of test_plan_2026-12-01.md (criteria C1-C3), on the held-out pairs.

Usage:  python scripts/analyze_recommend.py <llada|dream> [test|dev]

Conclusions are drawn on equal-length pairs only (decided 2026-12-01).
  C1  accuracy: is one score ahead of every other, with a 95% interval excluding zero,
      and is it also the best score in at least 9 of the 12 phenomenon groups?
  C2  re-measurement: how often does the same score, measured again, change a judgment
      (seed, precision, batching)? Limit: 2%.
  C3  cost: model calls per sentence. No pass mark.
Also: flips between scores at margin thresholds 0, 0.5, 1.0 and 2.0 nats.

Writes CSV files and report.txt to results/analysis_recommend_<model>_<subset>/.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from analyze_plan1201 import BOOT, MC, SCORES, ci, correct, emit, load, margin, phi, run, section, table_run
from common import RESULTS_DIR

MIN_PAIRS = 50   # a paradigm enters the paradigm-mean accuracy if it has this many equal-length pairs


def paired_boot(eq, a, b, rng, macro):
    """Bootstrap of accuracy(a) - accuracy(b), pairs resampled within paradigms."""
    ca, cb = correct(eq, a), correct(eq, b)
    g = pd.DataFrame({"UID": eq.UID.values, "p": ca & ~cb, "m": ~ca & cb}).groupby("UID").agg(n=("p", "size"), p=("p", "sum"), m=("m", "sum"))
    if macro:
        g = g[g.n >= MIN_PAIRS]
    draws = np.stack([rng.multinomial(int(r.n), [r.p / r.n, r.m / r.n, 1 - (r.p + r.m) / r.n], size=BOOT) for r in g.itertuples()], 1)
    d = draws[..., 0] - draws[..., 1]                              # (BOOT, paradigms)
    if macro:
        return ((g.p - g.m) / g.n).mean() * 100, (d / g.n.values).mean(1) * 100
    return (g.p - g.m).sum() / g.n.sum() * 100, d.sum(1) / g.n.sum() * 100


def main():
    model = sys.argv[1]
    subset = sys.argv[2] if len(sys.argv) > 2 else "test"
    rng = np.random.default_rng(0)
    d = load(model, subset)
    eq = d[d.group != "unequal"].reset_index(drop=True)
    out_dir = os.path.join(RESULTS_DIR, f"analysis_recommend_{model}_{subset}")
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    f = open(os.path.join(out_dir, "report.txt"), "w")
    emit(f, f"model: {model} | subset: {subset} | all pairs: {len(d)} | equal-length pairs: {len(eq)} "
            f"(short {int((eq.group == 'short').sum())}, long {int((eq.group == 'long').sum())}) | confidence-first in float32")

    # ------------------------------------------------------------------ C1
    section(f, "C1. Accuracy on equal-length pairs")
    n_par = eq.groupby("UID").size()
    big = n_par.index[n_par >= MIN_PAIRS]
    acc = pd.DataFrame({"all pairs (%)": {s: correct(eq, s).mean() * 100 for s in SCORES},
                        f"mean over paradigms (%)": {s: pd.Series(correct(eq, s)).groupby(eq.UID.values).mean()[big].mean() * 100 for s in SCORES},
                        "short (%)": {s: correct(eq[eq.group == "short"], s).mean() * 100 for s in SCORES},
                        "long (%)": {s: correct(eq[eq.group == "long"], s).mean() * 100 for s in SCORES}}).round(2)
    emit(f, acc)
    emit(f, f"mean over paradigms: the {len(big)} of {len(n_par)} paradigms with at least {MIN_PAIRS} equal-length pairs, each weighted equally."
            f"\n(The cut-off of {MIN_PAIRS} was set when this script was written, after the development runs and before the held-out results were analysed.)")
    acc.to_csv(os.path.join(out_dir, "C1_accuracy.csv"))
    best = acc["mean over paradigms (%)"].idxmax()
    rows, ahead = [], True
    for s in SCORES:
        if s == best:
            continue
        row = {"comparison": f"{best} minus {s}"}
        for label, macro in (("mean over paradigms", True), ("all pairs", False)):
            diff, boot = paired_boot(eq, best, s, rng, macro)
            row[f"{label}: diff"], row[f"{label}: 95% CI"] = round(diff, 2), ci(boot)
            if macro and np.percentile(boot, 2.5) <= 0:
                ahead = False
        rows.append(row)
    t = pd.DataFrame(rows).set_index("comparison")
    emit(f, f"\nBest score by paradigm-mean accuracy: {best}. Differences in points, paired bootstrap within paradigms ({BOOT} resamples):")
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "C1_differences.csv"))

    g = pd.DataFrame({s: pd.Series(correct(eq, s)).groupby(eq.phenomenon.values).mean() * 100 for s in SCORES}).round(1)
    g.insert(0, "pairs", eq.groupby("phenomenon").size())
    g["best"] = g[SCORES].idxmax(1)
    order = list(acc["mean over paradigms (%)"].sort_values(ascending=False).index)
    g["same full order"] = [list(r[SCORES].astype(float).sort_values(ascending=False).index) == order for _, r in g.iterrows()]
    emit(f, "\nBy phenomenon group (accuracy %, all equal-length pairs of the group):")
    emit(f, g)
    g.to_csv(os.path.join(out_dir, "C1_by_phenomenon.csv"))
    n_best = int((g.best == best).sum())
    emit(f, f"\ngroups where {best} is the best score: {n_best} of {len(g)} | groups with the full overall order ({' > '.join(order)}): {int(g['same full order'].sum())}")
    c1 = ahead and n_best >= 9
    emit(f, f"C1 for {best}: interval excludes zero against every other score: {ahead}; best in at least 9 groups: {n_best >= 9}  ->  {'PASS' if c1 else 'FAIL'}")

    # ------------------------------------------------------------------ C2
    section(f, "C2. Re-measurement: how often does the same score change a judgment when measured again? (limit 2%)")
    rows = []
    tpath = os.path.join(run(table_run(model, subset)), "pairs.csv")
    if os.path.exists(tpath):
        t = pd.read_csv(tpath).merge(d, on="pair", suffixes=("_t", ""))
        for s in ("pll", "duel_l2r"):
            fl = (t[f"{s}_good_t"] > t[f"{s}_bad_t"]) != (t[f"{s}_good"] > t[f"{s}_bad"])
            rows.append({"score": s, "re-measurement": f"other batching, BF16, short pairs of this subset ({len(t)})", "judgments changed %": round(fl.mean() * 100, 2)})
    a, b = (os.path.join(run(f"startopts_{model}_dev{x}__start-eos__end-eos"), "pairs.csv") for x in ("", "_fp32"))
    if os.path.exists(a) and os.path.exists(b):
        a, b = pd.read_csv(a), pd.read_csv(b)
        for s in ("pll", "duel_l2r", "elbo_exact"):
            fl = (a[f"{s}_good"] > a[f"{s}_bad"]) != (b[f"{s}_good"] > b[f"{s}_bad"])
            rows.append({"score": s, "re-measurement": f"BF16 against float32, development short pairs ({len(a)})", "judgments changed %": round(fl.mean() * 100, 2)})
        c = pd.read_csv(os.path.join(run(f"direct_{model}_dev_fp32conf__start-eos__end-eos"), "pairs.csv")).merge(b, on="pair", suffixes=("", "_t"))
        fl = (c["duel_conf_good"] > c["duel_conf_bad"]) != (c["duel_conf_good_t"] > c["duel_conf_bad_t"])
        rows.append({"score": "duel_conf", "re-measurement": f"float32 twice, other batching, development short pairs ({len(c)})", "judgments changed %": round(fl.mean() * 100, 2)})
    # BF16 against float32 on held-out pairs of every length (300 pairs per paradigm, jobs 447070/447071)
    p32 = os.path.join(run(f"direct_{model}_{subset}_fp32pll__start-eos__end-eos"), "pairs.csv")
    if os.path.exists(p32):
        bf = pd.read_csv(os.path.join(run(f"direct_{model}_{subset}__start-eos__end-eos"), "pairs.csv"))
        c = pd.read_csv(p32).merge(bf, on="pair", suffixes=("_32", ""))
        c = c[c.len_good == c.len_bad]
        for grp, sel in (("short", c.len_good <= 8), ("long", c.len_good > 8)):
            for s in ("pll", "duel_l2r"):
                x = c[sel]
                fl = (x[f"{s}_good_32"] > x[f"{s}_bad_32"]) != (x[f"{s}_good"] > x[f"{s}_bad"])
                rows.append({"score": s, "re-measurement": f"BF16 against float32, {subset} {grp} pairs ({len(x)})", "judgments changed %": round(fl.mean() * 100, 2)})
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.nan_to_num(margin(eq, MC).abs().values / eq[f"{MC}_margin_se"].values, nan=0.0)
    flip_prob = 2 * phi(-z) * (1 - phi(-z))                       # two fresh draws disagree
    for grp in ("short", "long"):
        rows.append({"score": MC, "re-measurement": f"another seed at K = 512 (estimated), {grp} pairs", "judgments changed %": round(flip_prob[(eq.group == grp).values].mean() * 100, 2)})
    summ = json.load(open(os.path.join(run(f"direct_{model}_{subset}__start-eos__end-eos"), "summary.json")))["by_length_group"]
    for grp, key in (("short", "equal, <= 8 tokens"), ("long", "equal, > 8 tokens")):
        rows.append({"score": "elbo_mc128", "re-measurement": f"another seed at K = 128 (measured, 4 chunks), {grp} pairs",
                     "judgments changed %": summ[key]["seed_flip_rate_mc_elbo"]["K=128"]})
    t = pd.DataFrame(rows).set_index(["score", "re-measurement"])
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "C2_remeasurement.csv"))
    worst = t["judgments changed %"].groupby(level=0).max()
    emit(f, "\nworst case per score: " + ", ".join(f"{s} {v:.2f}%" for s, v in worst.items()))
    emit(f, f"C2: " + ", ".join(f"{s} {'PASS' if worst.get(s, np.nan) <= 2 else 'FAIL'}" for s in SCORES))

    # ------------------------------------------------------------------ C3
    section(f, "C3. Cost: model calls per sentence")
    n = pd.concat([eq.len_good, eq.len_bad])
    emit(f, f"mean sentence length {n.mean():.1f} tokens (equal-length pairs). PLL: n = {n.mean():.1f} calls. Left-to-right: n. Confidence-first: n, sequential, float32."
            f"\nMonte Carlo ELBO: K calls (512 here; 128 in the released LLaDA script). Exact ELBO: 2^n, sentences of at most 8 tokens only.")

    # ------------------------------------------------------------------ thresholds
    section(f, "Flips between two scores (%), by margin threshold in nats (both margins above it; with the Monte Carlo ELBO, also above 2 SE)")
    rows = []
    for x, y in (("pll", "duel_l2r"), ("pll", MC), (MC, "duel_l2r"), ("pll", "duel_conf"), ("duel_l2r", "duel_conf")):
        for grp in ("short", "long"):
            e = eq[eq.group == grp]
            fl = correct(e, x) != correct(e, y)
            small = np.minimum(margin(e, x).abs().values, margin(e, y).abs().values)
            sure = np.ones(len(e), bool)
            if MC in (x, y):
                sure = margin(e, MC).abs().values > 2 * e[f"{MC}_margin_se"].values
            row = {"scores": f"{x} | {y}", "group": grp, "pairs": len(e), "0": round(fl.mean() * 100, 1)}
            for th in (0.5, 1.0, 2.0):
                row[str(th)] = round((fl & (small > th) & sure).mean() * 100, 1)
            rows.append(row)
    t = pd.DataFrame(rows).set_index(["scores", "group"])
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "threshold_sensitivity.csv"))

    section(f, "Verdict by the fixed rule")
    c2 = worst.get(best, np.nan) <= 2
    if c1 and c2:
        v = f"recommend {best}"
    elif c1:
        v = f"conditional recommendation of {best} (C1 passes, C2 fails)"
    else:
        v = f"no clear winner by C1 ({best} has the highest accuracy)"
    emit(f, f"{model}: {v}. The two models must agree for a recommendation.")
    f.close()
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
