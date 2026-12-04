"""Do the short-sentence findings hold on longer sentences? No GPU, no model.

Usage:  python scripts/analyze_long.py <model> [direct run] [fp32 confidence run] [table run] [fp32 table run]
        defaults for <model> = llada or dream:
          direct run     direct_<model>_dev__start-eos__end-eos
          fp32 conf run  direct_<model>_dev_fp32conf__start-eos__end-eos   (optional)
          table run      startopts_<model>_dev__start-eos__end-eos         (optional, validation)
          fp32 table run startopts_<model>_dev_fp32__start-eos__end-eos    (optional, validation)

Reads the runs under results/runs/ and writes CSV files and report.txt to
results/analysis_long_<model>/. Exploratory: development subset only.

Length groups: equal-length pairs of at most 8 tokens (the range the conditional table covers),
equal-length pairs of more than 8 tokens, and pairs whose two sentences differ in length.
"""
import glob
import json
import os
import sys
from math import erf, sqrt

import numpy as np
import pandas as pd

from common import RESULTS_DIR
from published import MERGE

SHORT, LONG, UNEQ = "equal, <= 8 tokens", "equal, > 8 tokens", "unequal length"
GROUPS = [SHORT, LONG, UNEQ]
TH = 0.5  # margin threshold in nats (candidate, not fixed)


def run_dir(name):
    return os.path.join(RESULTS_DIR, "runs", name)


def load_pairs(name):
    path = os.path.join(run_dir(name), "pairs.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def margin(df, s):
    return df[f"{s}_good"] - df[f"{s}_bad"]


def correct(df, s):
    return margin(df, s) > 0


def load_ids(name):
    """{pair: (ids_good, ids_bad)} from the tokens_*.npz files of a direct run."""
    out = {"good": {}, "bad": {}}
    for w in out:
        for f in glob.glob(os.path.join(run_dir(name), f"tokens_{w}_n*.npz")):
            z = np.load(f)
            out[w].update(zip(z["pair"].tolist(), z["ids"]))
    return out


def section(f, title):
    line = "\n" + "=" * 110 + f"\n{title}\n" + "=" * 110
    print(line)
    f.write(line + "\n")


def emit(f, obj):
    text = obj if isinstance(obj, str) else obj.to_string()
    print(text)
    f.write(text + "\n")


def by(df, key, fn):
    """Apply fn to each group of df[key], plus an ALL row."""
    parts = {k: fn(d) for k, d in df.groupby(key, observed=True)}
    parts["ALL"] = fn(df)
    return pd.DataFrame(parts).T


def main():
    model = sys.argv[1]
    arg = lambda i, default: sys.argv[i] if len(sys.argv) > i else default
    direct = arg(2, f"direct_{model}_dev__start-eos__end-eos")
    conf32 = arg(3, f"direct_{model}_dev_fp32conf__start-eos__end-eos")
    table = arg(4, f"startopts_{model}_dev__start-eos__end-eos")
    table32 = arg(5, f"startopts_{model}_dev_fp32__start-eos__end-eos")

    df = load_pairs(direct)
    mc = next(c[:-5] for c in df.columns if c.startswith("elbo_mc") and c.endswith("_good") and "seed" not in c and "_se_" not in c)
    df["phenomenon"] = df["linguistics_term"].replace(MERGE)
    df["group"] = pd.Categorical(np.where(df.len_good != df.len_bad, UNEQ, np.where(df.len_good <= 8, SHORT, LONG)), GROUPS)
    c32 = load_pairs(conf32)
    have32 = c32 is not None
    if have32:
        df = df.rename(columns={f"duel_conf_{w}": f"duel_conf_bf16_{w}" for w in ("good", "bad")})
        df = df.merge(c32[["pair", "duel_conf_good", "duel_conf_bad"]], on="pair", how="left")
    qwen = load_pairs("ar_qwen")
    if qwen is not None:
        df = df.merge(qwen[["pair", "ar_good", "ar_bad"]].rename(columns={"ar_good": "qwen_good", "ar_bad": "qwen_bad"}), on="pair", how="left")
    scores = ["pll", mc, "duel_l2r", "duel_conf"]
    pairs_of_scores = [("pll", mc), ("pll", "duel_l2r"), (mc, "duel_l2r"), ("duel_l2r", "duel_conf"), ("pll", "duel_conf")]

    held_out = "_test" in direct
    out_dir = os.path.join(RESULTS_DIR, f"analysis_long_{model}" + ("_test" if held_out else ""))
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    f = open(os.path.join(out_dir, "report.txt"), "w")
    emit(f, f"model: {model} | direct run: {direct} | pairs: {len(df)} | confidence-first in float32: {have32}")
    emit(f, ("Held-out pairs (the 60,300 not in the development subset). " if held_out else "Exploratory. Development subset only. ") + "No exact ELBO here: " + mc + " (mean of all Monte Carlo samples) stands in for it.")

    # ------------------------------------------------------------------ V. validation against the table
    section(f, "V. Validation on short pairs: the direct code against the conditional table (same pairs, same setting)")
    for label, tname, dname, cols in (("BF16 table", table, None, [("pll", "pll"), ("duel_l2r", "duel_l2r"), ("elbo_exact", mc)]),
                                      ("float32 table", table32, conf32, [("duel_conf", "duel_conf")])):
        t = load_pairs(tname)
        if t is None:
            emit(f, f"{label}: run {tname} not found, skipped")
            continue
        if dname is not None and not have32:
            emit(f, f"{label}: no float32 confidence-first run, skipped")
            continue
        m = t.merge(df, on="pair", suffixes=("_t", ""))
        rows = []
        for ts, ds in cols:
            tg, tb_ = (m[f"{ts}_{w}_t"] if f"{ts}_{w}_t" in m else m[f"{ts}_{w}"] for w in ("good", "bad"))
            dg, db = m[f"{ds}_good"], m[f"{ds}_bad"]
            row = {"table score": ts, "direct score": ds, "pairs": len(m),
                   "max |score diff|": round(float(max((tg - dg).abs().max(), (tb_ - db).abs().max())), 3),
                   "median |score diff|": round(float(pd.concat([(tg - dg).abs(), (tb_ - db).abs()]).median()), 4),
                   "judgments that differ": int(((tg > tb_) != (dg > db)).sum()),
                   "% that differ": round(float(((tg > tb_) != (dg > db)).mean()) * 100, 2)}
            if ts == "elbo_exact":
                z = (dg - db).abs() / m[f"{mc}_margin_se"]
                row["% expected from sampling noise"] = round(float(z.map(lambda v: 0.5 * (1 - erf(v / sqrt(2)))).mean()) * 100, 2)
            rows.append(row)
        emit(f, f"\n{label} ({tname}):")
        emit(f, pd.DataFrame(rows).set_index("table score"))
    emit(f, "\nPLL, left-to-right and confidence-first are the same quantity computed twice, in different batches, so differences"
            "\nare numerical noise. The exact ELBO against the Monte Carlo mean also differs by sampling noise; the last column"
            "\nis the flip rate that noise alone predicts (normal approximation from the paired standard error).")

    # ------------------------------------------------------------------ A. accuracy by length group
    section(f, "A. Accuracy (%) by length group")
    ref = ["qwen"] if "qwen_good" in df else []
    a = by(df, "group", lambda d: pd.Series({"pairs": len(d), **{s: correct(d, s).mean() * 100 for s in scores + ref}})).round(1)
    a["pairs"] = a["pairs"].astype(int)
    emit(f, a)
    emit(f, "qwen = Qwen2.5-7B left to right, on the same pairs (reference).")
    a.to_csv(os.path.join(out_dir, "A_accuracy_by_group.csv"))

    # ------------------------------------------------------------------ B. flips between scores
    section(f, f"B. Pairs judged in opposite ways by two scores (%), by length group; in brackets: both |margins| > {TH} nats")
    def flips(d):
        o = {"pairs": len(d)}
        for x, y in pairs_of_scores:
            fl = correct(d, x) != correct(d, y)
            big = fl & (np.minimum(margin(d, x).abs(), margin(d, y).abs()) > TH)
            o[f"{x}|{y}"] = round(fl.mean() * 100, 1)
            o[f"{x}|{y} >{TH}"] = round(big.mean() * 100, 1)
        return pd.Series(o)
    b = by(df, "group", flips)
    b["pairs"] = b["pairs"].astype(int)
    emit(f, b)
    b.to_csv(os.path.join(out_dir, "B_flips_by_group.csv"))

    # Monte Carlo noise floor
    z = margin(df, mc).abs() / df[f"{mc}_margin_se"]
    df["mc_flip_prob"] = z.map(lambda v: 0.5 * (1 - erf(v / sqrt(2))))
    summ = json.load(open(os.path.join(run_dir(direct), "summary.json")))["by_length_group"]
    nf = pd.DataFrame({"sampling-noise flip probability of " + mc + " (%)": df.groupby("group", observed=True)["mc_flip_prob"].mean() * 100,
                       "median margin SE (nats)": df.groupby("group", observed=True)[f"{mc}_margin_se"].median()}).round(2)
    for K in ("K=32", "K=128"):
        nf[f"seed-flip {K} (%)"] = [summ.get(g, {}).get("seed_flip_rate_mc_elbo", {}).get(K) for g in nf.index]
    emit(f, "\nMonte Carlo ELBO noise. Flip probability = chance that a fresh draw of the same size reverses the judgment.")
    emit(f, nf)
    nf.to_csv(os.path.join(out_dir, "B_mc_noise.csv"))

    # ------------------------------------------------------------------ C. by sentence length
    section(f, "C. By sentence length in tokens (equal-length pairs)")
    eq = df[df.group != UNEQ].copy()
    eq["length"] = pd.cut(eq.len_good, [0, 6, 8, 10, 12, 100], labels=["2-6", "7-8", "9-10", "11-12", "13+"])
    def acc_flip(d):
        return pd.Series({"pairs": len(d), **{f"acc_{s}": round(correct(d, s).mean() * 100, 1) for s in scores},
                          **{f"flip_{x}|{y}": round((correct(d, x) != correct(d, y)).mean() * 100, 1) for x, y in pairs_of_scores[:3]}})
    c = by(eq, "length", acc_flip)
    c["pairs"] = c["pairs"].astype(int)
    emit(f, c)
    c.to_csv(os.path.join(out_dir, "C_by_length.csv"))

    # ------------------------------------------------------------------ D. position of the differing token
    section(f, "D. Position of the first differing token (equal-length pairs), short against long")
    ids = load_ids(direct)
    rel = {}
    for p in eq["pair"]:
        g, bd = ids["good"].get(p), ids["bad"].get(p)
        if g is not None and bd is not None and len(g) == len(bd) and (g != bd).any():
            rel[p] = int((g != bd).argmax()) / max(len(g) - 1, 1)
    eq["rel_pos"] = eq["pair"].map(rel)
    eq["position"] = pd.cut(eq["rel_pos"], [-0.01, 0.34, 0.67, 1.0], labels=["start third", "middle third", "end third"])
    for g in (SHORT, LONG):
        d = eq[(eq.group == g) & eq.position.notna()]
        t = by(d, "position", lambda x: pd.Series({"pairs": len(x), "flip_pll|duel_l2r": round((correct(x, "pll") != correct(x, "duel_l2r")).mean() * 100, 1),
                                                   **{f"acc_{s}": round(correct(x, s).mean() * 100, 1) for s in scores}}))
        t["pairs"] = t["pairs"].astype(int)
        emit(f, f"\n{g}:")
        emit(f, t)
        t.to_csv(os.path.join(out_dir, f"D_position_{'short' if g == SHORT else 'long'}.csv"))

    # ------------------------------------------------------------------ E. by phenomenon
    section(f, "E. By phenomenon: accuracy (%) and PLL vs left-to-right flips (%), short against long (equal-length pairs)")
    parts = []
    for g, tag in ((SHORT, "short"), (LONG, "long")):
        d = eq[eq.group == g]
        t = d.groupby("phenomenon").apply(lambda x: pd.Series({
            "pairs": len(x), "pll": correct(x, "pll").mean() * 100, mc: correct(x, mc).mean() * 100,
            "l2r": correct(x, "duel_l2r").mean() * 100, "flip": (correct(x, "pll") != correct(x, "duel_l2r")).mean() * 100})).round(1)
        parts.append(t.add_prefix(tag + " "))
    e = pd.concat(parts, axis=1)
    emit(f, e)
    e.to_csv(os.path.join(out_dir, "E_by_phenomenon.csv"))
    both = e.dropna()
    both = both[(both["short pairs"] >= 20) & (both["long pairs"] >= 20)]
    if len(both) >= 3:
        emit(f, f"\nphenomena with at least 20 pairs in both groups: {len(both)}. Spearman correlation of the flip rate, short against long: "
                f"{both['short flip'].rank().corr(both['long flip'].rank()):.2f}")

    # ------------------------------------------------------------------ F. confidence-first precision
    if have32:
        section(f, "F. Confidence-first: BF16 against float32, by length group")
        def prec(d):
            fl = correct(d, "duel_conf") != correct(d, "duel_conf_bf16")
            big = fl & (np.minimum(margin(d, "duel_conf").abs(), margin(d, "duel_conf_bf16").abs()) > TH)
            return pd.Series({"pairs": len(d), "judgments changed (%)": round(fl.mean() * 100, 2), f"with both |margins| > {TH} (%)": round(big.mean() * 100, 2),
                              "acc bf16": round(correct(d, "duel_conf_bf16").mean() * 100, 1), "acc fp32": round(correct(d, "duel_conf").mean() * 100, 1)})
        p = by(df, "group", prec)
        emit(f, p)
        p.to_csv(os.path.join(out_dir, "F_conf_precision.csv"))

    # ------------------------------------------------------------------ G. against Qwen, by paradigm
    if ref:
        section(f, "G. Per-paradigm accuracy against Qwen2.5-7B (left to right), all pairs of this run. Descriptive only.")
        g = df.groupby("UID").apply(lambda x: pd.Series({"qwen": correct(x, "qwen").mean() * 100, **{s: correct(x, s).mean() * 100 for s in scores}})).round(1)
        g.to_csv(os.path.join(out_dir, "G_by_paradigm_vs_qwen.csv"))
        rows = [{"score": s, "mean accuracy": round(g[s].mean(), 1), "mean minus qwen": round((g[s] - g.qwen).mean(), 1),
                 "paradigms above qwen by 10+": int((g[s] - g.qwen >= 10).sum()), "paradigms below qwen by 10+": int((g.qwen - g[s] >= 10).sum()),
                 "correlation with qwen (Pearson)": round(g[s].corr(g.qwen), 2),
                 "pairs judged differently from qwen (%)": round((correct(df, s) != correct(df, "qwen")).mean() * 100, 1)} for s in scores]
        emit(f, pd.DataFrame(rows).set_index("score"))
        emit(f, f"qwen mean accuracy on these pairs: {g.qwen.mean():.1f}")
        d = (g["pll"] - g.qwen).sort_values()
        emit(f, "\nLargest differences, PLL minus qwen (points):")
        emit(f, pd.concat([d.head(6), d.tail(6)]).rename("pll - qwen").to_frame().join(g[["qwen", "pll", "duel_l2r"]]))
    f.close()
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
