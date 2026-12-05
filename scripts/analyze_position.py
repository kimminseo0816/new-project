"""Is the position effect a position effect, or a paradigm effect? No GPU, no model.

Usage:  python scripts/analyze_position.py <llada|dream> [dev|test]

Equal-length pairs. For each pair, rel_pos is the position of the first differing token,
0 at the first token and 1 at the last. For each length group (short <= 8 tokens, long > 8):
  - share of the variance of rel_pos that lies within paradigms
  - the change in a rate (flip or accuracy, in points) from rel_pos 0 to rel_pos 1, as an
    ordinary least-squares slope, raw and within paradigm (paradigm means removed)
  - 95% intervals from a bootstrap that resamples paradigms (2,000 resamples)
  - rates by third of the sentence, raw and within paradigm (paradigm means removed, overall mean added back)
The 2026-12-01 check (development subset, decision_log.md) gave point estimates only;
this script repeats it with intervals and on the held-out pairs.

Writes slopes.csv, thirds.csv and report.txt to results/analysis_position_<model>_<subset>/.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from common import RESULTS_DIR

BOOT = 2000
RATES = {"flip pll|l2r": lambda d: (d.pll_good > d.pll_bad) != (d.duel_l2r_good > d.duel_l2r_bad),
         "acc pll": lambda d: d.pll_good > d.pll_bad,
         "acc l2r": lambda d: d.duel_l2r_good > d.duel_l2r_bad}


def rel_positions(run):
    ids = {"good": {}, "bad": {}}
    for w in ids:
        for f in glob.glob(os.path.join(run, f"tokens_{w}_n*.npz")):
            z = np.load(f)
            ids[w].update(zip(z["pair"].tolist(), z["ids"]))
    rel = {}
    for p, g in ids["good"].items():
        b = ids["bad"].get(p)
        if b is not None and len(g) == len(b) and (g != b).any():
            rel[p] = int((g != b).argmax()) / max(len(g) - 1, 1)
    return rel


def slopes(stats):
    """Raw and within-paradigm OLS slopes from per-paradigm sums (n, sx, sy, sxx, sxy)."""
    n, sx, sy, sxx, sxy = (stats[..., i] for i in range(5))
    N, SX, SY, SXX, SXY = n.sum(-1), sx.sum(-1), sy.sum(-1), sxx.sum(-1), sxy.sum(-1)
    raw = (SXY - SX * SY / N) / (SXX - SX ** 2 / N)
    within = (sxy - sx * sy / n).sum(-1) / (sxx - sx ** 2 / n).sum(-1)
    return raw, within


def main():
    model = sys.argv[1]
    subset = sys.argv[2] if len(sys.argv) > 2 else "test"
    run = os.path.join(RESULTS_DIR, "runs", f"direct_{model}_{subset}__start-eos__end-eos")
    df = pd.read_csv(os.path.join(run, "pairs.csv"))
    df = df[df.len_good == df.len_bad].copy()
    df["rel_pos"] = df["pair"].map(rel_positions(run))
    df = df[df.rel_pos.notna()]
    df["group"] = np.where(df.len_good <= 8, "short", "long")
    df["third"] = pd.cut(df.rel_pos, [-0.01, 0.34, 0.67, 1.0], labels=["start", "middle", "end"])
    out_dir = os.path.join(RESULTS_DIR, f"analysis_position_{model}_{subset}")
    os.makedirs(out_dir, exist_ok=True)
    f = open(os.path.join(out_dir, "report.txt"), "w")

    def emit(text):
        print(text)
        f.write(str(text) + "\n")

    emit(f"model: {model} | subset: {subset} | equal-length pairs with a differing token: {len(df)}")
    emit("Change from rel_pos 0 to 1 in points, raw and within paradigm, 95% bootstrap interval over paradigms.\n")
    rng = np.random.default_rng(0)
    rows, thirds = [], []
    for grp in ("short", "long"):
        d = df[df.group == grp]
        uids = d.UID.unique()
        x = d.rel_pos.values
        within_var = (x - d.groupby("UID").rel_pos.transform("mean").values).var() / x.var()
        draws = rng.integers(0, len(uids), size=(BOOT, len(uids)))
        for name, fn in RATES.items():
            y = fn(d).values.astype(float) * 100
            g = pd.DataFrame({"UID": d.UID.values, "x": x, "y": y, "xx": x * x, "xy": x * y})
            s = g.groupby("UID").agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum")).loc[uids].values
            raw, within = slopes(s)
            braw, bwithin = slopes(s[draws])
            ci = lambda b: f"[{np.nanpercentile(b, 2.5):+.1f}, {np.nanpercentile(b, 97.5):+.1f}]"
            rows.append({"group": grp, "rate": name, "pairs": len(d), "paradigms": len(uids),
                         "share of rel_pos variance within paradigms": round(within_var, 3),
                         "raw change": round(raw, 1), "raw 95% CI": ci(braw),
                         "within-paradigm change": round(within, 1), "within 95% CI": ci(bwithin)})
            yd = y - g.groupby("UID").y.transform("mean").values + y.mean()
            t = pd.DataFrame({"third": d.third.values, "raw": y, "within": yd}).groupby("third", observed=True).agg(
                pairs=("raw", "size"), raw=("raw", "mean"), within=("within", "mean")).round(1)
            thirds.append(t.assign(group=grp, rate=name).reset_index())
    s = pd.DataFrame(rows)
    t = pd.concat(thirds)[["group", "rate", "third", "pairs", "raw", "within"]]
    pd.set_option("display.width", 250)
    emit(s.to_string(index=False))
    emit("\nBy third of the sentence (%), raw and within paradigm:")
    emit(t.to_string(index=False))
    s.to_csv(os.path.join(out_dir, "slopes.csv"), index=False)
    t.to_csv(os.path.join(out_dir, "thirds.csv"), index=False)


if __name__ == "__main__":
    main()
