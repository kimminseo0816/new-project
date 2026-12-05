"""Compare table runs that differ in one setting (start token, end token, precision).

Usage:  python scripts/compare_runs.py results/runs/startopts_llada_dev__*
        python scripts/compare_runs.py RUN_A RUN_B ...   (run folders, or names under results/runs)

Prints, and saves to results/compare_<name>.json:
  - per run: accuracy of each score, seed noise, the position-symmetry measure, order statistics
  - per score: how often two runs give opposite judgments on the same pair
All runs must hold the same pairs.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from common import RESULTS_DIR

SCORES = ["pll", "duel_l2r", "duel_conf", "elbo_exact"]


def load(path):
    if not os.path.isdir(path):
        path = os.path.join(RESULTS_DIR, "runs", path)
    name = os.path.basename(os.path.normpath(path))
    return name, pd.read_csv(os.path.join(path, "pairs.csv")), json.load(open(os.path.join(path, "summary.json")))


def common_prefix_stripped(names):
    pre = os.path.commonprefix(names)
    pre = pre[:pre.rfind("__") + 2] if "__" in pre else ""
    return [n[len(pre):] for n in names], pre.rstrip("_")


def main():
    runs = [load(p) for p in sys.argv[1:]]
    if len(runs) < 2:
        raise SystemExit(__doc__)
    labels, group = common_prefix_stripped([r[0] for r in runs])
    pairs = runs[0][1]["pair"].values
    for name, df, _ in runs:
        if not np.array_equal(df["pair"].values, pairs):
            raise SystemExit(f"{name} holds different pairs from {runs[0][0]}")
    n_pairs = len(pairs)
    pd.set_option("display.width", 250)

    rows = []
    for label, (name, df, sm) in zip(labels, runs):
        row = {"run": label}
        for s in SCORES:
            row[f"acc_{s}"] = round(float((df[f"{s}_good"] > df[f"{s}_bad"]).mean()) * 100, 1)
        row["seed_flip_K128"] = sm["seed_flip_rate_mc_elbo"].get("K=128")
        row["all_masked_conf_range"] = round(sm.get("all_masked_confidence_range_nats", {}).get("median", float("nan")), 4)
        row["conf_is_l2r"] = sm.get("confidence_first_is_left_to_right")
        row["all_orders_agree"] = sm["share_orders_good_wins"]["pairs_all_orders_agree"]
        row["order_std"] = sm["order_std_nats"]["median"]
        row["batch_diff_max"] = round(max(sm["numeric_check_direct_vs_table"][k] for k in ("pll_max_abs_diff", "l2r_max_abs_diff")), 3)
        rows.append(row)
    per_run = pd.DataFrame(rows).set_index("run")
    se = 100 * np.sqrt(0.8 * 0.2 / n_pairs)
    print(f"group: {group or '(mixed)'} | pairs: {n_pairs} | one accuracy has a standard error of about {se:.1f} points\n")
    print("Per run (accuracies in %, seed flip in %, ranges in nats):")
    print(per_run.to_string())

    out = {"group": group, "pairs": int(n_pairs), "per_run": per_run.reset_index().to_dict("records"), "flips_between_runs": {}}
    for s in SCORES:
        correct = np.stack([(df[f"{s}_good"] > df[f"{s}_bad"]).values for _, df, _ in runs])
        flips = (correct[:, None, :] != correct[None, :, :]).mean(-1) * 100
        table = pd.DataFrame(flips, index=labels, columns=labels).round(1)
        print(f"\n{s}: % of pairs where two runs give opposite judgments")
        print(table.to_string())
        out["flips_between_runs"][s] = table.to_dict()
        agree_all = (correct == correct[0]).all(0).mean() * 100
        print(f"   pairs judged the same way by every run: {agree_all:.1f}%")
        out["flips_between_runs"][s + "__same_in_all_runs_pct"] = round(float(agree_all), 1)

    path = os.path.join(RESULTS_DIR, f"compare_{group or 'runs'}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
