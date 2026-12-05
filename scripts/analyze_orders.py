"""Order sensitivity beyond 8 tokens, from 32 sampled unmasking orders per sentence. No GPU.

Usage:  python scripts/analyze_orders.py <llada|dream> [test]

Reads results/runs/direct_<model>_test_orders__start-eos__end-eos (score_direct.py --scores orders,
32 random orders per sentence, 100 pairs per paradigm; the two sentences of an equal-length pair
share their orders). Equal-length pairs only.

  1. Validation on short pairs: the same 32 orders recomputed from the conditional tables must
     give the same judgments, and the exact share over all n! orders is compared with the
     32-order estimate.
  2. Per length group: mean share of sampled orders under which the grammatical sentence wins,
     pairs on which all 32 orders agree, pairs on which most orders are right, and accuracy of
     the mean over orders (an unbiased estimate of the ELBO).
     "All 32 agree" overstates "all orders agree": with more orders, more pairs show a dissenting
     order. Short and long pairs are compared on the same 32-order statistic.
  3. Short against long with the paradigm mix fixed: mean within-paradigm difference over
     paradigms with at least 10 short and 10 long pairs, 95% bootstrap interval over paradigms.
  4. How often each fixed score agrees with the majority of orders.

Writes CSV files and report.txt to results/analysis_orders_<model>_<subset>/.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from common import RESULTS_DIR

RUNS = os.path.join(RESULTS_DIR, "runs")
BOOT = 2000


def run(name):
    return os.path.join(RUNS, name + "__start-eos__end-eos")


def table_check(orders_run, table_run):
    """Recompute the sampled orders' log-likelihoods from the tables (short pairs)."""
    out = []
    for f in sorted(glob.glob(os.path.join(table_run, "tables_n*.npz"))):
        n = int(re.search(r"_n(\d+)\.npz", f).group(1))
        og, ob = (os.path.join(orders_run, f"tokens_{w}_n{n}.npz") for w in ("good", "bad"))
        if not (os.path.exists(og) and os.path.exists(ob)):
            continue
        z, G, B = np.load(f), np.load(og), np.load(ob)
        common, ti, gi = np.intersect1d(z["pair"], G["pair"], return_indices=True)
        common, ti2, bi = np.intersect1d(common, B["pair"], return_indices=True)
        ti, gi = ti[ti2], gi[ti2]
        orders = G["orders"][gi].astype(np.int64)                     # (N, R, n)
        assert (orders == B["orders"][bi]).all(), "equal-length pairs must share their orders"
        bits = 1 << orders
        S = (1 << n) - 1 - (np.cumsum(bits, -1) - bits)               # pattern before each reveal
        k = np.arange(len(common))[:, None, None]
        tot = {w: z[f"logp_{w}"][ti][k, S, orders].astype(np.float64).sum(-1) for w in ("good", "bad")}
        gpu = {"good": G["order_totals"][gi], "bad": B["order_totals"][bi]}
        out.append(pd.DataFrame({"pair": common, "won32_table": (tot["good"] > tot["bad"]).mean(1),
                                 "won32_gpu_check": (gpu["good"] > gpu["bad"]).mean(1),
                                 "max_abs_diff": np.maximum(np.abs(tot["good"] - gpu["good"]).max(1), np.abs(tot["bad"] - gpu["bad"]).max(1))}))
    return pd.concat(out, ignore_index=True) if out else None


def main():
    model = sys.argv[1]
    subset = sys.argv[2] if len(sys.argv) > 2 else "test"
    orun = run(f"direct_{model}_{subset}_orders")
    out_dir = os.path.join(RESULTS_DIR, f"analysis_orders_{model}_{subset}")
    os.makedirs(out_dir, exist_ok=True)
    f = open(os.path.join(out_dir, "report.txt"), "w")
    pd.set_option("display.width", 250)

    def emit(x):
        x = x if isinstance(x, str) else x.to_string()
        print(x)
        f.write(x + "\n")

    def section(t):
        emit("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)

    d = pd.read_csv(os.path.join(orun, "pairs.csv"))
    d = d[d.len_good == d.len_bad].copy()
    d["group"] = np.where(d.len_good <= 8, "short", "long")
    R = np.load(sorted(glob.glob(os.path.join(orun, "tokens_good_n*.npz")))[0])["orders"].shape[1]
    emit(f"model: {model} | subset: {subset} | equal-length pairs: {len(d)} (short {int((d.group == 'short').sum())}, "
         f"long {int((d.group == 'long').sum())}) | sampled orders per sentence: {R}")
    bf = pd.read_csv(os.path.join(run(f"direct_{model}_{subset}"), "pairs.csv"))
    keep = ["pair", "pll_good", "pll_bad", "duel_l2r_good", "duel_l2r_bad", "elbo_mc512_good", "elbo_mc512_bad"]
    d = d.merge(bf[keep], on="pair", how="left")
    c32 = pd.read_csv(os.path.join(run(f"direct_{model}_{subset}_fp32conf"), "pairs.csv"))[["pair", "duel_conf_good", "duel_conf_bad"]]
    d = d.merge(c32, on="pair", how="left")
    trun = run(f"table_{model}_{subset}")
    tab = pd.read_csv(os.path.join(trun, "pairs.csv"))[["pair", "share_orders_good_wins"]]
    d = d.merge(tab, on="pair", how="left")

    # ------------------------------------------------------------------ 1
    section("1. Validation on short pairs: the same orders from the conditional tables")
    chk = table_check(orun, trun)
    if chk is not None:
        chk = chk.merge(d[["pair", "orders_won", "share_orders_good_wins"]], on="pair")
        emit(f"pairs: {len(chk)} | share of orders won, GPU against table, same 32 orders: identical on "
             f"{(np.isclose(chk.orders_won, chk.won32_table)).mean() * 100:.2f}% of pairs, mean absolute difference "
             f"{(chk.orders_won - chk.won32_table).abs().mean():.4f} | largest log-likelihood difference {chk.max_abs_diff.max():.3f} nats "
             f"(median {chk.max_abs_diff.median():.3f}; BF16, two batchings)")
        emit(f"32 sampled orders against all n! orders (table): mean share won {chk.orders_won.mean() * 100:.1f}% against "
             f"{chk.share_orders_good_wins.mean() * 100:.1f}% | correlation {chk.orders_won.corr(chk.share_orders_good_wins):.3f}")
        emit(f"pairs on which all orders agree: all 32 sampled {chk.orders_won.isin([0, 1]).mean() * 100:.1f}% | all n! "
             f"{chk.share_orders_good_wins.isin([0, 1]).mean() * 100:.1f}% (the 32-order figure is an upper bound)")
        chk.to_csv(os.path.join(out_dir, "validation_short.csv"), index=False)

    # ------------------------------------------------------------------ 2
    section(f"2. Order sensitivity by length group ({R} sampled orders, equal-length pairs)")
    def stats(x):
        return pd.Series({"pairs": len(x), "mean share of orders won %": x.orders_won.mean() * 100,
                          f"all {R} orders agree %": x.orders_won.isin([0, 1]).mean() * 100,
                          f"all {R} right %": (x.orders_won == 1).mean() * 100, f"all {R} wrong %": (x.orders_won == 0).mean() * 100,
                          "most orders right %": (x.orders_won > 0.5).mean() * 100,
                          "orders split 25-75% %": x.orders_won.between(0.25, 0.75).mean() * 100,
                          "mean over orders (ELBO estimate), accuracy %": (x.order_mean_good > x.order_mean_bad).mean() * 100})
    t2 = d.groupby("group").apply(stats).loc[["short", "long"]].round(2)
    t2["pairs"] = t2["pairs"].astype(int)
    emit(t2.T)
    t2.to_csv(os.path.join(out_dir, "by_length.csv"))
    hist = pd.crosstab(pd.cut(d.orders_won, [-0.01, 0, 0.25, 0.5, 0.75, 0.99, 1.0],
                              labels=["0", "(0, .25]", "(.25, .5]", "(.5, .75]", "(.75, 1)", "1"]), d.group, normalize="columns").round(3) * 100
    emit("\ndistribution of the share of orders won (% of pairs):")
    emit(hist[["short", "long"]])
    hist.to_csv(os.path.join(out_dir, "share_histogram.csv"))

    # ------------------------------------------------------------------ 3
    section("3. Long minus short with the paradigm mix fixed (paradigms with >= 10 short and >= 10 long pairs)")
    rng = np.random.default_rng(0)
    rows = []
    metrics = {"mean share of orders won": lambda x: x.orders_won.mean() * 100,
               f"all {R} orders agree": lambda x: x.orders_won.isin([0, 1]).mean() * 100,
               "orders split 25-75%": lambda x: x.orders_won.between(0.25, 0.75).mean() * 100}
    cnt = d.groupby(["UID", "group"]).size().unstack(fill_value=0)
    uids = cnt.index[(cnt.get("short", 0) >= 10) & (cnt.get("long", 0) >= 10)]
    for name, fn in metrics.items():
        diff = np.array([fn(d[(d.UID == u) & (d.group == "long")]) - fn(d[(d.UID == u) & (d.group == "short")]) for u in uids])
        raw = fn(d[d.group == "long"]) - fn(d[d.group == "short"])
        if len(diff):
            b = diff[rng.integers(0, len(diff), (BOOT, len(diff)))].mean(1)
            rows.append({"metric": name, "raw difference": round(raw, 1), "paradigms": len(diff), "mix fixed": round(diff.mean(), 1),
                         "95% CI": f"[{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"})
        else:
            rows.append({"metric": name, "raw difference": round(raw, 1), "paradigms": 0})
    t3 = pd.DataFrame(rows)
    emit(t3.to_string(index=False))
    t3.to_csv(os.path.join(out_dir, "length_mix_fixed.csv"), index=False)

    # ------------------------------------------------------------------ 4
    section("4. Agreement (%) of each fixed score with the majority of the sampled orders (pairs with a strict majority)")
    m = d[d.orders_won != 0.5]
    maj = m.orders_won > 0.5
    rows = {}
    for s in ("pll", "elbo_mc512", "duel_l2r", "duel_conf"):
        ok = m[f"{s}_good"].notna()
        rows[s] = {g: ((m[f"{s}_good"] > m[f"{s}_bad"]) == maj)[ok & (m.group == g)].mean() * 100 for g in ("short", "long")}
    t4 = pd.DataFrame(rows).T.round(1)
    emit(t4)
    t4.to_csv(os.path.join(out_dir, "agreement_with_majority.csv"))


if __name__ == "__main__":
    main()
