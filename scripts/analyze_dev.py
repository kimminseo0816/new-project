"""Interim analysis of the development-subset table runs. No GPU, no model.

Usage:  python scripts/analyze_dev.py [group] [primary]
        defaults: group = startopts_llada_dev, primary = start-eos__end-eos

Reads results/runs/<group>__*/ and writes CSV files and report.txt to results/analysis_<group>/.
Everything here is exploratory: it uses the development subset only.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import table as tb
from common import RESULTS_DIR
from published import MERGE

SCORES = ["pll", "elbo_exact", "duel_l2r", "duel_conf"]
PAIRS_OF_SCORES = [("pll", "elbo_exact"), ("pll", "duel_l2r"), ("elbo_exact", "duel_l2r"), ("duel_l2r", "duel_conf")]
KS = [16, 32, 64, 128, 256, 512]
SEEDS = 20


def margin(df, s):
    return df[f"{s}_good"] - df[f"{s}_bad"]


def load_runs(group):
    runs = {}
    for d in sorted(glob.glob(os.path.join(RESULTS_DIR, "runs", group + "__*"))):
        name = os.path.basename(d).split("__", 1)[1]
        df = pd.read_csv(os.path.join(d, "pairs.csv"))
        df["phenomenon"] = df["linguistics_term"].replace(MERGE)
        runs[name] = (d, df, json.load(open(os.path.join(d, "summary.json"))))
    return runs


def load_tables(run_dir):
    """{n: dict of arrays} with pair, ids_good, ids_bad, logp_good, logp_bad."""
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "tables_n*.npz"))):
        z = np.load(f)
        out[int(os.path.basename(f)[8:-4])] = {k: z[k] for k in ("pair", "ids_good", "ids_bad", "logp_good", "logp_bad")}
    return out


def section(f, title):
    line = "\n" + "=" * 100 + f"\n{title}\n" + "=" * 100
    print(line)
    f.write(line + "\n")


def emit(f, obj):
    text = obj if isinstance(obj, str) else obj.to_string()
    print(text)
    f.write(text + "\n")


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "startopts_llada_dev"
    primary = sys.argv[2] if len(sys.argv) > 2 else "start-eos__end-eos"
    runs = load_runs(group)
    out_dir = os.path.join(RESULTS_DIR, f"analysis_{group}")
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    run_dir, df, _ = runs[primary]
    f = open(os.path.join(out_dir, "report.txt"), "w")
    emit(f, f"group: {group} | primary setting: {primary} | pairs: {len(df)} | settings: {len(runs)}")
    emit(f, ("Held-out pairs (not in the development subset)" if "_test" in group else "Exploratory. Development subset only")
            + ": equal-length pairs of at most 8 tokens.")

    # ------------------------------------------------------------------ A. by phenomenon
    section(f, "A. Accuracy (%) and cross-score flip rate (%) by phenomenon, primary setting")
    g = df.groupby("phenomenon")
    a = pd.DataFrame({"pairs": g.size()})
    for s in SCORES:
        a[f"acc_{s}"] = g.apply(lambda d: (margin(d, s) > 0).mean() * 100)
    for x, y in PAIRS_OF_SCORES:
        a[f"flip_{x}|{y}"] = g.apply(lambda d: ((margin(d, x) > 0) != (margin(d, y) > 0)).mean() * 100)
    total = pd.DataFrame({"pairs": [len(df)], **{f"acc_{s}": [(margin(df, s) > 0).mean() * 100] for s in SCORES},
                          **{f"flip_{x}|{y}": [((margin(df, x) > 0) != (margin(df, y) > 0)).mean() * 100] for x, y in PAIRS_OF_SCORES}},
                         index=["ALL"])
    a = pd.concat([a, total]).round(1)
    a.to_csv(os.path.join(out_dir, "A_by_phenomenon.csv"))
    emit(f, a)

    by_uid = df.groupby("UID").apply(lambda d: pd.Series(
        {"pairs": len(d), **{f"acc_{s}": (margin(d, s) > 0).mean() * 100 for s in SCORES},
         "flip_pll|duel_l2r": ((margin(d, "pll") > 0) != (margin(d, "duel_l2r") > 0)).mean() * 100})).round(1)
    by_uid.to_csv(os.path.join(out_dir, "A_by_paradigm.csv"))
    emit(f, "\nParadigms with the highest PLL vs left-to-right flip rate (at least 20 pairs):")
    emit(f, by_uid[by_uid.pairs >= 20].sort_values("flip_pll|duel_l2r", ascending=False).head(12))

    # ------------------------------------------------------------------ B. where flips happen
    section(f, "B. Flip rate (%) by pair property, primary setting")
    tables = load_tables(run_dir)
    prop = []
    for n, t in tables.items():
        diff = t["ids_good"] != t["ids_bad"]
        first = diff.argmax(1)
        last = n - 1 - diff[:, ::-1].argmax(1)
        prop.append(pd.DataFrame({"pair": t["pair"], "n_tokens": n, "n_diff_tokens": diff.sum(1),
                                  "first_diff": first, "last_diff": last, "rel_pos": first / max(n - 1, 1)}))
    df = df.merge(pd.concat(prop), on="pair", how="left")
    df["position"] = pd.cut(df["rel_pos"], [-0.01, 0.34, 0.67, 1.0], labels=["start third", "middle third", "end third"])
    df["n_diff"] = df["n_diff_tokens"].clip(upper=3).map({1: "1", 2: "2", 3: "3+"})
    for x, y in PAIRS_OF_SCORES:
        df[f"flip_{x}|{y}"] = (margin(df, x) > 0) != (margin(df, y) > 0)
    flip_cols = [f"flip_{x}|{y}" for x, y in PAIRS_OF_SCORES]
    for key, label in (("position", "position of the first differing token"), ("n_diff", "number of differing token positions"),
                       ("n_tokens", "sentence length in tokens"), ("one_prefix_method", "BLiMP one_prefix flag (pairs share a prefix)")):
        t = df.groupby(key, observed=True)[flip_cols].mean().mul(100).round(1)
        t.insert(0, "pairs", df.groupby(key, observed=True).size())
        for s in ("pll", "duel_l2r"):
            t[f"acc_{s}"] = df.groupby(key, observed=True).apply(lambda d: (margin(d, s) > 0).mean() * 100).round(1)
        emit(f, f"\nby {label}:")
        emit(f, t)
        t.to_csv(os.path.join(out_dir, f"B_by_{key}.csv"))

    # ------------------------------------------------------------------ C. margins
    section(f, "C. How large are the margins? (margin = score(good) - score(bad), nats), primary setting")
    q = pd.DataFrame({s: margin(df, s).abs().quantile([.05, .1, .25, .5, .75]).round(2) for s in SCORES})
    q.index = [f"|margin| quantile {x}" for x in q.index]
    emit(f, q)
    rows = []
    for x, y in PAIRS_OF_SCORES:
        fl = df[f"flip_{x}|{y}"]
        small = np.minimum(margin(df, x).abs(), margin(df, y).abs())[fl]
        rows.append({"scores": f"{x} | {y}", "flips": int(fl.sum()), "flip_%": round(fl.mean() * 100, 1),
                     "median smaller |margin|": round(small.median(), 2),
                     **{f"% of pairs flipping with both |margins| > {th}": round((small > th).sum() / len(df) * 100, 1) for th in (0.25, 0.5, 1.0, 2.0)}})
    c = pd.DataFrame(rows).set_index("scores")
    emit(f, "\nFlips between two scores, and how many survive a margin threshold:")
    emit(f, c)
    c.to_csv(os.path.join(out_dir, "C_margins.csv"))

    # ------------------------------------------------------------------ D. Monte Carlo ELBO noise
    section(f, "D. Monte Carlo ELBO read from the tables: seed noise by K, two samplers, primary setting")
    rng = np.random.default_rng(0)
    exact_correct = {}
    stats = {(samp, K): {"same": 0.0, "vs_exact": 0.0, "pairs": 0} for samp in ("independent", "official") for K in KS}
    bias = []
    for n, t in tables.items():
        Tg, Tb = t["logp_good"], t["logp_bad"]
        P = len(Tg)
        eg, eb = tb.exact_elbo(Tg), tb.exact_elbo(Tb)
        probs = tb.stratified_count_probs(n)
        og, ob = tb.expected_mc_elbo(Tg, probs), tb.expected_mc_elbo(Tb, probs)
        bias.append(pd.DataFrame({"pair": t["pair"], "n_tokens": n, "bias_good": og - eg, "bias_bad": ob - eb,
                                  "exact_correct": eg > eb, "official_limit_correct": og > ob}))
        for samp, sampler in (("independent", tb.sample_masks), ("official", tb.sample_masks_stratified)):
            for K in KS:
                correct = np.zeros((P, SEEDS), dtype=bool)
                for s in range(SEEDS):
                    pat, l = sampler(n, P * K, rng)
                    pat, l = pat.reshape(P, K), l.reshape(P, K)
                    idx = np.arange(P)[:, None]
                    g = ((n / l) * Tg[idx, pat].astype(np.float64).sum(-1)).mean(1)
                    b = ((n / l) * Tb[idx, pat].astype(np.float64).sum(-1)).mean(1)
                    correct[:, s] = g > b
                cnt = correct.sum(1)
                st = stats[samp, K]
                st["same"] += (2 * cnt * (SEEDS - cnt) / (SEEDS * (SEEDS - 1))).sum()
                st["vs_exact"] += (correct != (eg > eb)[:, None]).mean(1).sum()
                st["pairs"] += P
    d = pd.DataFrame([{"sampler": samp, "K": K, "seed-flip %": round(st["same"] / st["pairs"] * 100, 2),
                       "flips against exact ELBO %": round(st["vs_exact"] / st["pairs"] * 100, 2)} for (samp, K), st in stats.items()])
    d = d.pivot(index="K", columns="sampler")
    emit(f, "seed-flip = two seeds disagree on a pair. Both sentences of a pair share their masks. 'official' = LLaDA's batch-of-16 scheme.")
    emit(f, d)
    d.to_csv(os.path.join(out_dir, "D_seed_noise.csv"))
    bias = pd.concat(bias)
    both = pd.concat([bias.bias_good, bias.bias_bad])
    emit(f, "\nBias of the official sampler (what it converges to, minus the exact ELBO), nats per sentence:")
    bt = bias.groupby("n_tokens").apply(lambda x: pd.Series({
        "pairs": len(x), "mean bias": pd.concat([x.bias_good, x.bias_bad]).mean(),
        "mean |bias|": pd.concat([x.bias_good, x.bias_bad]).abs().mean(), "max |bias|": pd.concat([x.bias_good, x.bias_bad]).abs().max(),
        "judgments changed by the bias alone": int((x.exact_correct != x.official_limit_correct).sum())})).round(4)
    emit(f, bt)
    emit(f, f"all lengths: mean |bias| {both.abs().mean():.4f}, max |bias| {both.abs().max():.4f}, "
            f"judgments changed {int((bias.exact_correct != bias.official_limit_correct).sum())} of {len(bias)}")
    bt.to_csv(os.path.join(out_dir, "D_official_sampler_bias.csv"))

    # ------------------------------------------------------------------ E. effect of the context, by phenomenon
    section(f, "E. Accuracy change (points) from the context, by phenomenon")
    def acc_by_ph(name, s):
        d2 = runs[name][1]
        return (margin(d2, s) > 0).groupby(d2["phenomenon"]).mean() * 100
    comps = [("end token: eos/eos minus eos/none", "start-eos__end-eos", "start-eos__end-none"),
             ("start token: eos/none minus none/none", "start-eos__end-none", "start-none__end-none"),
             ("both: eos/eos minus none/none", "start-eos__end-eos", "start-none__end-none")]
    comps = [c for c in comps if c[1] in runs and c[2] in runs]
    e = pd.DataFrame({"pairs": df.groupby("phenomenon").size()})
    for label, hi, lo in comps:
        for s in ("pll", "elbo_exact", "duel_l2r"):
            e[f"{label.split(':')[0]} | {s}"] = (acc_by_ph(hi, s) - acc_by_ph(lo, s)).round(1)
    emit(f, e)
    e.to_csv(os.path.join(out_dir, "E_context_effect.csv"))

    # ------------------------------------------------------------------ F. cross-score flips in every setting
    section(f, "F. Flip rate (%) between scores, in every setting")
    rows = []
    for name, (_, d2, _) in runs.items():
        rows.append({"setting": name, **{f"{x}|{y}": round(((margin(d2, x) > 0) != (margin(d2, y) > 0)).mean() * 100, 1)
                                         for x, y in PAIRS_OF_SCORES + [("pll", "duel_conf"), ("elbo_exact", "duel_conf")]}})
    fr = pd.DataFrame(rows).set_index("setting")
    emit(f, fr)
    emit(f, "range over settings:\n" + pd.DataFrame({"min": fr.min(), "max": fr.max()}).to_string())
    fr.to_csv(os.path.join(out_dir, "F_cross_score_flips.csv"))

    # ------------------------------------------------------------------ G. unmasking orders
    section(f, "G. Share of unmasking orders under which the grammatical sentence wins, primary setting")
    w = df["share_orders_good_wins"]
    bins = pd.cut(w, [-0.001, 0.0, 0.25, 0.5, 0.75, 0.999999, 1.0],
                  labels=["0 (never)", "0 to 0.25", "0.25 to 0.5", "0.5 to 0.75", "0.75 to <1", "1 (always)"])
    gdist = (bins.value_counts(normalize=True).sort_index() * 100).round(1)
    emit(f, gdist.rename("% of pairs"))
    emit(f, f"mean share: {w.mean():.3f} | pairs where a majority of orders is right: {(w > 0.5).mean() * 100:.1f}% "
            f"| left-to-right right: {(margin(df, 'duel_l2r') > 0).mean() * 100:.1f}%")
    by_ph = df.groupby("phenomenon")["share_orders_good_wins"].agg(["mean", lambda x: (x.isin([0, 1])).mean()]).round(3)
    by_ph.columns = ["mean share", "pairs where all orders agree"]
    emit(f, by_ph)
    by_ph.to_csv(os.path.join(out_dir, "G_orders_by_phenomenon.csv"))
    f.close()
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
