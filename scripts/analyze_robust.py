"""Session 8 robustness checks (plan fixed in decision_log.md before the runs). No GPU, no model.

Usage:  python scripts/analyze_robust.py <llada|dream> [r1,r2,r3,r4]

R1  Context setting. The two development settings with the smallest PLL - exact ELBO gap per model
    (the worst cases for PLL), scored on 100 held-out pairs per paradigm. Pass mark per setting, on
    equal-length pairs: PLL has the highest paradigm-mean accuracy, and the 95% paired-bootstrap
    interval of PLL minus every other score excludes zero. The primary setting on the same pairs
    is shown for comparison.
R2  Unequal-length pairs included: PLL minus each other score on all held-out pairs, and on the
    unequal-length pairs alone (primary setting).
R3  Critical span: pairs that differ at two or more positions. D = the differing positions.
    (a) direct run, every length: margin = terms at D + the other terms;
    (b) tables, <= 8 tokens: with every position of D masked the two sentences are the same input,
        so sum over D of log p(good token) - log p(bad token) is the model's preference given the
        visible tokens.
R4  Label noise: PLL minus ELBO after removing paradigms with low human agreement in BLiMP's own
    validation (Warstadt et al. 2020; data/blimp_human/human_validation_summary.csv, from
    github.com/alexwarstadt/blimp raw_results/summary).

Writes CSV files and report.txt to results/analysis_robust_<model>/.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from analyze_plan1201 import MC, SCORES, ci, correct, emit, load, run, section
from analyze_recommend import MIN_PAIRS, paired_boot
from common import RESULTS_DIR
from published import MERGE

# Fixed in the plan: two worst-case settings per model (start, end).
R1_SETTINGS = {"llada": [("bos+prompt", "none"), ("prompt", "none")],
               "dream": [("eos+prompt", "none"), ("bos+prompt", "none")]}
HUMAN = os.path.join(os.path.dirname(RESULTS_DIR), "data", "blimp_human", "human_validation_summary.csv")
NAMES = {"pll": "PLL", MC: "ELBO (K=512)", "duel_l2r": "left-to-right", "duel_conf": "confidence-first"}


def accuracy_rows(eq, label):
    n_par = eq.groupby("UID").size()
    big = n_par.index[n_par >= MIN_PAIRS]
    row = {"setting": label, "pairs": len(eq), "paradigms": len(big)}
    for s in SCORES:
        c = pd.Series(correct(eq, s))
        row[NAMES[s]] = c.groupby(eq.UID.values).mean()[big].mean() * 100
        for grp in ("short", "long"):
            row[f"{NAMES[s]} {grp}"] = correct(eq[eq.group == grp], s).mean() * 100
    return row


def compare(eq, rng, macro=True):
    """PLL minus every other score: (best score, {score: (diff, ci, excludes zero)})."""
    out = {}
    for s in SCORES[1:]:
        diff, boot = paired_boot(eq, "pll", s, rng, macro)
        out[s] = (diff, ci(boot), np.percentile(boot, 2.5) > 0 or np.percentile(boot, 97.5) < 0, np.percentile(boot, 2.5) > 0)
    return out


def load_setting(model, start, end, meta):
    tag = f"start-{start}__end-{end}"
    a = os.path.join(run(f"direct_{model}_test100_r1__{tag}"), "pairs.csv")
    b = os.path.join(run(f"direct_{model}_test100_r1_fp32conf__{tag}"), "pairs.csv")
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    d = pd.read_csv(a).drop(columns=["duel_conf_good", "duel_conf_bad"], errors="ignore")
    d = d.merge(pd.read_csv(b)[["pair", "duel_conf_good", "duel_conf_bad"]], on="pair")
    d["phenomenon"] = d["linguistics_term"].replace(MERGE)
    d["group"] = np.where(d.len_good != d.len_bad, "unequal", np.where(d.len_good <= 8, "short", "long"))
    return d


# ---------------------------------------------------------------------------------------- R1
def r1(f, model, d, out_dir, rng):
    section(f, "R1. Context setting: the two worst-case settings for PLL, 100 held-out pairs per paradigm")
    rows, diffs, verdicts = [], [], {}
    for start, end in R1_SETTINGS[model]:
        s = load_setting(model, start, end, d)
        label = f"{start} / {end}"
        if s is None:
            emit(f, f"{label}: runs not found, skipped")
            continue
        eq = s[s.group != "unequal"].reset_index(drop=True)
        base = d[d.pair.isin(eq.pair)].reset_index(drop=True)
        if not rows:
            rows.append(accuracy_rows(base, "eos / eos (primary), same pairs"))
            for k, (diff, c, _, pos) in compare(base, rng).items():
                diffs.append({"setting": "eos / eos (primary), same pairs", "PLL minus": NAMES[k], "diff (points)": round(diff, 2), "95% CI": c, "PLL ahead": pos})
        rows.append(accuracy_rows(eq, label))
        cmp = compare(eq, rng)
        for k, (diff, c, _, pos) in cmp.items():
            diffs.append({"setting": label, "PLL minus": NAMES[k], "diff (points)": round(diff, 2), "95% CI": c, "PLL ahead": pos})
        acc = rows[-1]
        best = max(SCORES, key=lambda x: acc[NAMES[x]])
        verdicts[label] = (best == "pll") and all(v[3] for v in cmp.values())
        m = eq.merge(base[["pair", "pll_good", "pll_bad", f"{MC}_good", f"{MC}_bad"]], on="pair", suffixes=("", "_base"))
        for x in ("pll", MC):
            fl = ((m[f"{x}_good"] > m[f"{x}_bad"]) != (m[f"{x}_good_base"] > m[f"{x}_bad_base"])).mean() * 100
            emit(f, f"{label}: {NAMES[x]} judgments that differ from the primary setting on the same pairs: {fl:.1f}%")
    if not rows:
        return
    t = pd.DataFrame(rows).set_index("setting").round(2)
    emit(f, "\nAccuracy (%), equal-length pairs. Score columns: paradigm mean (paradigms with at least "
            f"{MIN_PAIRS} pairs); 'short' / 'long': all pairs of the group.")
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "R1_accuracy.csv"))
    t = pd.DataFrame(diffs).set_index(["setting", "PLL minus"])
    emit(f, "\nPLL minus each score, paradigm mean, paired bootstrap within paradigms:")
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "R1_differences.csv"))
    for label, ok in verdicts.items():
        emit(f, f"pass mark for {label}: {'PASS' if ok else 'FAIL'}")


# ---------------------------------------------------------------------------------------- R2
def r2(f, d, out_dir, rng):
    section(f, "R2. Unequal-length pairs included (primary setting, all held-out pairs)")
    rows = []
    for label, x in (("all pairs", d), ("equal-length pairs", d[d.group != "unequal"]), ("unequal-length pairs only", d[d.group == "unequal"])):
        x = x.reset_index(drop=True)
        row = {"pairs": label, "n": len(x)}
        for s in SCORES:
            row[NAMES[s]] = round(correct(x, s).mean() * 100, 2)
        rows.append(row)
        for s in SCORES[1:]:
            diff, boot = paired_boot(x, "pll", s, rng, macro=False)
            rows[-1][f"PLL - {NAMES[s]}"] = f"{diff:+.2f} {ci(boot)}"
    t = pd.DataFrame(rows).set_index("pairs")
    emit(f, "Accuracy (%) over pairs, and PLL minus each score (points, 95% paired-bootstrap interval within paradigms):")
    emit(f, t.T)
    t.to_csv(os.path.join(out_dir, "R2_all_pairs.csv"))


# ---------------------------------------------------------------------------------------- R3
def span_direct(model):
    rows = []
    for fg in sorted(glob.glob(os.path.join(run(f"direct_{model}_test__start-eos__end-eos"), "tokens_good_n*.npz"))):
        n = int(re.search(r"_n(\d+)\.npz", fg).group(1))
        fb = fg.replace("tokens_good_", "tokens_bad_")
        if not os.path.exists(fb):
            continue
        G, B = np.load(fg), np.load(fb)
        common, gi, bi = np.intersect1d(G["pair"], B["pair"], return_indices=True)
        D = G["ids"][gi] != B["ids"][bi]
        k = D.sum(1)
        keep = k >= 1
        gi, bi, D, k, pairs = gi[keep], bi[keep], D[keep], k[keep], common[keep]
        first = D.argmax(1)
        before = np.arange(n)[None, :] < first[:, None]
        out = {"pair": pairs, "n": n, "k": k}
        for key, name in (("logp_pll", "pll"), ("logp_l2r", "l2r")):
            x = G[key][gi].astype(np.float64) - B[key][bi].astype(np.float64)
            out[f"{name}_D"], out[f"{name}_rest"] = (x * D).sum(1), (x * ~D).sum(1)
            out[f"{name}_pre"] = (x * before).sum(1)
        w = (n / G["mc_counts"][gi].astype(np.float64))[..., None]
        x = (w * (G["logp_mc"][gi].astype(np.float64) - B["logp_mc"][bi].astype(np.float64))).mean(1)
        out["elbo_D"], out["elbo_rest"] = (x * D).sum(1), (x * ~D).sum(1)
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def span_tables(model):
    rows = []
    for f in sorted(glob.glob(os.path.join(run(f"table_{model}_test__start-eos__end-eos"), "tables_n*.npz"))):
        n = int(re.search(r"_n(\d+)\.npz", f).group(1))
        z = np.load(f)
        D = z["ids_good"] != z["ids_bad"]
        keep = np.where(D.sum(1) >= 1)[0]
        D = D[keep]
        lg, lb = z["logp_good"][keep], z["logp_bad"][keep]           # (N, 2**n, n)
        bit = (1 << np.arange(n))
        dmask = (D * bit).sum(1)                                       # D as a bit pattern
        first, last = D.argmax(1), n - 1 - D[:, ::-1].argmax(1)
        full_m = (1 << n) - 1
        ctx = {"full": dmask,
               "left": dmask | (full_m & ~((1 << first) - 1)),        # D and everything from the first differing position on
               "right": dmask | ((1 << (last + 1)) - 1),              # D and everything up to the last differing position
               "none": np.full(len(keep), full_m)}
        r = np.arange(len(keep))
        out = {"pair": z["pair"][keep], "n": n, "k": D.sum(1)}
        for name, S in ctx.items():
            out[name] = ((lg[r, S] - lb[r, S]) * D).sum(1)
        # check: with D masked the inputs are equal, so the good sentence's log-probability of the
        # bad tokens (alt_good) must equal the bad sentence's own (logp_bad) at D
        ag = z["alt_good"][keep]
        out["check"] = np.abs((ag[r, dmask] - lb[r, dmask]) * D).max(1)
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def r3(f, model, d, out_dir):
    section(f, "R3. Critical span: equal-length pairs by number of differing positions k (primary setting)")
    s = span_direct(model).merge(d[["pair", "UID", "phenomenon"]], on="pair")
    s["kk"] = np.where(s.k >= 3, "3+", s.k.astype(str))
    s["group"] = np.where(s.n <= 8, "short", "long")
    rows = []
    for (grp, kk), x in s.groupby(["group", "kk"]):
        pll = (x.pll_D + x.pll_rest) > 0
        l2r = (x.l2r_D + x.l2r_rest) > 0
        el = (x.elbo_D + x.elbo_rest) > 0
        fl = pll != l2r
        rows.append({"group": grp, "k": kk, "pairs": len(x), "share of group %": len(x) / (s.group == grp).sum() * 100,
                     "PLL acc": pll.mean() * 100, "ELBO acc": el.mean() * 100, "l2r acc": l2r.mean() * 100,
                     "PLL vs l2r flips %": fl.mean() * 100,
                     "PLL: D part alone": (x.pll_D > 0).mean() * 100, "PLL follows D part": (pll == (x.pll_D > 0)).mean() * 100,
                     "ELBO: D part alone": (x.elbo_D > 0).mean() * 100, "l2r: D part alone": (x.l2r_D > 0).mean() * 100,
                     "PLL right among flips": pll[fl].mean() * 100})
    t = pd.DataFrame(rows).set_index(["group", "k"]).round(1)
    emit(f, "(a) Direct run. 'D part alone': accuracy of the terms at the differing positions alone. 'follows': judgment has the sign of the D part.")
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "R3a_span_direct.csv"))
    emit(f, f"check: left-to-right terms before the first differing position are zero (identical inputs) in {(s.l2r_pre == 0).mean() * 100:.1f}% of pairs")

    if not glob.glob(os.path.join(run(f"table_{model}_test__start-eos__end-eos"), "tables_n*.npz")):
        return
    tb = span_tables(model)
    tb["kk"] = np.where(tb.k >= 3, "3+", tb.k.astype(str))
    emit(f, f"\n(b) Tables (<= 8 tokens). Preference for the grammatical tokens at D, every position of D masked (identical inputs). "
            f"check, largest non-D difference with D masked: {tb.check.max():.2e}")
    t = tb.groupby("kk").apply(lambda x: pd.Series({"pairs": len(x), **{c: (x[c] > 0).mean() * 100 for c in ("full", "left", "right", "none")}})).round(1)
    t["pairs"] = t["pairs"].astype(int)
    t.columns = ["pairs", "whole sentence (only D masked)", "left of D only", "right of D only", "nothing visible"]
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "R3b_span_tables.csv"))
    ties = tb.groupby("kk").apply(lambda x: pd.Series({c: (x[c].abs() < 1e-6).mean() * 100 for c in ("full", "left", "right", "none")})).round(1)
    emit(f, "\nexact ties (preference 0, counted as wrong above), % of pairs:")
    emit(f, ties)


# ---------------------------------------------------------------------------------------- R4
def r4(f, d, out_dir, rng):
    section(f, "R4. Label noise: remove paradigms with low human agreement (BLiMP human validation)")
    h = pd.read_csv(HUMAN).rename(columns={"Condition": "UID", "total_mean": "human"})
    eq = d[d.group != "unequal"].reset_index(drop=True)
    missing = sorted(set(eq.UID) - set(h.UID))
    emit(f, f"paradigms with human agreement: {eq.UID.nunique() - len(missing)} of {eq.UID.nunique()}" + (f" (missing: {', '.join(missing)})" if missing else ""))
    eq = eq.merge(h[["UID", "human"]], on="UID", how="left")
    allw = ~np.column_stack([correct(eq, s) for s in SCORES]).any(1)
    emit(f, f"pairs wrong under all four scores (this model): {allw.mean() * 100:.1f}%. They add the same zero to every score's correct count, "
            f"so they do not enter any difference between scores.")
    rows = []
    for th in (0.0, 0.80, 0.85, 0.90):
        x = eq[eq.human >= th].reset_index(drop=True) if th else eq
        row = {"paradigms kept": f"human agreement >= {th:.2f}" if th else "all", "paradigms": x.UID.nunique(), "pairs": len(x)}
        for s in SCORES[1:]:
            diff, boot = paired_boot(x, "pll", s, rng, macro=True)
            row[f"PLL - {NAMES[s]}"] = f"{diff:+.2f} {ci(boot)}"
        rows.append(row)
    t = pd.DataFrame(rows).set_index("paradigms kept")
    emit(f, "PLL minus each score, paradigm mean, equal-length pairs (points, 95% interval):")
    emit(f, t)
    t.to_csv(os.path.join(out_dir, "R4_human_agreement.csv"))
    p = pd.DataFrame({"pll": correct(eq, "pll"), "elbo": correct(eq, MC), "UID": eq.UID, "human": eq.human}).groupby("UID").mean()
    p["gap"] = (p.pll - p.elbo) * 100
    emit(f, f"correlation over paradigms between human agreement and the PLL - ELBO gap: Spearman {p[['human', 'gap']].corr('spearman').iloc[0, 1]:+.2f}")
    low = p.sort_values("human").head(8)
    emit(f, "\nthe eight paradigms with the lowest human agreement:")
    emit(f, low.assign(pll=low.pll * 100, elbo=low.elbo * 100).round(2))


def main():
    model = sys.argv[1]
    parts = (sys.argv[2] if len(sys.argv) > 2 else "r1,r2,r3,r4").split(",")
    rng = np.random.default_rng(0)
    d = load(model, "test")
    out_dir = os.path.join(RESULTS_DIR, f"analysis_robust_{model}")
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    f = open(os.path.join(out_dir, "report.txt"), "w")
    emit(f, f"model: {model} | held-out pairs: {len(d)} | confidence-first in float32 | parts: {','.join(parts)}")
    if "r1" in parts:
        r1(f, model, d, out_dir, rng)
    if "r2" in parts:
        r2(f, d, out_dir, rng)
    if "r3" in parts:
        r3(f, model, d, out_dir)
    if "r4" in parts:
        r4(f, d, out_dir, rng)
    f.close()
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
