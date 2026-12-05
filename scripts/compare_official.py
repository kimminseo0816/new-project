"""Check our LLaDA ELBO against the authors' own estimator.

Usage (GPU):  python scripts/compare_official.py [--sentences 100] [--repeats 16]

For sentences whose conditional table is already saved, this runs the official
get_log_likelihood() from third_party/llada_official (unmodified) several times and compares:

  official mean   vs   our exact ELBO                       (should differ by the sampler's bias)
  official mean   vs   our prediction of what it converges to  (should agree within Monte Carlo error)
  official spread vs   the spread our copy of its sampler gives from the table

The prefix (start token) is passed to the official function as the visible prompt, so only
settings without an end token can be compared: the official script masks everything after the prompt.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
import torch

import table as tb
from common import RESULTS_DIR, ROOT, load_model

OFFICIAL = os.path.join(ROOT, "third_party", "llada_official", "get_log_likelihood.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["startopts_llada_dev__start-eos__end-none", "startopts_llada_dev__start-bos__end-none"])
    ap.add_argument("--sentences", type=int, default=100, help="sentences per run, spread over the lengths")
    ap.add_argument("--repeats", type=int, default=16, help="official estimates per sentence (each uses 128 samples)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("llada_official", OFFICIAL)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    model = load_model("llada")  # BF16, as in the official script and in the saved tables
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    report = {}
    for run in args.runs:
        d = os.path.join(RESULTS_DIR, "runs", run)
        meta = json.load(open(os.path.join(d, "meta.json")))
        if meta["suffix_ids"]:
            raise SystemExit(f"{run} has an end token; the official script cannot score that setting")
        prompt = torch.tensor(meta["prefix_ids"], dtype=torch.long, device="cuda")
        files = sorted(glob.glob(os.path.join(d, "tables_n*.npz")))
        per_len = max(1, args.sentences // len(files))
        rows, counts = [], {}
        for f in files:
            z = np.load(f)
            ids, T = z["ids_good"], z["logp_good"]
            n = ids.shape[1]
            pick = rng.choice(len(ids), size=min(per_len, len(ids)), replace=False)
            probs = tb.stratified_count_probs(n)
            for k in pick:
                answer = torch.tensor(ids[k], dtype=torch.long, device="cuda")
                est = np.array([official.get_log_likelihood(model, prompt, answer, mc_num=128, batch_size=16,
                                                            mask_id=meta["mask_token_id"]) for _ in range(args.repeats)])
                pat, l = tb.sample_masks_stratified(n, 128 * 400, rng)
                sim = tb.mc_elbo(T[k], pat, l).reshape(400, 128).mean(1)
                rows.append({"n": n, "official_mean": est.mean(), "official_se": est.std(ddof=1) / np.sqrt(len(est)),
                             "official_sd": est.std(ddof=1), "exact_elbo": float(tb.exact_elbo(T[k])),
                             "predicted_limit": float(tb.expected_mc_elbo(T[k], probs)), "predicted_sd": float(sim.std())})
            # mask counts the official sampler really draws, to check the count distribution we derived
            batch = torch.zeros(16, len(prompt) + n, dtype=torch.long, device="cuda")
            pidx = torch.arange(len(prompt) + n, device="cuda") < len(prompt)
            c = np.zeros(n + 1)
            for _ in range(2000):
                noisy, _p = official.forward_process(batch, pidx, meta["mask_token_id"])
                c += np.bincount((noisy == meta["mask_token_id"]).sum(1).cpu().numpy(), minlength=n + 1)
            counts[n] = {"official": np.round(c[1:] / c.sum() * n, 3).tolist(), "derived": np.round(probs * n, 3).tolist()}

        r = {k: np.array([x[k] for x in rows]) for k in rows[0]}
        z_exact = (r["official_mean"] - r["exact_elbo"]) / r["official_se"]
        z_pred = (r["official_mean"] - r["predicted_limit"]) / r["official_se"]
        print(f"\n===== {run}  (prefix {meta['prefix_text']!r}, {len(rows)} sentences, {args.repeats} x 128 samples each)")
        print("mask-count distribution x n, official code vs our derivation:")
        for n, v in counts.items():
            print(f"  n={n}: official {v['official']}\n       derived  {v['derived']}")
        print(f"{'n':>3} {'sent':>5} {'official - exact ELBO':>22} {'official - predicted limit':>27} {'mean |z| vs predicted':>22} {'SD official / SD predicted':>27}")
        for n in sorted(set(r["n"])):
            m = r["n"] == n
            print(f"{n:>3} {m.sum():>5} {np.mean(r['official_mean'][m] - r['exact_elbo'][m]):>22.3f} "
                  f"{np.mean(r['official_mean'][m] - r['predicted_limit'][m]):>27.3f} {np.mean(np.abs(z_pred[m])):>22.2f} "
                  f"{np.mean(r['official_sd'][m]) / np.mean(r['predicted_sd'][m]):>27.2f}")
        summary = {"sentences": len(rows),
                   "z_vs_predicted_limit": {"mean": float(z_pred.mean()), "sd": float(z_pred.std()), "share_abs_gt_2": float((np.abs(z_pred) > 2).mean())},
                   "z_vs_exact_elbo": {"mean": float(z_exact.mean()), "sd": float(z_exact.std()), "share_abs_gt_2": float((np.abs(z_exact) > 2).mean())},
                   "mean_abs_diff_vs_predicted_limit": float(np.abs(r["official_mean"] - r["predicted_limit"]).mean()),
                   "mean_abs_diff_vs_exact_elbo": float(np.abs(r["official_mean"] - r["exact_elbo"]).mean()),
                   "mask_counts": counts}
        print("z-scores (official mean minus target, in standard errors; a correct target gives mean 0, SD 1, about 5% beyond 2):")
        print("  against our predicted limit:", {k: round(v, 3) for k, v in summary["z_vs_predicted_limit"].items()})
        print("  against our exact ELBO:     ", {k: round(v, 3) for k, v in summary["z_vs_exact_elbo"].items()})
        report[run] = summary
    out = os.path.join(RESULTS_DIR, "compare_official_llada.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
