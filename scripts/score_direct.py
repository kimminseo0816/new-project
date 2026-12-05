"""Score BLiMP pairs of any length straight from a diffusion model (no conditional table).

  python scripts/score_direct.py llada --subset dev --start eos --end eos
  python scripts/score_direct.py dream --subset dev --start eos --end eos --dtype fp32 --scores conf

The conditional table (score_blimp.py table) needs 2**n model calls per sentence, so it stops
at 8 tokens. This script covers every length, and pairs whose two sentences differ in length.
Per sentence of n tokens it runs:
  pll        n calls   each token masked alone
  duel_l2r   n calls   revealed left to right
  duel_conf  n calls   revealed most-confident-first (the order depends on the model)
  elbo_mc    K calls   Monte Carlo ELBO: mask count uniform on 1..n, then uniform positions
There is no exact ELBO here. The mean of all K samples (default 512) stands in for it, and
the K samples are cut into disjoint chunks to give independent "seeds" at K = 32 and 128.

Masks are drawn from a generator seeded by (seed, pair number, n), so the two sentences of an
equal-length pair share their masks, and unequal-length pairs get independent masks.

Output goes to results/runs/<run name>/:
  meta.json, pairs.csv, summary.json   as in score_blimp.py
  tokens_<good|bad>_n<k>.npz           per-token log-probabilities, orders, masks, samples
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import scoring
import table as tb
from common import DIFFUSION, MODELS, get_logits, load_blimp, load_model, load_tokenizer
from score_blimp import PROMPT_TEXT, apply_subset, buckets, finish_run, resolve_prefix, seed_flip_rate, start_run, subsample, tokenize

ALL_SCORES = ("pll", "l2r", "conf", "mc")
EXTRA_SCORES = ("orders",)          # only when asked for with --scores
MC_CHUNKS = (32, 128)


def pair_orders(n, R, seed, pair):
    """R random unmasking orders (R, n) for one sentence: order[r, t] is the position revealed at step t.
    Same (seed, pair, n) -> same orders, so equal-length pairs share them (as pair_masks does for masks)."""
    rng = np.random.default_rng([seed, int(pair), n, 1])
    return np.stack([rng.permutation(n) for _ in range(R)]).astype(np.int16)


def order_patterns(orders):
    """(..., R, n) orders -> (..., R*n, n) masks. Row r*n + i scores position i under order r:
    masked are the positions revealed at the same step as i or later."""
    rank = np.argsort(orders, -1)                                    # rank[..., r, pos] = step
    pat = rank[..., :, None, :] >= rank[..., :, :, None]             # [..., r, i, j]
    return pat.reshape(*orders.shape[:-2], orders.shape[-2] * orders.shape[-1], orders.shape[-1])


def order_scores(logits_fn, ids, pairs, mask_id, R, seed, chunk=256, **kw):
    """Exact log-likelihood under R random orders per sentence: (N, R) totals, (N, R, n) per-token
    log-probabilities by position, and the orders (N, R, n)."""
    N, n = ids.shape
    orders = np.stack([pair_orders(n, R, seed, p) for p in pairs])
    tok = np.zeros((N, R, n), np.float32)
    d = np.arange(n)
    for s in range(0, N, chunk):
        r = scoring.score_patterns(logits_fn, ids[s:s + chunk], order_patterns(orders[s:s + chunk]), mask_id, **kw)["logp"]
        tok[s:s + chunk] = r.reshape(len(r), R, n, n)[:, :, d, d]
    return tok.astype(np.float64).sum(-1), tok, orders


def pair_masks(n, K, seed, pair):
    """K mask patterns for one sentence, as bool (K, n) and the mask counts (K,).
    Same (seed, pair, n) -> same masks, which is how equal-length pairs share them."""
    rng = np.random.default_rng([seed, int(pair), n])
    patterns, l = tb.sample_masks(n, K, rng)
    return ((patterns[:, None] >> np.arange(n)) & 1).astype(bool), l


def diag_score(logits_fn, ids, pattern, mask_id, **kw):
    """Row i of `pattern` (n, n) is the mask used to score token i. Returns logp (N, n)."""
    n = ids.shape[1]
    d = np.arange(n)
    return scoring.score_patterns(logits_fn, ids, pattern, mask_id, **kw)["logp"][:, d, d]


def confidence_first(logits_fn, ids, mask_id, **kw):
    """Reveal the masked position where the model is most confident, one per step.
    Returns (logp, order), both (N, n): logp[k, t] is the log-probability of the token
    revealed at step t, order[k, t] its position. Ties go to the leftmost position,
    as in table.duel_confidence."""
    N, n = ids.shape
    masked = np.ones((N, n), dtype=bool)
    logp, order = np.zeros((N, n), np.float32), np.zeros((N, n), np.int16)
    rows = np.arange(N)
    for t in range(n):
        res = scoring.score_patterns(logits_fn, ids, masked[:, None, :], mask_id, **kw)
        conf = np.where(masked, res["conf"][:, 0], -np.inf)
        i = conf.argmax(1)
        logp[:, t], order[:, t] = res["logp"][rows, 0, i], i
        masked[rows, i] = False
    return logp, order


def mc_samples(logits_fn, ids, pairs, mask_id, K, seed, chunk=1024, **kw):
    """Monte Carlo ELBO samples (N, K): (n / l) * sum of log p over the masked positions.
    Also returns the per-token log-probabilities (N, K, n), the masks (N, K, n) and l (N, K)."""
    N, n = ids.shape
    samples = np.zeros((N, K), np.float64)
    tok_logp = np.zeros((N, K, n), np.float32)
    masks, counts = np.zeros((N, K, n), dtype=bool), np.zeros((N, K), np.int16)
    for k, p in enumerate(pairs):
        masks[k], counts[k] = pair_masks(n, K, seed, p)
    for s in range(0, N, chunk):
        r = scoring.score_patterns(logits_fn, ids[s:s + chunk], masks[s:s + chunk], mask_id, **kw)["logp"]
        tok_logp[s:s + chunk] = r
        samples[s:s + chunk] = (n / counts[s:s + chunk]) * r.astype(np.float64).sum(-1)
    return samples, tok_logp, masks, counts


def length_group(df, short=8):
    equal = df.len_good == df.len_bad
    return np.where(~equal, "unequal length", np.where(df.len_good <= short, f"equal, <= {short} tokens", f"equal, > {short} tokens"))


def summarise(df, names, mc_seeds):
    """Accuracy and flip rates, overall and by length group."""
    out = {}
    df = df.assign(group=length_group(df))
    for label, d in [("all", df)] + sorted(df.groupby("group"), key=lambda x: x[0]):
        correct = {s: (d[f"{s}_good"] > d[f"{s}_bad"]).values for s in names}
        part = {"pairs": len(d),
                "accuracy": {s: round(float(c.mean()) * 100, 2) for s, c in correct.items()},
                "ties": {s: int((d[f"{s}_good"] == d[f"{s}_bad"]).sum()) for s in names},
                "flip_rate_between_scores": {f"{a} vs {b}": round(float((correct[a] != correct[b]).mean()) * 100, 2)
                                             for i, a in enumerate(names) for b in names[i + 1:]}}
        if mc_seeds:
            idx = d.index.values
            part["seed_flip_rate_mc_elbo"] = {f"K={K}": round(seed_flip_rate(c[idx]) * 100, 2) for K, c in mc_seeds.items()}
        out[label] = part
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(DIFFUSION))
    ap.add_argument("--scores", default=",".join(ALL_SCORES), help="comma-separated subset of: " + ", ".join(ALL_SCORES + EXTRA_SCORES))
    ap.add_argument("--orders", type=int, default=32, help="random unmasking orders per sentence (score 'orders')")
    ap.add_argument("--subset", choices=["all", "dev", "test"], default="dev")
    ap.add_argument("--per-paradigm", type=int, default=0, help="score only this many pairs per paradigm (seeded)")
    ap.add_argument("--start", default="eos", help="what precedes the sentence (see score_blimp.py)")
    ap.add_argument("--end", default="eos", help="what follows the sentence; never masked or scored")
    ap.add_argument("--mc-k", type=int, default=512, help="Monte Carlo ELBO samples per sentence")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    args.method = "direct"
    want = args.scores.split(",")
    if set(want) - set(ALL_SCORES + EXTRA_SCORES):
        raise SystemExit(f"--scores takes: {ALL_SCORES + EXTRA_SCORES}")

    df = subsample(apply_subset(load_blimp(), args.subset), args.per_paradigm, args.seed)
    tok = load_tokenizer(args.model)
    t0 = time.time()
    gpu = torch.cuda.is_available()
    model = load_model(args.model, device="cuda" if gpu else "cpu", dtype=args.dtype)
    print(f"loaded {args.model} in {time.time() - t0:.0f} s on {torch.cuda.get_device_name(0) if gpu else 'CPU'}")

    mask_id = model.config.mask_token_id
    logits_fn = lambda x: get_logits(args.model, model, x)
    enc = tokenize(tok, df)
    prefix, suffix = (resolve_prefix(s, tok, model.config, PROMPT_TEXT) for s in (args.start, args.end))
    if not prefix and args.model == "dream":
        raise SystemExit("Dream needs a start token (its logits are shifted by one position)")
    out = start_run(args, {"tag": f"start-{args.start}__end-{args.end}", "prefix_ids": prefix, "suffix_ids": suffix,
                           "prefix_text": tok.decode(prefix), "suffix_text": tok.decode(suffix),
                           "mask_token_id": mask_id, "pairs": len(df), "scores": want})
    kw = {"prefix": prefix, "suffix": suffix, "batch_size": args.batch_size}

    cols = {}
    mc_all = {w: np.zeros((len(df), args.mc_k)) for w in ("good", "bad")}
    ord_all = {w: np.zeros((len(df), args.orders)) for w in ("good", "bad")}
    t0, calls = time.time(), 0
    for w in ("good", "bad"):
        for n, rows in buckets(df[f"len_{w}"]).items():
            ids = np.array([enc[w]["input_ids"][r] for r in rows])
            pairs = df["pair"].values[rows]
            save = {"pair": pairs, "ids": ids}

            def put(name, values):
                cols.setdefault(f"{name}_{w}", np.full(len(df), np.nan))[rows] = values

            if "pll" in want:
                save["logp_pll"] = diag_score(logits_fn, ids, np.eye(n, dtype=bool), mask_id, **kw)
                put("pll", save["logp_pll"].astype(np.float64).sum(1))
            if "l2r" in want:
                save["logp_l2r"] = diag_score(logits_fn, ids, np.triu(np.ones((n, n), dtype=bool)), mask_id, **kw)
                put("duel_l2r", save["logp_l2r"].astype(np.float64).sum(1))
            if "conf" in want:
                save["logp_conf"], save["conf_order"] = confidence_first(logits_fn, ids, mask_id, **kw)
                put("duel_conf", save["logp_conf"].astype(np.float64).sum(1))
                put("conf_is_l2r", (save["conf_order"] == np.arange(n)).all(1))
            if "mc" in want:
                samples, save["logp_mc"], save["mc_masks"], save["mc_counts"] = mc_samples(
                    logits_fn, ids, pairs, mask_id, args.mc_k, args.seed, **kw)
                save["mc_samples"] = samples.astype(np.float32)
                mc_all[w][rows] = samples
                put(f"elbo_mc{args.mc_k}", samples.mean(1))
                put(f"elbo_mc{args.mc_k}_se", samples.std(1, ddof=1) / np.sqrt(args.mc_k))
                for K in MC_CHUNKS:
                    if K < args.mc_k:
                        put(f"elbo_mc{K}_seed0", samples[:, :K].mean(1))
            if "orders" in want:
                totals, save["logp_orders"], save["orders"] = order_scores(logits_fn, ids, pairs, mask_id, args.orders, args.seed, **kw)
                save["order_totals"] = totals.astype(np.float32)
                ord_all[w][rows] = totals
                put("order_mean", totals.mean(1))
            np.savez_compressed(os.path.join(out, f"tokens_{w}_n{n}.npz"), **save)
            calls += len(rows) * (n * sum(s in want for s in ("pll", "l2r", "conf")) + args.mc_k * ("mc" in want)
                                  + args.orders * n * ("orders" in want))
            print(f"  {w} n={n}: {len(rows)} sentences done ({time.time() - t0:.0f} s)", flush=True)

    for name, v in cols.items():
        df[name] = v
    names = [s for s in ("pll", "duel_l2r", "duel_conf", f"elbo_mc{args.mc_k}", "order_mean") if f"{s}_good" in df]
    if "orders" in want:
        # share of the sampled orders under which the grammatical sentence wins (meaningful for equal-length pairs,
        # whose two sentences share their orders)
        df["orders_won"] = (ord_all["good"] > ord_all["bad"]).mean(1)
    mc_seeds = {}
    if "mc" in want:
        # paired standard error of the margin, where the two sentences share their masks
        equal = (df.len_good == df.len_bad).values
        diff = mc_all["good"] - mc_all["bad"]
        df[f"elbo_mc{args.mc_k}_margin_se"] = np.where(equal, diff.std(1, ddof=1) / np.sqrt(args.mc_k),
                                                       np.hypot(df[f"elbo_mc{args.mc_k}_se_good"], df[f"elbo_mc{args.mc_k}_se_bad"]))
        for K in MC_CHUNKS:
            if K < args.mc_k:
                s = args.mc_k // K
                est = {w: mc_all[w][:, :s * K].reshape(len(df), s, K).mean(2) for w in mc_all}
                mc_seeds[K] = est["good"] > est["bad"]
    summary = {"pairs": len(df), "model_calls": int(calls), "seconds": round(time.time() - t0),
               "by_length_group": summarise(df, names, mc_seeds)}
    if "conf" in want:
        summary["confidence_first_is_left_to_right"] = round(float(df[["conf_is_l2r_good", "conf_is_l2r_bad"]].values.mean()), 4)
    print(json.dumps(summary, indent=2))
    finish_run(out, df, summary)
    if gpu:
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
