"""Score BLiMP pairs with one model and save everything later analysis needs.

  python scripts/score_blimp.py ar gpt2m --append-eos     left-to-right (gpt2, gpt2m, qwen)
  python scripts/score_blimp.py pll roberta               PLL original and word-l2r (roberta)
  python scripts/score_blimp.py table llada --max-len 8 --sample 300 --start none,tokenizer_bos
                                                          conditional table (llada, dream)

Output goes to results/runs/<run name>/:
  meta.json       model, precision, batch size, seed, start token, code commit
  pairs.csv       one row per pair: every score for the good and the bad sentence
  tokens_n<k>.npz per-token log-probabilities (and the tables) for sentences of k tokens
  summary.json    accuracies and checks, also printed
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch

import scoring
import table as tb
from common import (CAUSAL, DEFAULT_DTYPE, DIFFUSION, MODELS, RESULTS_DIR, ROOT, get_logits, load_blimp,
                    load_model, load_tokenizer, start_token_candidates)
from published import CATEGORIES, MERGE, PUBLISHED


def git_state():
    def run(*cmd):
        return subprocess.run(["git", "-C", ROOT, *cmd], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain", "--untracked-files=no"))}


PROMPT_TEXT = "Here is a sentence:\n"  # an arbitrary neutral prompt; change with --prompt-text


def resolve_prefix(spec, tok, config, prompt_text=PROMPT_TEXT):
    """Token ids to put in front of every sentence. Parts are joined with '+', for example
    'bos+prompt'. Parts: none, auto (first start-token candidate), bos (the tokenizer's),
    config_bos, eos, prompt (the tokens of prompt_text), or a token id."""
    ids = []
    for part in spec.split("+"):
        part = {"tokenizer_bos": "bos", "tokenizer_eos": "eos"}.get(part, part)
        if part == "none":
            continue
        elif part == "auto":
            ids.append(start_token_candidates(tok, config)[0][1])
        elif part == "prompt":
            ids += tok(prompt_text, add_special_tokens=False)["input_ids"]
        elif part.isdigit():
            ids.append(int(part))
        else:
            tid = {"bos": tok.bos_token_id, "eos": tok.eos_token_id,
                   "config_bos": getattr(config, "bos_token_id", None)}.get(part, "unknown")
            if tid == "unknown" or tid is None:
                raise SystemExit(f"start part {part!r} is not available for this model")
            ids.append(int(tid))
    return ids


def resolve_start(spec, tok, config):
    ids = resolve_prefix(spec, tok, config)
    if len(ids) > 1:
        raise SystemExit("this method takes a single start token")
    return ids[0] if ids else None


def apply_subset(df, subset):
    """dev = the pairs in data/splits/dev_pairs.csv, test = all the others."""
    df = df.reset_index(drop=True)
    df["pair"] = df.index  # position in the full 67,000-pair table, whatever the subset
    if subset == "all":
        return df
    dev = pd.read_csv(os.path.join(ROOT, "data", "splits", "dev_pairs.csv"))
    key = pd.MultiIndex.from_frame(df[["UID", "pair_id"]])
    in_dev = key.isin(pd.MultiIndex.from_frame(dev[["UID", "pair_id"]]))
    return df[in_dev if subset == "dev" else ~in_dev].reset_index(drop=True)


def subsample(df, per_paradigm, seed):
    df = df.reset_index(drop=True)
    if "pair" not in df:
        df["pair"] = df.index
    if per_paradigm:
        df = df.groupby("UID", group_keys=False).sample(n=per_paradigm, random_state=seed).sort_values("pair")
    return df.reset_index(drop=True)


def tokenize(tok, df):
    enc = {w: tok(list(df[f"sentence_{w}"]), add_special_tokens=False) for w in ("good", "bad")}
    for w in enc:
        df[f"len_{w}"] = [len(x) for x in enc[w]["input_ids"]]
    return enc


def buckets(lengths):
    """{token length: row numbers}, so that a batch never needs padding."""
    lengths = np.asarray(lengths)
    return {int(n): np.flatnonzero(lengths == n) for n in sorted(set(lengths.tolist()))}


def accuracy_report(df, score_names, model):
    """Per-paradigm, per-category and overall accuracy (%), next to published numbers if any."""
    rep = {}
    for s in score_names:
        correct = df[f"{s}_good"] > df[f"{s}_bad"]
        by_uid = correct.groupby(df["UID"]).mean() * 100
        cat = df.drop_duplicates("UID").set_index("UID")["linguistics_term"].replace(MERGE)
        by_cat = by_uid.groupby(cat).mean()
        rep[s] = {"overall": round(float(by_uid.mean()), 2),
                  "ties": int((df[f"{s}_good"] == df[f"{s}_bad"]).sum()),
                  "by_category": {c: round(float(v), 1) for c, v in by_cat.items()},
                  "by_paradigm": {u: round(float(v), 1) for u, v in by_uid.items()}}
        pub = PUBLISHED.get((model, s))
        print(f"\n== {s}: overall {rep[s]['overall']:.2f}%  (ties: {rep[s]['ties']})")
        if pub:
            rep[s]["published"] = pub
            print(f"   published: {pub['overall']}%  [{pub['source']}]")
            print(f"   {'category':28s} ours  published  diff")
            for c in CATEGORIES:
                ours = rep[s]["by_category"].get(c, float("nan"))
                print(f"   {c:28s} {ours:5.1f}  {pub['categories'][c]:5.1f}  {ours - pub['categories'][c]:+5.1f}")
    return rep


def start_run(args, extra):
    name = args.run_name or f"{args.method}_{args.model}"
    if extra.get("tag"):
        name += "__" + extra.pop("tag")
    out = os.path.join(RESULTS_DIR, "runs", name)
    os.makedirs(out, exist_ok=True)
    meta = {"run": name, "method": args.method, "model": args.model, "repo": MODELS[args.model],
            "dtype": args.dtype or DEFAULT_DTYPE[args.model], "batch_size": args.batch_size, "seed": args.seed,
            "args": vars(args), "git": git_state(), "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **extra}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n##### run: {name}\n" + json.dumps({k: meta[k] for k in ("repo", "dtype", "batch_size", "gpu", "git") + tuple(extra)}))
    return out


def finish_run(out, df, summary):
    df.to_csv(os.path.join(out, "pairs.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved: {out}")


# ---------------------------------------------------------------- left-to-right models
def run_ar(args, df, tok, model):
    start = resolve_start(args.start, tok, model.config)
    if start is None:
        raise SystemExit("a causal model needs a start token to score the first sentence token")
    enc = tokenize(tok, df)
    out = start_run(args, {"start_token_id": start, "start_token": tok.decode([start]), "append_eos": args.append_eos})
    logits_fn = lambda x: get_logits(args.model, model, x)
    for w in ("good", "bad"):
        score = np.zeros(len(df))
        for n, rows in buckets(df[f"len_{w}"]).items():
            ids = np.array([enc[w]["input_ids"][r] for r in rows])
            if args.append_eos:  # the end token is scored too, as in Salazar et al.'s GPT-2 setup
                ids = np.concatenate([ids, np.full((len(ids), 1), tok.eos_token_id)], 1)
            logp = scoring.causal_token_logp(logits_fn, ids, start, args.batch_size)
            score[rows] = logp.astype(np.float64).sum(1)
            np.savez_compressed(os.path.join(out, f"tokens_{w}_n{n}.npz"), pair=df["pair"].values[rows], ids=ids, logp=logp)
        df[f"ar_{w}"] = score
    finish_run(out, df, {"accuracy": accuracy_report(df, ["ar"], args.model)})


# ---------------------------------------------------------------- masked LM (validation only)
def run_pll(args, df, tok, model):
    enc = tokenize(tok, df)
    out = start_run(args, {"prefix": [tok.cls_token_id], "suffix": [tok.sep_token_id]})
    logits_fn = lambda x: model(x).logits
    variants = ("original", "word_l2r")
    for w in ("good", "bad"):
        score = {v: np.zeros(len(df)) for v in variants}
        for n, rows in buckets(df[f"len_{w}"]).items():
            ids = np.array([enc[w]["input_ids"][r] for r in rows])
            words = np.array([enc[w].word_ids(int(r)) for r in rows])
            save = {"pair": df["pair"].values[rows], "ids": ids, "word_ids": words}
            for v in variants:
                res = scoring.score_patterns(logits_fn, ids, scoring.pll_patterns(words, v), tok.mask_token_id,
                                             prefix=[tok.cls_token_id], suffix=[tok.sep_token_id],
                                             batch_size=args.batch_size)["logp"]
                logp = res[:, np.arange(n), np.arange(n)]
                score[v][rows] = logp.astype(np.float64).sum(1)
                save[f"logp_{v}"] = logp
            np.savez_compressed(os.path.join(out, f"tokens_{w}_n{n}.npz"), **save)
        for v in variants:
            df[f"pll_{v}_{w}"] = score[v]
    finish_run(out, df, {"accuracy": accuracy_report(df, [f"pll_{v}" for v in variants], args.model)})


# ---------------------------------------------------------------- conditional table (diffusion)
def seed_flip_rate(correct):
    """correct: bool (pairs, seeds). Chance that two different seeds disagree on a pair."""
    s = correct.shape[1]
    c = correct.sum(1)
    return float((2 * c * (s - c) / (s * (s - 1))).mean())


def run_table(args, df_all, tok, model):
    mask_id = model.config.mask_token_id
    logits_fn = lambda x: get_logits(args.model, model, x)
    tokenize(tok, df_all)
    ok = (df_all.len_good == df_all.len_bad) & (df_all.len_good <= args.max_len) & (df_all.len_good >= 2)
    print(f"eligible pairs (equal length, 2..{args.max_len} tokens): {int(ok.sum())} of {len(df_all)}")
    df_all = df_all[ok]
    if args.sample and args.sample < len(df_all):
        df_all = df_all.sample(n=args.sample, random_state=args.seed).sort_values("pair")
    df_all = df_all.reset_index(drop=True)

    for spec, end in [(a, b) for a in args.start.split(",") for b in args.end.split(",")]:
        df = df_all.copy()
        enc = tokenize(tok, df)
        prefix = resolve_prefix(spec, tok, model.config, args.prompt_text)
        suffix = resolve_prefix(end, tok, model.config, args.prompt_text)
        if not prefix and args.model == "dream":
            raise SystemExit("Dream needs a start token (its logits are shifted by one position)")
        out = start_run(args, {"tag": f"start-{spec}__end-{end}", "prefix_ids": prefix, "suffix_ids": suffix,
                               "prefix_text": tok.decode(prefix), "suffix_text": tok.decode(suffix),
                               "mask_token_id": mask_id, "pairs": len(df)})
        ctx = {"prefix": prefix, "suffix": suffix}
        sym = []
        rng = np.random.default_rng(args.seed)
        cols, mc_correct, t0, rows_run = {}, {K: [] for K in args.mc_k}, time.time(), 0
        numeric = {"pll_max_abs_diff": 0.0, "l2r_max_abs_diff": 0.0, "pll_judgment_flips": 0, "l2r_judgment_flips": 0}

        def put(name, rows, values):
            cols.setdefault(name, np.full(len(df), np.nan))[rows] = values

        for n, rows in buckets(df.len_good).items():
            ids = {w: np.array([enc[w]["input_ids"][r] for r in rows]) for w in ("good", "bad")}
            T, direct = {}, {}
            for w, other in (("good", "bad"), ("bad", "good")):
                T[w] = scoring.build_tables(logits_fn, ids[w], mask_id, alt=ids[other], batch_size=args.batch_size, **ctx)
                full = T[w]["conf"][:, 2 ** n - 1]
                sym += list(full.max(1) - full.min(1))
                rows_run += len(rows) * (2 ** n - 1)
                # The same two scores again, straight from the model in differently sized batches.
                d = np.arange(n)
                for name, pat in (("pll", np.eye(n, dtype=bool)), ("l2r", np.triu(np.ones((n, n), dtype=bool)))):
                    r = scoring.score_patterns(logits_fn, ids[w], pat, mask_id,
                                               batch_size=max(1, args.batch_size // 3 + 1), **ctx)["logp"]
                    direct[name, w] = r[:, d, d].astype(np.float64).sum(1)
            np.savez_compressed(os.path.join(out, f"tables_n{n}.npz"), pair=df["pair"].values[rows],
                                **{f"ids_{w}": ids[w] for w in T},
                                **{f"{k}_{w}": T[w][k] for w in T for k in T[w]})
            sc = {}
            for w in T:
                L = T[w]["logp"]
                sc["pll", w], sc["duel_l2r", w], sc["elbo_exact", w] = tb.pll(L), tb.duel_l2r(L), tb.exact_elbo(L)
                conf = [tb.duel_confidence(L[k], T[w]["conf"][k]) for k in range(len(rows))]
                sc["duel_conf", w] = np.array([c[0] for c in conf])
                put(f"conf_order_{w}", rows, [int("".join(map(str, c[1]))) for c in conf])
            for (name, w), v in sc.items():
                put(f"{name}_{w}", rows, v)
            for name, tname in (("pll", "pll"), ("l2r", "duel_l2r")):
                diff = max(np.abs(direct[name, w] - sc[tname, w]).max() for w in T)
                numeric[f"{name}_max_abs_diff"] = max(numeric[f"{name}_max_abs_diff"], float(diff))
                numeric[f"{name}_judgment_flips"] += int(((direct[name, "good"] > direct[name, "bad"])
                                                         != (sc[tname, "good"] > sc[tname, "bad"])).sum())
            # every unmasking order
            wins, spread = np.zeros(len(rows)), {w: np.zeros(len(rows)) for w in T}
            for a in range(0, len(rows), 32):
                o = {w: tb.all_order_scores(T[w]["logp"][a:a + 32]) for w in T}
                wins[a:a + 32] = (o["good"] > o["bad"]).mean(1)
                for w in T:
                    spread[w][a:a + 32] = o[w].std(1)
                    assert np.allclose(o[w].mean(1), sc["elbo_exact", w][a:a + 32], atol=1e-3)
            put("share_orders_good_wins", rows, wins)
            for w in T:
                put(f"order_std_{w}", rows, spread[w])
            # Monte Carlo ELBO read from the table: both sentences of a pair share the masks
            P = len(rows)
            for K in args.mc_k:
                est = {w: np.zeros((P, args.mc_seeds)) for w in T}
                for s in range(args.mc_seeds):
                    pat, l = tb.sample_masks(n, P * K, rng)
                    pat, l = pat.reshape(P, K), l.reshape(P, K)
                    for w in T:
                        est[w][:, s] = ((n / l) * T[w]["logp"][np.arange(P)[:, None], pat].astype(np.float64).sum(-1)).mean(1)
                mc_correct[K].append((rows, est["good"] > est["bad"]))
                for w in T:
                    put(f"elbo_mc{K}_seed0_{w}", rows, est[w][:, 0])
            print(f"  n={n}: {P} pairs done ({time.time() - t0:.0f} s)", flush=True)

        for name, v in cols.items():
            df[name] = v
        names = ["pll", "duel_l2r", "duel_conf", "elbo_exact"] + [f"elbo_mc{K}_seed0" for K in args.mc_k]
        correct = {s: (df[f"{s}_good"] > df[f"{s}_bad"]).values for s in names}
        summary = {"pairs": len(df), "table_rows_run": rows_run, "seconds": round(time.time() - t0),
                   "accuracy_on_sample": {s: round(float(c.mean()) * 100, 1) for s, c in correct.items()},
                   "ties": {s: int((df[f"{s}_good"] == df[f"{s}_bad"]).sum()) for s in names},
                   "flip_rate_between_scores": {f"{a} vs {b}": round(float((correct[a] != correct[b]).mean()) * 100, 2)
                                                for i, a in enumerate(names[:4]) for b in names[i + 1:4]},
                   "seed_flip_rate_mc_elbo": {}, "mc_vs_exact_flip_rate": {},
                   "numeric_check_direct_vs_table": numeric,
                   # all tokens masked: how far apart are the confidences at different positions? ~0 = no position information
                   "all_masked_confidence_range_nats": {"median": float(np.median(sym)), "max": float(np.max(sym))},
                   "confidence_first_is_left_to_right": round(float(np.mean(
                       [df[f"conf_order_{w}"] == df.len_good.map(lambda n: int("".join(map(str, range(n))))) for w in ("good", "bad")])), 4),
                   "share_orders_good_wins": {"mean": round(float(df.share_orders_good_wins.mean()), 4),
                                              "pairs_all_orders_agree": round(float(df.share_orders_good_wins.isin([0, 1]).mean()), 4)},
                   "order_std_nats": {"median": round(float(df[["order_std_good", "order_std_bad"]].stack().median()), 3),
                                      "p90": round(float(df[["order_std_good", "order_std_bad"]].stack().quantile(.9)), 3)}}
        for K in args.mc_k:
            c = np.zeros((len(df), args.mc_seeds), dtype=bool)
            for rows, v in mc_correct[K]:
                c[rows] = v
            summary["seed_flip_rate_mc_elbo"][f"K={K}"] = round(seed_flip_rate(c) * 100, 2)
            summary["mc_vs_exact_flip_rate"][f"K={K}"] = round(float((c != correct["elbo_exact"][:, None]).mean()) * 100, 2)
        print(json.dumps(summary, indent=2))
        finish_run(out, df, summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["ar", "pll", "table"])
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--per-paradigm", type=int, default=0, help="score only this many pairs per paradigm (seeded)")
    ap.add_argument("--sample", type=int, default=0, help="table: number of eligible pairs to sample (0 = all)")
    ap.add_argument("--max-len", type=int, default=8, help="table: longest sentence in tokens")
    ap.add_argument("--start", default="auto", help="what precedes the sentence: auto, none, bos, config_bos, eos, prompt, an id, "
                                                    "or several joined with '+' (bos+prompt). table accepts a comma-separated list")
    ap.add_argument("--end", default="none", help="table: what follows the sentence (never masked or scored): none, eos. "
                                                  "Comma-separated list; every start x end combination is run")
    ap.add_argument("--prompt-text", default=PROMPT_TEXT, help="text used by the 'prompt' start part")
    ap.add_argument("--subset", choices=["all", "dev", "test"], default="all", help="dev = data/splits/dev_pairs.csv")
    ap.add_argument("--append-eos", action="store_true", help="ar: also score an end token after the sentence")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mc-k", type=int, nargs="+", default=[32, 128], help="table: Monte Carlo ELBO sample counts")
    ap.add_argument("--mc-seeds", type=int, default=20, help="table: seeds per K for the seed-noise estimate")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    want = {"ar": CAUSAL, "pll": ("roberta",), "table": DIFFUSION}[args.method]
    if args.model not in want:
        raise SystemExit(f"method {args.method} supports: {want}")
    df = subsample(apply_subset(load_blimp(), args.subset), args.per_paradigm, args.seed)
    tok = load_tokenizer(args.model)
    t0 = time.time()
    gpu = torch.cuda.is_available()
    model = load_model(args.model, device="cuda" if gpu else "cpu", dtype=args.dtype)
    print(f"loaded {args.model} in {time.time() - t0:.0f} s on {torch.cuda.get_device_name(0) if gpu else 'CPU'}")
    {"ar": run_ar, "pll": run_pll, "table": run_table}[args.method](args, df, tok, model)
    if gpu:
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
