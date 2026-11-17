"""Token-length statistics of BLiMP under one model's tokenizer. No GPU needed.

Usage:  python scripts/token_stats.py dream      (also: llada, qwen, gpt2)
Writes results/token_stats_<name>.json and results/token_stats_<name>_by_paradigm.csv
"""
import json
import os
import sys

from common import RESULTS_DIR, load_blimp, load_tokenizer


def main():
    name = sys.argv[1]
    df = load_blimp()
    tok = load_tokenizer(name)

    def lengths(sentences):
        enc = tok(list(sentences), add_special_tokens=False)["input_ids"]
        return [len(x) for x in enc]

    df["len_good"] = lengths(df["sentence_good"])
    df["len_bad"] = lengths(df["sentence_bad"])
    df["equal_len"] = df["len_good"] == df["len_bad"]
    df["max_len"] = df[["len_good", "len_bad"]].max(axis=1)

    both = list(df["len_good"]) + list(df["len_bad"])
    both_sorted = sorted(both)

    def q(p):
        return both_sorted[int(p * (len(both_sorted) - 1))]

    summary = {
        "tokenizer": name,
        "pairs": int(len(df)),
        "tokens_min": q(0.0), "tokens_median": q(0.5), "tokens_p90": q(0.9),
        "tokens_p99": q(0.99), "tokens_max": q(1.0),
        "tokens_mean": round(sum(both) / len(both), 2),
        "share_pairs_equal_length": round(float(df["equal_len"].mean()), 4),
    }
    for k in (6, 8, 10, 12, 14, 16):
        summary[f"share_pairs_both_le_{k}_tokens"] = round(float((df["max_len"] <= k).mean()), 4)
        summary[f"share_pairs_equal_and_le_{k}_tokens"] = round(
            float(((df["max_len"] <= k) & df["equal_len"]).mean()), 4)

    by_par = df.groupby("UID").agg(
        mean_len_good=("len_good", "mean"), max_len=("max_len", "max"),
        share_equal_len=("equal_len", "mean")).round(3).sort_values("share_equal_len")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"token_stats_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    by_par.to_csv(os.path.join(RESULTS_DIR, f"token_stats_{name}_by_paradigm.csv"))

    print(json.dumps(summary, indent=2))
    print("\n10 paradigms with the lowest share of equal-length pairs:")
    print(by_par.head(10).to_string())
    print("\nExample row:", df.iloc[0][["UID", "sentence_good", "sentence_bad"]].to_dict())


if __name__ == "__main__":
    main()
