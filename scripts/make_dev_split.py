"""Fix the development subset of BLiMP: 100 pairs per paradigm, chosen once with a seed.

Usage:  python scripts/make_dev_split.py        (writes data/splits/dev_pairs.csv)

Design choices (start token, precision, thresholds) are explored on these 6,700 pairs.
The other 60,300 pairs are the held-out set for the final numbers.
"""
import os

from common import ROOT, load_blimp

SEED, PER_PARADIGM = 20261117, 100
OUT = os.path.join(ROOT, "data", "splits", "dev_pairs.csv")

if __name__ == "__main__":
    df = load_blimp()
    dev = df.groupby("UID", group_keys=False).sample(n=PER_PARADIGM, random_state=SEED)
    dev = dev[["UID", "pair_id"]].sort_values(["UID", "pair_id"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    dev.to_csv(OUT, index=False)
    print(f"wrote {len(dev)} pairs ({dev.UID.nunique()} paradigms x {PER_PARADIGM}) to {OUT}")
