"""Measure forward-pass speed on BLiMP-sized inputs and estimate the full run time.

Usage:  python scripts/throughput.py dream      (also: llada, qwen)
Inputs are random token ids of length 12 (speed does not depend on content).
"""
import sys
import time

import torch

from common import DIFFUSION, get_logits, load_model

LENGTH = 12
BATCH_SIZES = (32, 128, 512, 2048)  # 2048 added for 80 GB cards; out-of-memory is caught below
WARMUP, TIMED = 2, 10
# 134,000 sentences x about 200 forward passes each (ELBO 32 + 128, PLL x2, DUEL x2).
FULL_RUN_SENTENCE_PASSES = 134_000 * 200


def main():
    name = sys.argv[1]
    model = load_model(name)
    print("gpu:", torch.cuda.get_device_name(0),
          f"| memory after load: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    best = 0.0
    for bs in BATCH_SIZES:
        x = torch.randint(1000, 20000, (bs, LENGTH), device="cuda")
        try:
            torch.cuda.reset_peak_memory_stats()
            for _ in range(WARMUP):
                get_logits(name, model, x)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(TIMED):
                get_logits(name, model, x)
            torch.cuda.synchronize()
            dt = time.time() - t0
        except torch.cuda.OutOfMemoryError:
            print(f"batch {bs}: out of memory")
            torch.cuda.empty_cache()
            continue
        sps = bs * TIMED / dt
        best = max(best, sps)
        print(f"batch {bs}: {sps:,.0f} sentences/s | {sps * LENGTH:,.0f} tokens/s | "
              f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if best and name in DIFFUSION:
        hours = FULL_RUN_SENTENCE_PASSES / best / 3600
        print(f"\nESTIMATE: full BLiMP, all 6 scores, {name}: about {hours:.0f} GPU-hours "
              f"(at {best:,.0f} sentences/s, {LENGTH}-token inputs)")


if __name__ == "__main__":
    main()
