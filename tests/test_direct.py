"""Correctness tests for the direct (any-length) scoring code. No GPU, no real model.

Run:  ~/envs/dream/bin/python tests/test_direct.py        (or with pytest)

Uses the toy model of test_table.py: its conditionals come from one joint distribution,
so every score has a known right answer, and the direct code must agree with the table.
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import score_direct as sd  # noqa: E402
import scoring  # noqa: E402
import table as tb  # noqa: E402
from test_table import MASK, START, V, toy_conditional, toy_joint  # noqa: E402

END = 5
N_TOK = 5
SENTS = np.array([(0, 1, 2, 0, 1), (2, 2, 1, 0, 0), (1, 0, 0, 2, 2), (0, 0, 1, 1, 2)])
KW = {"prefix": [START], "suffix": [END], "device": "cpu"}


def make_logits_fn(p, n=N_TOK):
    def logits_fn(x):
        x = x.cpu().numpy()
        assert (x[:, 0] == START).all() and (x[:, -1] == END).all()
        out = np.full((len(x), n + 2, V + 3), -1e9)
        for r, row in enumerate(x[:, 1:-1]):
            masked = [t == MASK for t in row]
            for i in range(n):
                if masked[i]:
                    for v in range(V):
                        y = list(row)
                        y[i] = v
                        out[r, i + 1, v] = toy_conditional(p, y, masked, i)
        return torch.tensor(out)
    return logits_fn


def setup():
    p = toy_joint(N_TOK, np.random.default_rng(11))
    fn = make_logits_fn(p)
    tables = scoring.build_tables(fn, SENTS, MASK, **KW)
    return p, fn, tables


def test_pll_and_left_to_right_match_the_table():
    p, fn, T = setup()
    for bs in (3, 64):
        pll = sd.diag_score(fn, SENTS, np.eye(N_TOK, dtype=bool), MASK, batch_size=bs, **KW)
        l2r = sd.diag_score(fn, SENTS, np.triu(np.ones((N_TOK, N_TOK), dtype=bool)), MASK, batch_size=bs, **KW)
        assert np.allclose(pll.sum(1), tb.pll(T["logp"]), atol=1e-4)
        assert np.allclose(l2r.sum(1), tb.duel_l2r(T["logp"]), atol=1e-4)
        assert np.allclose(l2r.sum(1), [math.log(p[tuple(x)]) for x in SENTS], atol=1e-4)


def test_confidence_first_matches_the_table():
    p, fn, T = setup()
    for bs in (2, 64):
        logp, order = sd.confidence_first(fn, SENTS, MASK, batch_size=bs, **KW)
        for k, x in enumerate(SENTS):
            want, want_order = tb.duel_confidence(T["logp"][k], T["conf"][k])
            assert list(order[k]) == want_order
            assert np.isclose(logp[k].sum(), want, atol=1e-4)
            assert np.isclose(logp[k].sum(), math.log(p[tuple(x)]), atol=1e-4)   # a consistent model: any order gives log p
            assert sorted(order[k]) == list(range(N_TOK))


def test_monte_carlo_samples():
    p, fn, T = setup()
    pairs = np.array([7, 7, 8, 9])                 # sentences 0 and 1 belong to the same pair
    K = 4096
    samples, tok_logp, masks, counts = sd.mc_samples(fn, SENTS, pairs, MASK, K, seed=0, chunk=3, batch_size=500, **KW)
    assert (masks[0] == masks[1]).all() and not (masks[0] == masks[2]).all()
    assert (masks.sum(-1) == counts).all() and counts.min() >= 1
    assert ((tok_logp != 0) <= masks).all()        # nothing is scored at unmasked positions
    exact = tb.exact_elbo(T["logp"])
    for k in range(len(SENTS)):
        patterns = (masks[k].astype(np.int64) << np.arange(N_TOK)).sum(1)
        assert np.allclose(samples[k], tb.mc_elbo(T["logp"][k], patterns, counts[k]), atol=1e-3)
        se = samples[k].std() / math.sqrt(K)
        assert abs(samples[k].mean() - exact[k]) < 4 * se + 1e-4
    # same seed -> same masks; another seed -> other masks
    again = sd.pair_masks(N_TOK, K, 0, 7)[0]
    assert (again == masks[0]).all() and not (sd.pair_masks(N_TOK, K, 1, 7)[0] == again).all()


def test_random_orders_match_the_table():
    p, fn, T = setup()
    pairs = np.array([7, 7, 8, 9])
    R = 6
    totals, tok, orders = sd.order_scores(fn, SENTS, pairs, MASK, R, seed=0, chunk=3, batch_size=7, **KW)
    assert (orders[0] == orders[1]).all() and not (orders[0] == orders[2]).all()
    assert all(sorted(o) == list(range(N_TOK)) for o in orders.reshape(-1, N_TOK))
    for k in range(len(SENTS)):
        for r in range(R):
            order = list(orders[k, r])
            for t, i in enumerate(order):
                S = sum(1 << j for j in order[t:])          # masked when i is revealed: i and every later position
                assert np.isclose(tok[k, r, i], T["logp"][k, S, i], atol=1e-4)
            assert np.isclose(totals[k, r], tb.duel(T["logp"][k], order), atol=1e-4)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
