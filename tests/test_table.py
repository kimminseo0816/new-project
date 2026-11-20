"""Correctness tests for the conditional table. No GPU, no real model.

Run:  ~/envs/dream/bin/python tests/test_table.py        (or with pytest)

The key tool is a toy "model" built from a random joint distribution over short sequences.
Its conditionals are exactly consistent, so the right answer is known: every unmasking
order, and the exact ELBO, must give log p(sentence).
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import table as tb  # noqa: E402

V, MASK, START = 3, 3, 4  # toy vocabulary: tokens 0..2, then a mask id and a start id


def random_table(n, rng):
    """A table with arbitrary numbers: not consistent with any joint distribution."""
    return rng.normal(size=(2 ** n, n)) * tb.masked_matrix(n)


def toy_joint(n, rng):
    p = rng.random((V,) * n) ** 3
    return p / p.sum()


def toy_conditional(p, x, masked, i):
    """log p(x_i | the unmasked tokens of x), marginalising the other masked positions."""
    idx = tuple(slice(None) if m else int(t) for t, m in zip(x, masked))
    sub = p[idx]                                  # axes = masked positions, in order
    axis = sum(masked[:i])                        # where position i sits among them
    marg = sub.sum(tuple(a for a in range(sub.ndim) if a != axis))
    return math.log(marg[int(x[i])] / marg.sum())


def toy_table(p, x):
    n = len(x)
    T = np.zeros((2 ** n, n))
    for S in range(1, 2 ** n):
        masked = [bool(S >> i & 1) for i in range(n)]
        for i in range(n):
            if masked[i]:
                T[S, i] = toy_conditional(p, x, masked, i)
    return T


def test_mean_over_orders_equals_exact_elbo():
    """Holds for ANY table, consistent or not."""
    rng = np.random.default_rng(0)
    for n in range(1, 8):
        T = random_table(n, rng)
        assert np.isclose(tb.all_order_scores(T).mean(), tb.exact_elbo(T), atol=1e-10), n


def test_elbo_weights_sum():
    """Each position is revealed exactly once per order, so its weights sum to 1."""
    for n in range(1, 10):
        w = tb.elbo_weights(n)[:, None] * tb.masked_matrix(n)
        assert np.allclose(w.sum(0), 1.0), n


def test_consistent_model_every_order_gives_log_p():
    rng = np.random.default_rng(1)
    n = 4
    p = toy_joint(n, rng)
    for x in [(0, 1, 2, 0), (2, 2, 1, 0), (1, 0, 0, 2)]:
        T = toy_table(p, x)
        truth = math.log(p[x])
        assert np.allclose(tb.all_order_scores(T), truth, atol=1e-10)
        assert np.isclose(tb.exact_elbo(T), truth, atol=1e-10)
        assert np.isclose(tb.duel_l2r(T), truth, atol=1e-10)
        # PLL is not a likelihood: it must NOT equal log p in general.
        assert not np.isclose(tb.pll(T), truth, atol=1e-6)


def test_duel_matches_manual_path():
    rng = np.random.default_rng(2)
    n = 5
    T = random_table(n, rng)
    order = [3, 0, 4, 1, 2]
    S, want = 2 ** n - 1, 0.0
    for i in order:
        want += T[S, i]
        S -= 1 << i
    assert np.isclose(tb.duel(T, order), want)
    assert np.isclose(tb.duel_l2r(T), tb.duel(T, range(n)))
    assert np.isclose(tb.pll(T), sum(T[1 << i, i] for i in range(n)))
    # all_order_scores lists orders in itertools.permutations order
    k = list(itertools.permutations(range(n))).index(tuple(order))
    assert np.isclose(tb.all_order_scores(T)[k], want)


def test_confidence_first_follows_confidence():
    rng = np.random.default_rng(3)
    n = 5
    T = random_table(n, rng)
    order = [2, 4, 0, 3, 1]
    C = np.zeros((2 ** n, n))                      # confidence that forces this order
    for rank, i in enumerate(order):
        C[:, i] = -rank
    score, got = tb.duel_confidence(T, C * tb.masked_matrix(n) - 100 * ~tb.masked_matrix(n))
    assert got == order
    assert np.isclose(score, tb.duel(T, order))


def test_monte_carlo_elbo_is_unbiased():
    rng = np.random.default_rng(4)
    for n in (3, 6):
        T = random_table(n, rng)
        patterns, l = tb.sample_masks(n, 400_000, rng)
        assert patterns.min() >= 1 and patterns.max() < 2 ** n
        assert (tb.masked_matrix(n)[patterns].sum(1) == l).all()
        samples = tb.mc_elbo(T, patterns, l)
        se = samples.std() / math.sqrt(len(samples))
        assert abs(samples.mean() - tb.exact_elbo(T)) < 4 * se, (n, samples.mean(), tb.exact_elbo(T), se)


def test_official_stratified_sampler():
    """Our copy of LLaDA's official sampler: known mask-count distribution, and its
    Monte Carlo mean converges to expected_mc_elbo, which differs from the exact ELBO
    unless the length is a multiple of the batch size."""
    rng = np.random.default_rng(7)
    # uniform counts reproduce the exact ELBO
    T = random_table(6, rng)
    assert np.isclose(tb.expected_mc_elbo(T), tb.exact_elbo(T), atol=1e-10)
    # count distribution: uniform only for multiples of 16; even counts 3x as likely for n = 8
    assert np.allclose(tb.stratified_count_probs(16), 1 / 16)
    assert np.allclose(tb.stratified_count_probs(8) * 8, [0.5, 1.5] * 4)
    for n in (5, 8):
        T = random_table(n, rng)
        K, reps = 128, 4000
        est = {}
        for name, sampler in (("iid", tb.sample_masks), ("stratified", tb.sample_masks_stratified)):
            patterns, l = sampler(n, K * reps, rng)
            assert l.min() >= 1 and l.max() <= n and (tb.masked_matrix(n)[patterns].sum(1) == l).all()
            est[name] = tb.mc_elbo(T, patterns, l).reshape(reps, K).mean(1)   # one estimate per K samples
        counts = np.bincount(tb.sample_masks_stratified(n, 16 * 20000, rng)[1], minlength=n + 1)[1:]
        assert np.allclose(counts / counts.sum(), tb.stratified_count_probs(n), atol=0.005)
        target = tb.expected_mc_elbo(T, tb.stratified_count_probs(n))
        se = est["stratified"].std() / math.sqrt(reps)
        assert abs(est["stratified"].mean() - target) < 4 * se, n
        assert abs(est["iid"].mean() - tb.exact_elbo(T)) < 4 * est["iid"].std() / math.sqrt(reps), n
        assert est["stratified"].std() < est["iid"].std(), n


def test_stacked_tables():
    rng = np.random.default_rng(5)
    n = 4
    Ts = np.stack([random_table(n, rng) for _ in range(3)])
    for f in (tb.exact_elbo, tb.pll, tb.duel_l2r):
        assert np.allclose(f(Ts), [f(T) for T in Ts])
    assert np.allclose(tb.all_order_scores(Ts), [tb.all_order_scores(T) for T in Ts])
    patterns, l = tb.sample_masks(n, 50, rng)
    assert np.allclose(tb.mc_elbo(Ts, patterns, l), [tb.mc_elbo(T, patterns, l) for T in Ts])


def test_model_code_reproduces_toy_table():
    """End to end: scoring.build_tables, driven by the toy model, must rebuild the exact table.
    This checks the mask-pattern bit order, the batching and the start-token handling."""
    import torch

    import scoring

    rng = np.random.default_rng(6)
    n = 4
    p = toy_joint(n, rng)

    def logits_fn(x):
        x = x.cpu().numpy()
        assert (x[:, 0] == START).all() and (x[:, 1:] != START).all()
        body = x[:, 1:]
        out = np.full((len(x), n + 1, V + 2), -1e9)
        for r, row in enumerate(body):
            masked = [t == MASK for t in row]
            for i in range(n):
                if masked[i]:
                    for v in range(V):
                        y = list(row)
                        y[i] = v
                        out[r, i + 1, v] = toy_conditional(p, y, masked, i)
        return torch.tensor(out)

    sents = np.array([(0, 1, 2, 0), (2, 2, 1, 0), (1, 0, 0, 2)])
    alts = np.array([(0, 1, 1, 0), (2, 0, 1, 0), (1, 0, 0, 1)])
    for batch_size in (4, 7, 64):                  # smaller and larger than the 15 patterns
        res = scoring.build_tables(logits_fn, sents, MASK, prefix=[START], alt=alts,
                                   batch_size=batch_size, device="cpu")
        for k, x in enumerate(sents):
            assert np.allclose(res["logp"][k], toy_table(p, x), atol=1e-5), batch_size
            assert np.allclose(tb.all_order_scores(res["logp"][k]), math.log(p[tuple(x)]), atol=1e-4)
        # alt: the other sentence's token at a masked position, in this sentence's context
        k, S, i = 0, 0b0100, 2
        y = list(sents[k]); y[i] = alts[k][i]
        want = toy_conditional(p, y, [False, False, True, False], i)
        assert np.isclose(res["alt"][k, S, i], want, atol=1e-5)
        assert (res["conf"] >= res["logp"] - 1e-6).all()

    # PLL and left-to-right computed directly (different batches) agree with the table
    eye = np.eye(n, dtype=bool)
    direct = scoring.score_patterns(logits_fn, sents, eye, MASK, prefix=[START], device="cpu")["logp"]
    assert np.allclose(direct[:, range(n), range(n)].sum(1), tb.pll(res["logp"]), atol=1e-5)
    tri = np.triu(np.ones((n, n), dtype=bool))
    direct = scoring.score_patterns(logits_fn, sents, tri, MASK, prefix=[START], device="cpu")["logp"]
    assert np.allclose(direct[:, range(n), range(n)].sum(1), tb.duel_l2r(res["logp"]), atol=1e-5)


def test_pll_patterns():
    import scoring

    words = np.array([[0, 1, 1, 1, 2]])            # token 1-3 are one word
    orig = scoring.pll_patterns(words, "original")[0]
    assert (orig == np.eye(5, dtype=bool)).all()
    l2r = scoring.pll_patterns(words, "word_l2r")[0]
    want = np.eye(5, dtype=bool)
    want[1, 2] = want[1, 3] = want[2, 3] = True    # mask the later tokens of the same word
    assert (l2r == want).all()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} tests passed")
