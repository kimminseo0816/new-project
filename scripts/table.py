"""The conditional table of one sentence, and every score that can be read from it.

No torch, no model: this file only does arithmetic on a table that was already computed.

For a sentence of n tokens, a mask pattern is an integer S in [0, 2**n). Bit i of S is 1
when position i is masked. The table T has shape (2**n, n):

    T[S, i] = log p(true token at position i | the tokens at the positions not in S)

for every masked position i of S, and 0 where position i is not masked. Row 0 is all zeros.
A second table C of the same shape holds the model's confidence at each masked position
(the log-probability of its most likely token there); it is needed for confidence-first order.

All functions accept one table (2**n, n) or a stack of tables (N, 2**n, n).
"""
import itertools
import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def masked_matrix(n):
    """Bool array (2**n, n). Row S, column i: is position i masked in pattern S?"""
    S = np.arange(2 ** n)[:, None]
    return ((S >> np.arange(n)) & 1).astype(bool)


@lru_cache(maxsize=None)
def elbo_weights(n):
    """Weight of each pattern in the exact ELBO: 1 / (k * C(n, k)) for k masked tokens.

    Under a uniformly random unmasking order, this is the probability that the masked set
    is exactly S at the moment one given position of S is revealed.
    """
    k = masked_matrix(n).sum(1)
    w = np.zeros(2 ** n)
    for S in range(1, 2 ** n):
        w[S] = 1.0 / (k[S] * math.comb(n, int(k[S])))
    return w


def exact_elbo(T):
    """Expected log-likelihood over a uniformly random unmasking order. No sampling noise."""
    n = T.shape[-1]
    return (elbo_weights(n)[:, None] * masked_matrix(n) * T.astype(np.float64)).sum((-2, -1))


def pll(T):
    """Pseudo-log-likelihood: each token masked alone, all others visible."""
    n = T.shape[-1]
    return sum(T[..., 1 << i, i].astype(np.float64) for i in range(n))


def duel(T, order):
    """Exact log-likelihood when positions are revealed in the given order (first to last)."""
    n = T.shape[-1]
    S = 2 ** n - 1
    total = 0.0
    for i in order:
        total = total + T[..., S, i].astype(np.float64)
        S &= ~(1 << i)
    return total


def duel_l2r(T):
    return duel(T, range(T.shape[-1]))


def duel_confidence(T, C):
    """Confidence-first order for ONE sentence: always reveal the masked position where the
    model is most confident. Returns (log-likelihood, order)."""
    n = T.shape[-1]
    S = 2 ** n - 1
    total, order = 0.0, []
    while S:
        masked = [i for i in range(n) if S >> i & 1]
        i = max(masked, key=lambda j: C[S, j])
        total += float(T[S, i])
        order.append(i)
        S &= ~(1 << i)
    return total, order


@lru_cache(maxsize=None)
def order_paths(n):
    """For every one of the n! orders: the pattern before each reveal, and the revealed position.

    Returns (patterns, positions), both int arrays of shape (n!, n).
    """
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
    S = np.full(len(perms), 2 ** n - 1, dtype=np.int64)
    patterns = np.empty_like(perms)
    for t in range(n):
        patterns[:, t] = S
        S = S & ~(1 << perms[:, t])
    return patterns, perms


def all_order_scores(T):
    """Log-likelihood under every one of the n! orders. Shape (..., n!). Use for n <= 9."""
    patterns, positions = order_paths(T.shape[-1])
    return T[..., patterns, positions].astype(np.float64).sum(-1)


def sample_masks(n, K, rng):
    """K random mask patterns for Monte Carlo ELBO.

    The number of masked tokens l is uniform on 1..n, then l positions are chosen uniformly.
    (LLaDA's official likelihood script uses the same scheme, with l stratified over the batch.)
    Returns (patterns, l), both of shape (K,).
    """
    l = rng.integers(1, n + 1, size=K)
    rank = rng.random((K, n)).argsort(1).argsort(1)
    masked = rank < l[:, None]
    patterns = (masked.astype(np.int64) << np.arange(n)).sum(1)
    return patterns, l


def mc_elbo(T, patterns, l):
    """Monte Carlo ELBO samples, read from the table. The mean over the last axis is the
    estimate; it is unbiased for exact_elbo(T). Shape (..., K).

    Pass the same (patterns, l) for both sentences of a pair to share the masks.
    """
    n = T.shape[-1]
    return (n / l) * T[..., patterns, :].astype(np.float64).sum(-1)


def stratified_counts(n, batch=16):
    """Mask counts of one official LLaDA batch for each starting offset k = 1..n. Shape (n, batch).

    Mirrors get_log_likelihood.py: x = round(linspace(k, k + (b-1)*n/b, b)); x = ((x-1) % n) + 1,
    with round-half-to-even as in torch.round.
    """
    k = np.arange(1, n + 1, dtype=np.float32)[:, None]
    x = np.round(k + np.arange(batch, dtype=np.float32)[None, :] * np.float32(n / batch)).astype(np.int64)
    return ((x - 1) % n) + 1


def stratified_count_probs(n, batch=16):
    """P(number of masked tokens = l) for l = 1..n under the official sampler. Shape (n,).

    This is uniform only when n is a multiple of `batch`. Otherwise round-half-to-even
    favours some counts (for n = 8, even counts are three times as likely as odd ones),
    while the estimator still weights each sample by n / l as if the counts were uniform.
    """
    return np.bincount(stratified_counts(n, batch).reshape(-1), minlength=n + 1)[1:] / (n * batch)


def sample_masks_stratified(n, K, rng, batch=16):
    """Mask patterns drawn the way LLaDA's official get_log_likelihood.py draws them.

    Samples come in batches of `batch`. Within a batch the numbers of masked tokens are
    spread over 1..n from one random offset, which lowers the variance. The counts are
    not exactly uniform (see stratified_count_probs), so the estimate is slightly biased
    unless n is a multiple of `batch`. K must be a multiple of `batch`.
    Returns (patterns, l) of shape (K,), usable with mc_elbo.
    """
    if K % batch:
        raise ValueError("K must be a multiple of the batch size")
    l = stratified_counts(n, batch)[rng.integers(0, n, size=K // batch)].reshape(-1)
    rank = rng.random((K, n)).argsort(1).argsort(1)
    patterns = ((rank < l[:, None]).astype(np.int64) << np.arange(n)).sum(1)
    return patterns, l


def expected_mc_elbo(T, count_probs=None):
    """Exact expected value of the Monte Carlo ELBO estimator when the number of masked
    tokens follows count_probs (length n; None = uniform). No sampling.

    With uniform counts this equals exact_elbo(T). With stratified_count_probs(n) it is
    what the official LLaDA estimator converges to as the number of samples grows.
    """
    n = T.shape[-1]
    p = np.full(n, 1.0 / n) if count_probs is None else np.asarray(count_probs, dtype=np.float64)
    k = masked_matrix(n).sum(1)
    w = np.zeros(2 ** n)
    for S in range(1, 2 ** n):
        w[S] = p[k[S] - 1] * (n / k[S]) / math.comb(n, int(k[S]))
    return (w[:, None] * masked_matrix(n) * T.astype(np.float64)).sum((-2, -1))
