"""Run a model on masked or plain sentences and return per-token log-probabilities.

Rules (decision log, 2026-11-17):
- Sentences in one call all have the same token length, so there is no padding.
- A fixed prefix (the start token) and suffix can be put around every sentence. They are
  never masked and never scored, except by causal_token_logp when the caller puts an
  end token inside `ids` on purpose.
- Log-probabilities are computed in float32 from whatever precision the model outputs.

`logits_fn(x)` takes a LongTensor (batch, length) on the device and returns logits
(batch, length, vocab) in which position j predicts the token at position j.
For causal models use causal_token_logp instead, where position j predicts token j + 1.
"""
import numpy as np
import torch

from table import masked_matrix


def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def score_patterns(logits_fn, ids, patterns, mask_id, prefix=(), suffix=(), alt=None,
                   batch_size=512, device=None):
    """Score sentences under mask patterns.

    ids:      (N, n) token ids, without the start token.
    patterns: bool (R, n), the same R patterns for every sentence, or (N, R, n).
              True = masked.
    alt:      optional (N, n) ids of a second sentence of the same length. Its tokens are
              scored at the same masked positions, in the context of `ids`.

    Returns a dict of float32 arrays of shape (N, R, n), zero where a position is not masked:
      "logp": log-probability of the true token
      "conf": log-probability of the model's most likely token
      "alt":  log-probability of the alt token (only if alt is given)
    """
    device = device or _default_device()
    ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
    N, n = ids.shape
    pat = torch.as_tensor(np.asarray(patterns), dtype=torch.bool)
    shared = pat.dim() == 2
    R = pat.shape[-2]
    if alt is not None:
        alt = torch.as_tensor(np.asarray(alt), dtype=torch.long)
    pre = torch.tensor(list(prefix), dtype=torch.long)
    suf = torch.tensor(list(suffix), dtype=torch.long)
    out = {k: np.zeros((N, R, n), np.float32) for k in (("logp", "conf", "alt") if alt is not None else ("logp", "conf"))}

    per_chunk = max(1, batch_size // R)
    for s in range(0, N, per_chunk):
        chunk = ids[s:s + per_chunk]
        c = len(chunk)
        m = (pat.expand(c, R, n) if shared else pat[s:s + c]).reshape(c * R, n)
        tgt = chunk[:, None, :].expand(c, R, n).reshape(c * R, n)
        x = tgt.clone()
        x[m] = mask_id
        tgt_alt = alt[s:s + c][:, None, :].expand(c, R, n).reshape(c * R, n) if alt is not None else None
        got = {k: [] for k in out}
        for b in range(0, c * R, batch_size):
            xb = x[b:b + batch_size]
            B = len(xb)
            inp = torch.cat([pre.expand(B, -1), xb, suf.expand(B, -1)], 1).to(device)
            logits = logits_fn(inp)[:, len(pre):len(pre) + n]
            logp = logits.float().log_softmax(-1)
            mb = m[b:b + B].to(device)
            pick = lambda t: (logp.gather(-1, t[b:b + B].to(device)[..., None])[..., 0] * mb).cpu().numpy()
            got["logp"].append(pick(tgt))
            got["conf"].append((logp.max(-1).values * mb).cpu().numpy())
            if alt is not None:
                got["alt"].append(pick(tgt_alt))
        for k in out:
            out[k][s:s + c] = np.concatenate(got[k]).reshape(c, R, n)
    return out


def build_tables(logits_fn, ids, mask_id, **kw):
    """The full conditional table for each sentence: all 2**n - 1 mask patterns.

    Returns the same dict as score_patterns, with arrays of shape (N, 2**n, n). Row 0
    (nothing masked) is zero. See table.py for how to read scores from it.
    """
    n = np.asarray(ids).shape[1]
    res = score_patterns(logits_fn, ids, masked_matrix(n)[1:], mask_id, **kw)
    return {k: np.concatenate([np.zeros_like(v[:, :1]), v], 1) for k, v in res.items()}


@torch.no_grad()
def causal_token_logp(logits_fn, ids, start_id, batch_size=512, device=None):
    """Left-to-right log-probability of every token of `ids` (N, n), given the start token
    and the tokens before it. Returns float32 (N, n)."""
    device = device or _default_device()
    ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
    out = []
    for b in range(0, len(ids), batch_size):
        xb = ids[b:b + batch_size]
        inp = torch.cat([torch.full((len(xb), 1), start_id, dtype=torch.long), xb], 1).to(device)
        logp = logits_fn(inp)[:, :-1].float().log_softmax(-1)
        out.append(logp.gather(-1, inp[:, 1:, None])[..., 0].cpu().numpy())
    return np.concatenate(out)


def pll_patterns(word_ids, variant):
    """Mask patterns for pseudo-log-likelihood, one row per scored token. Shape (N, n, n).

    original:  row i masks token i only (Salazar et al. 2020).
    word_l2r:  row i masks token i and the later tokens of the same word (Kauf & Ivanova 2023).
    The score of token i is read at [row i, position i].
    """
    w = np.asarray(word_ids)
    N, n = w.shape
    eye = np.eye(n, dtype=bool)[None].repeat(N, 0)
    if variant == "original":
        return eye
    if variant == "word_l2r":
        same_word = w[:, :, None] == w[:, None, :]
        later = np.triu(np.ones((n, n), dtype=bool))[None]
        return same_word & later
    raise ValueError(variant)
