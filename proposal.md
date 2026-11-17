# How Should We Score Diffusion Language Models on Minimal Pairs?

Term project proposal · NLP Basics · Draft 1 (2026-11-16)

Status: research questions and design are drafted. Feasibility (§9) and timeline (§10) are filled in after the planning steps.

## 1. Summary

Grammatical knowledge in language models is usually tested with minimal pairs: the model is right if it gives the grammatical sentence a higher probability than the ungrammatical one. Autoregressive models have one way to compute that probability. Masked diffusion language models (Dream, LLaDA) do not: they fill in tokens in any order, and several different scores can stand in for "sentence probability".

This project measures whether those scores lead to different grammaticality judgments for 7–8B diffusion LLMs on BLiMP, separates real disagreement from random noise, finds where the disagreement concentrates, and recommends a scoring method.

## 2. Background

**Minimal pairs.** BLiMP has 67 paradigms of 1,000 pairs each, such as *The cats are sleeping* / *The cats is sleeping*. A pair counts as correct when score(good) > score(bad).

**Three families of score for a masked diffusion LM.**

| Score | What it computes | Property |
| --- | --- | --- |
| ELBO | Average recovery log-probability over K random maskings | A lower bound on log-likelihood under random unmasking order. Stochastic. |
| PLL (pseudo-log-likelihood) | Sum of log-probabilities of each token given all the others | Not a likelihood. Deterministic. Known to favor multi-token words in masked LMs. |
| DUEL | Exact log-likelihood along one deterministic unmasking order | Exact, but defined per order. Different orders give different values. |

These are different quantities, not three estimates of one number. For a perfectly consistent model every unmasking order would give the same likelihood; real models deviate (reported at up to 0.49 nats per token for LLaDA-2.1). The question is therefore which quantity should serve as the grammaticality score.

## 3. Gap

Checked on 2026-11-16 (arXiv, ACL Anthology, GitHub). A search cannot prove absence.

- Diffusion LMs on BLiMP: only 30M-parameter BabyLM models, scored with PLL alone (Kosmopoulou et al. 2025).
- Scoring rules on large diffusion LLMs: DUEL v3 (2026-11-04) compares ELBO and two DUEL orders on six multiple-choice reasoning tasks with LLaDA-8B. Its full text contains no minimal-pair or acceptability evaluation.
- Scoring method changes BLiMP conclusions: shown for BERT-style models (Kauf & Ivanova 2023), not for diffusion LLMs.
- Order dependence of likelihood: shown per token (Chain-Rule Deviation 2026), not at the level of pair judgments.

Open: nobody has measured whether the choice of score changes grammaticality judgments in large diffusion LLMs, or which pairs it changes.

## 4. Research questions

Organized in tiers so the project stays complete if a later tier is dropped.

**Tier 1 (must have)**
- **RQ1a. Size.** How often do two scoring methods give opposite judgments on the same pair, compared with how often one stochastic method (ELBO) disagrees with itself across random seeds?
- **RQ1c. Recommendation.** Which method agrees best with BLiMP gold labels, and at what compute cost? Agreement with the autoregressive parent model (Qwen2.5-7B) is a secondary reference only.

**Tier 2 (should have)**
- **RQ1b. Location.** Where do the flips concentrate? Candidate predictors: the paradigm, position of the critical token, distance and direction to its licensor, number of subword tokens in the critical word, sentence length.
- **RQ1d. Exhaustive orders (adopted 2026-11-16).** For the shortest sentences (n ≤ about 10–12 tokens), compute all 2^n masked conditionals and derive the exact likelihood under every unmasking order. This gives, per pair, the fraction of orders under which the grammatical sentence wins, plus the exact (noise-free) ELBO. Left-to-right and confidence-first become two points in a full distribution. Prior-work check: the Chain-Rule Deviation paper compares a handful of named orders (one random seed) on 128-token C4 continuations with LLaDA-2.1-mini. It does not enumerate orders, compare sentence pairs, or use a linguistic benchmark (main text checked; the final part of the appendix was not read).

**Tier 3 (stretch, decided by a pilot)**
- **RQ3. Unmasking order.** On the confidence-first path, is the critical token unmasked later, or with lower confidence, in the ungrammatical sentence than in the grammatical one? Go only if the pilot shows that confidence-first order differs measurably from left-to-right.
- **RQ2. Descriptive side result.** How do the per-paradigm profiles of Qwen2.5-7B and Dream-7B (adapted from it) differ? No causal claim, because Dream had further training.

## 5. Method

**Models**

| Model | Role | Public |
| --- | --- | --- |
| Dream-v0-Base-7B | Main diffusion model | Hugging Face, Apache-2.0 |
| LLaDA-8B-Base | Second diffusion model (trained from scratch) | Hugging Face, MIT |
| Qwen2.5-7B (base) | Autoregressive reference, parent of Dream | Hugging Face (to confirm in the data step) |
| GPT-2, RoBERTa | Code validation against published BLiMP numbers | Hugging Face |

Base models, not instruct variants, because raw sentences are scored without a chat template.

**Data.** BLiMP (`nyu-mll/blimp`, CC-BY-4.0): 67 paradigms × 1,000 pairs, with fields `sentence_good`, `sentence_bad`, `UID`, `linguistics_term`, `field`. Main analysis on pairs whose two sentences have the same token count. Critical-token positions are derived by diffing the two sentences.

**Scores (6)**
1. ELBO, K = 32
2. ELBO, K = 128 (both sentences of a pair share the same masks to reduce variance)
3. PLL, original
4. PLL, word-level left-to-right variant (Kauf & Ivanova)
5. DUEL, left-to-right
6. DUEL, confidence-first

DUEL starts from the official reference implementation (Apache-2.0), which ships a LLaDA example only. Other models need a wrapper in which position *l* predicts token *l*. Dream needs its own wrapper, and whether its logits are shifted by one position (inherited from its autoregressive parent) must be confirmed in its code.

**Measures**
- Accuracy per paradigm and per method, with bootstrap 95% confidence intervals.
- Flip rate: share of pairs where two methods give opposite judgments.
- Noise baseline: flip rate between ELBO runs that differ only in seed.
- Agreement between methods (Cohen's κ).
- Paired tests per paradigm (McNemar, Holm-corrected).
- RQ1b: regression of "flipped or not" on the pair properties listed above.

## 6. What each outcome would mean

| Outcome | Conclusion |
| --- | --- |
| Cross-method flips ≈ seed noise | The choice of score does not matter for grammar evaluation. Recommend the cheapest method. |
| Flips well above noise, concentrated in a few paradigms | The choice matters for specific phenomena. Report which, and why. |
| Flips well above noise, spread evenly | Scores are unreliable in general. Report multiple scores as standard practice. |

All three are reportable.

## 7. Contributions (draft, to be revised after the pilot)

1. For 7–8B diffusion LLMs, a measurement of how often grammaticality judgments on minimal pairs change with the scoring method, against a seed-noise baseline.
2. A recommendation on which score to use, based on agreement with gold labels and compute cost.
3. An account of which phenomena and pair properties drive the disagreement.
4. Exact order-sensitivity of judgments on short sentences by exhaustive enumeration.
5. (If the pilot supports it) A test of whether unmasking order reflects grammaticality.

Not claimed: that diffusion training causes any difference between Qwen and Dream; that any score is the "true" probability; results beyond English.

## 8. Risks

| Risk | Response |
| --- | --- |
| Another group publishes a BLiMP table for diffusion LLMs first | The accuracy table is not the contribution. Prioritize pair-level analysis. Re-search arXiv every two weeks. |
| Methods mostly agree | Still a usable recommendation (§6). Tier 2 exhaustive-order analysis adds depth. |
| Dream's confidence-first order ≈ left-to-right | Decide RQ3 by pilot. Use LLaDA for RQ3, or drop it. |
| Dream integration with DUEL code fails or is slow | LLaDA has a working example and can become the main model. |
| BLiMP accuracy near plateau, small differences | Analysis is at pair level (flips), which does not depend on the accuracy gap. |

## 9. Feasibility

Assessed 2026-11-16. Constraints: solo, some PyTorch and Hugging Face experience, lab or school GPU server, course deadline mid-December 2026 (about 4 weeks). The workshop extension runs after the deadline.

**Compute (back-of-envelope, not measured).** Assumes about 10 tokens per sentence and 134,000 sentences.

| Item | Forward passes per sentence | Share of cost |
| --- | --- | --- |
| ELBO K = 32 and K = 128 | 160 | about 80% |
| PLL, two variants | about 20 | about 10% |
| DUEL, two orders | about 20 | about 10% |
| Qwen2.5-7B (autoregressive) | 1 | negligible |

Total is roughly 270M token-forwards per diffusion model on full BLiMP. At an assumed 2,000–5,000 tokens per second for a 7–8B model in BF16, that is about 15–40 GPU-hours per model, so 2–4 GPU-days for both diffusion models including seed reruns on a subset. The first task on the server is a throughput benchmark to replace these assumptions.

Memory: each model is about 15 GB in BF16, so a 24 GB card is the minimum. A 16 GB card would force quantization, which changes the model under study.

**Engineering**

| Task | Estimate | Risk |
| --- | --- | --- |
| Scoring harness, validated on GPT-2 and RoBERTa against published BLiMP numbers | 2–3 days | Low |
| LLaDA: ELBO, PLL, DUEL (reference code has a LLaDA example) | 2–3 days | Low–medium |
| Dream wrapper | 2–4 days | Medium. Confirmed: Dream shifts logits one position to the right, so the DUEL reference code (position *l* predicts token *l*) needs a wrapper, and the first token needs a BOS prefix to be scored. |
| Full runs | About 1 week wall-clock, mostly unattended | Depends on server availability |
| Analysis for RQ1a and RQ1c | 3–4 days | Low |
| Analysis for RQ1b | About 1 week | Medium |
| Report | 4–5 days | Low |

**Verdict**

| Tier | By mid-December | Note |
| --- | --- | --- |
| Tier 1 (RQ1a, RQ1c, Qwen baseline) | Feasible with margin | |
| Tier 2, RQ1b | Feasible if the Dream wrapper works within week 2 | Needs no extra runs if per-token log-probabilities are saved from the first run |
| Tier 2, exhaustive orders | Tight. Realistic for the extension | Cost grows as 2^n. Needs the token-length distribution of BLiMP first |
| Tier 3, RQ3 | Data is free, analysis is extra | The confidence-first DUEL run records the unmasking order as a by-product |

What cannot be compressed by working harder: GPU wall-clock time, server queueing, and debugging the Dream wrapper.

Design rule that follows: every run saves per-pair, per-token log-probabilities and the unmasking order, so later tiers are analysis only.

## 10. Timeline

To be filled in (planning step 4).

## References

- Warstadt et al. 2020, BLiMP. https://arxiv.org/abs/1912.00582
- Kauf & Ivanova 2023, A Better Way to Do Masked Language Model Scoring. https://arxiv.org/abs/2305.10588
- Kosmopoulou et al. 2025, Masked Diffusion Language Models with Frequency-Informed Training. https://aclanthology.org/2025.babylm-main.38.pdf
- Turok et al. 2026, DUEL. https://arxiv.org/abs/2603.01367 · code: https://github.com/kuleshov-group/duel
- Yao 2026, Decoding in Order-Agnostic Language Models: Chain-Rule Deviation and Uniform Spreading. https://arxiv.org/abs/2606.00997
- Ye et al. 2025, Dream 7B. https://arxiv.org/abs/2508.15487
- Nie et al. 2025, LLaDA. https://huggingface.co/GSAI-ML/LLaDA-8B-Base
- Guo & Tan 2026, Lost in Diffusion. https://aclanthology.org/2026.findings-acl.882/
- Further related work is listed in `diffusion_minimal_pair_plan_review.md`.
