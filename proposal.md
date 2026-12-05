# How Should We Score Diffusion Language Models on Minimal Pairs?

Term project proposal · NLP Basics · Draft 2 (2026-11-17; Draft 1 was 2026-11-16)

Status: research questions, design and feasibility (§9) are drafted. Open design points after the 2026-11-17 review: the start tokens, the precision for confidence-first, and concrete thresholds for the noise floor and the RQ1c rule (see `decision_log.md`, "Review of the day's work"). Draft 2 adds the design fixes from the 2026-11-17 plan review (see `decision_log.md`): the conditional table, the three noise floors, the scoring rules, the correctness tests and the output format. The timeline (§10) is still to be written.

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
- **RQ1a. Size.** How often do two scoring methods give opposite judgments on the same pair, beyond what noise explains? Noise has two sources, reported separately: seed noise (ELBO only, as a function of K) and numeric noise (precision and batching, all methods). A flip counts as real only when both score margins exceed the noise floor of their method (§5).
- **RQ1c. Recommendation.** Which method agrees best with BLiMP gold labels, and at what compute cost? A method is recommended only if its ranking holds across BLiMP's phenomenon groups (`linguistics_term`) and on both diffusion models. Otherwise the result is "no clear winner", reported with the cost table. Agreement with the autoregressive parent model (Qwen2.5-7B) is a secondary reference only.
- **RQ1d, short sentences (moved to Tier 1 on 2026-11-17).** For pairs where both sentences have at most 8 tokens (43.9% of BLiMP), compute all 2^n masked conditionals once per sentence (the conditional table, §5). This gives the exact likelihood under every unmasking order, the exact (noise-free) ELBO, and, per pair, the fraction of orders under which the grammatical sentence wins. It is also the reference that the other scores are tested against. Cost: at most 256 forward passes per sentence, close to the 200 budgeted for the six scores.

**Tier 2 (should have)**
- **RQ1b. Location.** Where do the flips concentrate? Run on the pairs that differ by exactly one word (65.2% of BLiMP), where the critical token is the differing position. Predictors available for all of these: the paradigm, position of the critical token, number of subword tokens in the critical word, sentence length. Distance to the licensor is added only for paradigms where a rule can find it (determiner–noun, subject–verb, anaphor, NPI). Direction is tested with the twin paradigms (for example `determiner_noun_agreement_1` and `_2`): in `_1` the differing word comes after its partner, in `_2` before it.
- **RQ1d, longer sentences.** Extend the conditional table to 9–12 tokens (cumulative coverage: 68.5% of pairs at 10 tokens, 82.1% at 12). Cost grows as 2^n, so this is decided after the speed test. Left-to-right and confidence-first become two points in a full distribution. Prior-work check: the Chain-Rule Deviation paper compares a handful of named orders (one random seed) on 128-token C4 continuations with LLaDA-2.1-mini. It does not enumerate orders, compare sentence pairs, or use a linguistic benchmark (main text checked; the final part of the appendix was not read).

**Tier 3 (stretch, decided by a pilot)**
- **RQ3. Unmasking order.** On the confidence-first path, is the critical token unmasked later, or with lower confidence, in the ungrammatical sentence than in the grammatical one? Go only if the pilot shows that confidence-first order differs measurably from left-to-right.
- **RQ2. Descriptive side result.** How do the per-paradigm profiles of Qwen2.5-7B and Dream-7B (adapted from it) differ? No causal claim, because Dream had further training.

## 5. Method

**Models**

| Model | Role | Public |
| --- | --- | --- |
| Dream-v0-Base-7B | Main diffusion model | Hugging Face, Apache-2.0 |
| LLaDA-8B-Base | Second diffusion model (trained from scratch) | Hugging Face, MIT |
| Qwen2.5-7B (base) | Autoregressive reference, parent of Dream | Hugging Face, Apache-2.0 |
| GPT-2, RoBERTa | Code validation against published BLiMP numbers | Hugging Face |

Base models, not instruct variants, because raw sentences are scored without a chat template.

**Data.** BLiMP (`nyu-mll/blimp`, CC-BY-4.0): 67 paradigms × 1,000 pairs, with fields `sentence_good`, `sentence_bad`, `UID`, `linguistics_term`, `field`, and the flags `one_prefix_method` and `two_prefix_method`.

Measured on 2026-11-17 with the Qwen2.5 tokenizer (no special tokens):

| Measurement | Result |
| --- | --- |
| Tokens per sentence | median 9, mean 9.6, 90th percentile 15, max 30 |
| Pairs with equal token count | 86.6% (under 50% in 4 paradigms: `drop_argument`, `intransitive`, `expletive_it_object_raising`, `principle_A_domain_3`) |
| Pairs with both sentences ≤ 8 / ≤ 10 / ≤ 12 tokens | 43.9% / 68.5% / 82.1% |
| Pairs that differ by exactly one word | 65.2% |
| Pairs that differ in the first word | 11.9% (8 paradigms, nearly every pair) |
| Paradigms flagged `one_prefix_method` | 20 of 67 |

Which pairs each analysis uses:
- Accuracy (RQ1c, and the comparison with published numbers): all pairs.
- Pair-level flips (RQ1a): pairs with equal token count, with a per-paradigm coverage table. The four low-coverage paradigms are flagged. Results on all pairs are reported next to them as a check.
- Location (RQ1b): pairs that differ by exactly one word. The critical token is the differing position.

**Scores (5 methods)**
1. ELBO, Monte Carlo, at two noise levels: K = 32 and K = 128. Both sentences of an equal-length pair share the same masks to reduce variance. Unequal-length pairs use independent masks and are marked as such. K = 32 and K = 128 estimate the same quantity, so they count as one method.
2. PLL, original
3. PLL, word-level left-to-right variant (Kauf & Ivanova)
4. DUEL, left-to-right
5. DUEL, confidence-first

DUEL starts from the official reference implementation (Apache-2.0), which ships a LLaDA example only. Other models need a wrapper in which position *l* predicts token *l*. Dream shifts its logits one position to the right (confirmed in its `generation_utils.py`), so it needs its own wrapper.

**Scoring rules (all models)**
- Start token: one fixed start token is put in front of every sentence. Every sentence token is scored. The start token is never masked or scored. For Qwen and GPT-2 it is `<|endoftext|>`. For LLaDA the recommended start token is `<|startoftext|>` (to be confirmed): its default tokenization adds none, and without one the model gives identical predictions at every position when all tokens are masked, so position is undefined in that state (measured 2026-11-17). For Dream the tokenizer (`<|beginoftext|>`) and the model config (`<|endoftext|>`) disagree; the choice is open. Start tokens are chosen on grounds such as this one or the model's own usage, never by which gives the higher BLiMP accuracy.
- No padding: a batch holds only sentences of the same token length (lengths run from 3 to 30).
- Ties: score(good) = score(bad) counts as wrong, and the number of ties is reported.
- Precision (tested on LLaDA with the primary setting, 2,671 development pairs scored in both precisions, 2026-11-20): BF16 for Monte Carlo ELBO, both PLL variants, DUEL left-to-right and the conditional table; float32 for DUEL confidence-first. BF16 flipped 0.3% of judgments for PLL and the exact ELBO and 0.8% for left-to-right, and all but one of these have a margin under 0.5 nats. For confidence-first BF16 flipped 4.0%, mostly with larger margins, because rounding changes the order it follows. Float32 everywhere was rejected on cost. The check is repeated on Dream in the pilot.

**Conditional table (short sentences).** For a sentence of n tokens, run the model once for each of the 2^n mask patterns and store, for each pattern, the log-probability of the true token at every masked position. All scores are then read from the table without further model calls: PLL (patterns with one token masked), DUEL under any order (one path through the table), the exact ELBO (a weighted sum over the table), and Monte Carlo ELBO at any K with any number of seeds (patterns sampled from the table). Assumption to confirm in the pilot: Dream's shifted outputs are valid under arbitrary mask patterns, not only those its own sampler produces.

**Correctness tests (before any full run)**
- GPT-2 and RoBERTa on BLiMP against published numbers (tests the harness).
- The mean of the DUEL likelihood over all unmasking orders equals the exact ELBO. Tested first on a synthetic table, with no GPU.
- PLL and DUEL from the direct code match the table on short sentences.
- Monte Carlo ELBO converges to the exact ELBO as K grows.
- Our ELBO matches LLaDA's official `get_log_likelihood.py` on the same inputs, and our DUEL matches the reference implementation on LLaDA.

**Noise floors**
- Seed noise (ELBO only): flip rate between runs that differ only in seed, as a curve over K. On short sentences the curve comes from the table, and the exact ELBO is its zero-noise end.
- Numeric noise (all methods): flip rate between BF16 and float32, and between batch sizes. Measured once so far (LLaDA, 300 short pairs): 0–4 of 300 judgments for PLL, left-to-right and the exact ELBO; in float32, batch size changes a score by at most 0.00015 nats.
- Margin: for every pair and method, score(good) − score(bad) is saved. A cross-method flip counts as real only when both margins exceed the noise floor of their method.

**Measures**
- Accuracy per paradigm and per method, with bootstrap 95% confidence intervals.
- Flip rate: share of pairs where two methods give opposite judgments, reported raw and after the margin filter.
- Agreement between methods (Cohen's κ).
- Paired tests per paradigm (McNemar, Holm-corrected).
- RQ1b: regression of "flipped or not" on the pair properties listed in §4.
- RQ1c: stability of the method ranking across phenomenon groups and across the two diffusion models.

**Saved output (fixed before any full run)**
- Per sentence: token ids and the start token.
- Short sentences: the full conditional table.
- Longer sentences: per-token log-probabilities for each method, the ELBO mask patterns, and the DUEL unmasking order.
- At the positions where the two sentences of a pair differ: also the log-probability of the other sentence's token.
- Per run: model, precision, batch size, seed and code commit.

## 6. What each outcome would mean

| Outcome | Conclusion |
| --- | --- |
| Cross-method flips ≈ seed noise | The choice of score does not matter for grammar evaluation. Recommend the cheapest method. |
| Flips well above noise, concentrated in a few paradigms | The choice matters for specific phenomena. Report which, and why. |
| Flips well above noise, spread evenly | Scores are unreliable in general. Report multiple scores as standard practice. |

All three are reportable.

## 7. Contributions (draft, to be revised after the pilot)

1. For 7–8B diffusion LLMs, a measurement of how often grammaticality judgments on minimal pairs change with the scoring method, separated from seed noise and numeric noise.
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

Update 2026-11-17: the server is a Slurm cluster with 80 GB H100 cards, so float32 (about 30 GB per model) also fits. The measured token length (median 9, mean 9.6) supports the "about 10 tokens" assumption. The conditional table for sentences of at most 8 tokens costs at most 256 forward passes per sentence.

Measured cost (T6, BF16, 12-token inputs, A100 80 GB): about 7 GPU-hours for Dream and 8 for LLaDA for full BLiMP at 200 passes per sentence, far under the 48-hour threshold, so everything runs on full BLiMP. The short-sentence table for LLaDA is about 1 more GPU-hour in BF16. If confidence-first runs in float32, it adds a few GPU-hours (float32 peaks at about 41 GB; its slowdown is not yet measured on a single card). Expected total: roughly 10–17 GPU-hours per diffusion model, not counting seed reruns of Monte Carlo ELBO for sentences too long for the table, which could double or triple it.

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
| Tier 1, conditional table at ≤ 8 tokens | Feasible if the speed test confirms the estimate | 43.9% of pairs, at most 256 passes per sentence |
| Tier 2, conditional table at 9–12 tokens | Tight. Realistic for the extension | Cost grows as 2^n. Decided after the speed test |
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
