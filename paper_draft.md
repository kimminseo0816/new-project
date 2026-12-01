# How Should We Score Diffusion Language Models on Minimal Pairs?

Interim paper draft · NLP Basics term project · 2026-12-01

**Status of every number in this draft.** All results come from the development subset (6,700 BLiMP pairs, 100 per paradigm). They are exploratory. The held-out run (60,300 pairs, both models) is in progress, and the final paper reports that run. Places that the held-out run will fill are marked **[held-out]**. Sources: `results/analysis_*/report.txt`; the record of every decision is `decision_log.md`.

## Abstract (interim)

Minimal-pair benchmarks test grammatical knowledge by asking whether a model gives a grammatical sentence a higher score than its ungrammatical twin. For an autoregressive model the score is the sentence probability. A masked diffusion language model fills tokens in any order, so several different quantities can play that role: a Monte Carlo ELBO, a pseudo-log-likelihood (PLL), and exact likelihoods along one unmasking order (DUEL). We score two 7–8B diffusion models, LLaDA and Dream, on BLiMP with these scores and ask whether the choice changes the verdict. On development data it does. PLL and left-to-right DUEL give opposite judgments on 12–21% of equal-length pairs, and more than half of those disagreements are not near-ties. The accuracy order is the same in both models, in every context setting and at every sentence length we tried: PLL, then the ELBO, then the two DUEL orders. For sentences of at most 8 tokens we compute every masked conditional, which gives the exact ELBO and the likelihood under every unmasking order: all orders agree on only 11–22% of pairs. Two things besides the score also move judgments by a comparable amount: the tokens placed around the sentence, and, for the Monte Carlo ELBO at its default sample count, the random seed. Two expected effects did not survive a control for the mix of paradigms: disagreement does not grow with sentence length, and it does not depend on where in the sentence the pair differs.

## 1. Introduction

A model "knows" a grammatical contrast, in the minimal-pair sense, if it prefers *The cats are sleeping* to *The cats is sleeping*. The preference is read from a score. Autoregressive models have one natural score. Masked language models do not have a sentence probability, and for them the choice of pseudo-log-likelihood variant is known to change BLiMP results (Salazar et al. 2020; Kauf & Ivanova 2023).

Large masked diffusion models (LLaDA, Dream) are now evaluated with likelihood-based scores on multiple-choice tasks, and the choice of score matters there (Turok et al. 2026). They have not been evaluated on minimal pairs. Their situation differs from both earlier cases: a diffusion model defines a likelihood, but one that depends on the order in which tokens are revealed, and the usual estimate of it is stochastic.

The question of this paper is practical. If a researcher wants to say that a diffusion model has or lacks some piece of grammatical knowledge, does the conclusion depend on the score? If so, by how much, compared with noise, and which score should be used?

**Contributions (interim wording)**

1. The first minimal-pair evaluation of 7–8B diffusion language models, with five scores on the same pairs.
2. A measurement of how often the scores disagree on a pair, separated from seed noise and numerical noise, on two models.
3. Exact order sensitivity on short sentences: the full table of masked conditionals gives the likelihood under every unmasking order and a noise-free ELBO to test the estimates against.
4. Two further sources of variation that a user of these scores has to control: the context tokens around the sentence, and the sampler and sample count of the Monte Carlo ELBO (including a bias in the mask-count sampler of LLaDA's released likelihood script).
5. Two negative results: apparent effects of sentence length and of the position of the differing token are explained by the mix of paradigms.
6. A recommendation on which score to use. **[held-out]**

## 2. Background and related work

**Minimal pairs.** Targeted syntactic evaluation compares model scores on sentence pairs that differ in one grammatical property (Linzen et al. 2016; Marvin & Linzen 2018). BLiMP (Warstadt et al. 2020) has 67 paradigms of 1,000 pairs. Acceptability judgments from language models are known to shift with preceding context (Sinha et al. 2023), and probability-based evaluation is preferred over prompting for this purpose (Hu & Levy 2023).

**Scoring masked models.** PLL sums the log-probability of each token with only that token masked (Salazar et al. 2020). It is not a likelihood and it favours multi-token words; variants that mask the rest of the word change BLiMP results for BERT-style models (Kauf & Ivanova 2023). This is the closest precedent for our question, for a different model class.

**Masked diffusion language models.** These models are trained to recover masked tokens at random masking rates (Austin et al. 2021; Sahoo et al. 2024; Ou et al. 2024). The training objective is an ELBO on the log-likelihood, estimated by Monte Carlo over random masks. LLaDA (Nie et al. 2025) is trained from scratch; Dream (Ye et al. 2025) is adapted from the autoregressive Qwen2.5-7B.

**Exact likelihood along an order.** DUEL (Turok et al. 2026) computes the exact likelihood under a deterministic unmasking rule, such as left-to-right or most-confident-first, and reports that scoring multiple-choice answers this way beats the ELBO on LLaDA-8B. Likelihoods of these models differ by order, by up to about 0.5 nats per token on LLaDA-2.1-mini (Yao 2026). Neither paper looks at pair-level judgments or linguistic benchmarks.

**Diffusion models on BLiMP.** Only small BabyLM-scale models, scored with PLL alone (Kosmopoulou et al. 2025; included in the comparison of Bazin et al. 2026).

**Gap.** No paper we found evaluates LLaDA or Dream on minimal pairs, or measures whether the score changes grammaticality judgments for diffusion models. Searches: 2026-11-16 (arXiv, ACL Anthology, GitHub) and 2026-12-01 (three web searches). A search cannot prove absence.

## 3. Hypotheses and where they stand

| | Hypothesis | Status on development data |
| --- | --- | --- |
| H1 | Different scores give opposite judgments on the same pair more often than noise explains. | Supported, both models. |
| H2 | The scores can be ranked by accuracy, and the ranking is stable. | Supported: PLL > ELBO > DUEL in both models, every context setting, short and long pairs. |
| H3 | Disagreement concentrates in particular phenomena. | Supported descriptively; the ranking of phenomena is only moderately stable between short and long pairs. |
| H4 | Judgments depend on the unmasking order. | Supported on sentences of at most 8 tokens. Not yet measured beyond that. |
| H5 | The Monte Carlo ELBO at common sample counts is noisy enough to change judgments. | Supported; worse on long pairs. |
| H6 | Disagreement is larger when the differing token is early (left-to-right scoring has not yet seen the right context). | Not supported. The raw effect disappears within paradigms. |
| H7 | Disagreement grows with sentence length. | Not supported. The raw difference is the mix of paradigms. |
| H8 (not planned) | The tokens placed around the sentence change judgments. | Supported, both models. |

## 4. Method

**Models.** LLaDA-8B-Base and Dream-v0-Base-7B. Qwen2.5-7B (left to right) is the autoregressive reference and Dream's parent. GPT-2 and RoBERTa validate the harness.

**Data.** BLiMP, 67,000 pairs. A development subset of 100 pairs per paradigm (6,700) was used for every design choice; the other 60,300 pairs are held out for the final numbers. Pairs fall into three groups by token count: equal length and at most 8 tokens (about 40% of the development subset), equal length and more than 8 (about 48%), unequal length (about 13%). Conclusions are drawn on equal-length pairs. Unequal-length pairs are reported separately (§5.7).

**Scores.** A pair is correct when score(good) > score(bad); ties count as wrong.

| Score | Definition | Model calls per sentence of n tokens |
| --- | --- | --- |
| PLL | Each token masked alone; sum of log-probabilities | n |
| ELBO, Monte Carlo | Mask count uniform on 1..n, then uniform positions; average of (n / count) × log-probabilities of the masked tokens over K draws | K (128 is the released default; we use 512) |
| ELBO, exact | The same expectation computed over all mask patterns | 2^n (n ≤ 8 only) |
| DUEL left-to-right | Exact log-likelihood revealing tokens left to right | n |
| DUEL confidence-first | Exact log-likelihood revealing the most confident position first | n, sequential |

**Conditional table.** For n ≤ 8 we run the model on all 2^n mask patterns of a sentence and store the log-probability of the true token at every masked position. Every score above is then read from the table. So is the likelihood under each of the n! unmasking orders, whose mean is the exact ELBO.

**Scoring rules.** One fixed token, `<|endoftext|>`, before and after every sentence in all three large models; it is never masked or scored. Batches hold sentences of one length, so there is no padding. The two sentences of an equal-length pair share their Monte Carlo masks. Dream reads the prediction for position *i* from the output at position *i* − 1, as its own sampler does. BF16 everywhere except confidence-first, which runs in float32 (§5.6).

**Noise.** Seed noise: the chance that two independent Monte Carlo estimates disagree on a pair. Numerical noise: judgments that change between BF16 and float32, or between two batchings. A disagreement between two scores is called robust when both margins exceed 0.5 nats (and, for the Monte Carlo ELBO, twice its standard error). The threshold was fixed before the held-out run; results at 0, 0.5, 1.0 and 2.0 nats are reported together. **[held-out]**

**Validation.** GPT-2 medium and RoBERTa reproduce three published BLiMP numbers within 0.1 points (82.59 / 85.48 / 86.66 against 82.6 / 85.4 / 86.7). Thirteen unit tests on a toy model with known conditionals. Our Monte Carlo estimate, driven by the sampler of LLaDA's official script, converges to the value the table predicts for that sampler. Scores computed directly agree with the table on short pairs (confidence-first in float32: identical judgments on all 2,671 and 2,532 pairs).

## 5. Results (development subset)

### 5.1 The scores rank the same way everywhere, and disagree pair by pair

Accuracy (%), equal-length pairs. Short = at most 8 tokens, long = more than 8.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Pairs | 2,671 | 3,195 | 2,532 | 3,268 |
| PLL | 90.6 | 81.1 | 87.2 | 79.6 |
| ELBO (exact on short: 88.1 / 84.5; 512 samples) | 87.8 | 78.3 | 84.4 | 76.2 |
| DUEL left-to-right | 84.0 | 73.1 | 81.1 | 73.2 |
| DUEL confidence-first | 85.2 | 72.8 | 81.3 | 69.8 |
| Qwen2.5-7B (reference) | 85.2 | 78.7 | 85.0 | 78.8 |

Pairs judged in opposite ways by two scores (%); in brackets, robust at 0.5 nats.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| PLL vs left-to-right | 11.9 (8.0) | 20.2 (13.9) | 14.6 (9.8) | 20.5 (14.8) |
| PLL vs ELBO | 7.3 (3.5) | 14.6 (8.6) | 9.1 (4.4) | 15.6 (8.8) |
| ELBO vs left-to-right | 9.4 (4.6) | 16.5 (9.4) | 11.7 (5.5) | 16.4 (8.7) |

The score that is not a likelihood is the most accurate, and the two exact likelihoods are the least. PLL vs left-to-right involves no sampling, so these flips are not seed noise; numerical noise for these scores is 0.3–1.9% (§5.6).

### 5.2 Unmasking order

Sentences of at most 8 tokens, all n! orders.

| | LLaDA | Dream |
| --- | --- | --- |
| Orders under which the grammatical sentence wins, mean | 84.9% | 79.9% |
| Pairs on which every order agrees | 22% | 11% |
| Pairs on which a majority of orders prefers the grammatical sentence | 88.3% | 84.2% |

Left-to-right and confidence-first are two points in this distribution. Confidence-first is almost never the left-to-right order (under 1% of sentences in the primary setting).

### 5.3 Monte Carlo ELBO noise

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Two seeds disagree, K = 32 | 8.7% | 19.9% | 11.5% | 20.4% |
| Two seeds disagree, K = 128 | 4.3% | 12.1% | 5.4% | 12.5% |

At the released default of 128 samples, about one judgment in eight on long pairs depends on the seed. Corrected for this noise, the disagreement between the ELBO and the other scores is unchanged (PLL vs ELBO on long pairs: 14.6 → 15.3% for LLaDA, 15.6 → 16.2% for Dream); the correction was checked against the exact ELBO on short pairs (within 1 point).

A separate issue: LLaDA's released likelihood script does not draw mask counts uniformly (for 8 tokens, even counts are three times as likely as odd ones) but weights samples as if it did. Its estimate converges to a value 1.2–1.9 nats below the ELBO at 8 tokens. We confirmed this by running the script. Equal-length pairs are barely affected (13 of 2,671 judgments), because both sentences get the same bias.

### 5.4 Context

Two settings that differ only in the tokens around the sentence give opposite judgments on a share of pairs comparable to the differences between scores.

| Opposite judgments between two settings | LLaDA (10 settings) | Dream (8 settings) |
| --- | --- | --- |
| Exact ELBO | 3–9% | 0.9–6.3% |
| PLL | 4–10% | 2.0–8.7% |
| Left-to-right | 7–16% | 2.9–13.8% |

With nothing around the sentence, LLaDA's predictions with all tokens masked are the same at every position. The accuracy order of the scores is the same in all 18 settings.

### 5.5 Where the scores disagree, and two effects that are not there

PLL vs left-to-right flips (%) by phenomenon, equal-length pairs.

| Phenomenon | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Anaphor agreement | 1.5 | – | 5.0 | – |
| Determiner–noun agreement | 5.5 | 3.9 | 8.0 | 5.3 |
| Subject–verb agreement | 7.4 | 17.8 | 15.0 | 24.1 |
| Argument structure | 12.4 | 15.2 | 15.1 | 16.8 |
| Island effects | 12.8 | 27.0 | 22.6 | 25.9 |
| NPI licensing | 17.5 | 24.9 | 17.0 | 22.2 |
| Quantifiers | 16.5 | 33.1 | 21.3 | 30.0 |
| Control / raising | 18.8 | 15.5 | 16.7 | 14.4 |
| Irregular forms | 19.7 | – | 11.2 | – |
| Binding | 25.0 | 18.5 | 27.0 | 18.2 |
| Filler–gap | – | 18.1 | – | 19.3 |
| Ellipsis | – | 14.8 | – | 25.9 |

(– = fewer than 20 pairs.) Local agreement is nearly immune; quantifiers, NPIs, islands and binding are where the choice of score matters most. Rank correlation of the per-phenomenon flip rate between short and long pairs: 0.40 (LLaDA), 0.52 (Dream).

**Sentence length.** Flips are more frequent on long pairs (20% against 12–15%), but long and short pairs come from different paradigms. Within the 18–20 paradigms that have at least 20 pairs of each kind, with the paradigm mix held fixed, the difference is +1.4 points for LLaDA (95% interval −2.0 to +4.9) and 0.0 for Dream (−3.7 to +3.9).

**Position.** On short pairs, flips are more frequent when the differing token is early (LLaDA: 15.5% in the first third, 6.2% in the last). But position is almost a property of the paradigm (7–8% of its variance is within paradigms). With paradigm means removed, the change in flip rate from sentence start to end goes from −15.0 to +2.8 points (LLaDA) and from −11.6 to −0.1 (Dream). BLiMP cannot separate position from phenomenon, so the explanation "left-to-right scoring has not yet seen the right context" remains untested.

### 5.6 Precision

Judgments that change between BF16 and float32, short pairs, primary setting.

| | LLaDA | Dream |
| --- | --- | --- |
| PLL | 0.3% | 1.1% |
| Exact ELBO | 0.3% | 0.9% |
| Left-to-right | 0.8% | 1.9% |
| Confidence-first | 4.0% | 8.3% |

Confidence-first follows an order chosen by comparing confidences, so rounding can send it down a different path; most of its changed judgments are not near-ties (77 of 106, 121 of 210 above 0.5 nats). It needs float32. For the other scores, changes above 0.5 nats are 0–1 pairs for LLaDA and 0–7 for Dream.

### 5.7 Pairs of unequal length

| Accuracy (%), scores compared as sums | Grammatical sentence longer | Ungrammatical sentence longer |
| --- | --- | --- |
| LLaDA PLL | 95.0 | 55.3 |
| LLaDA ELBO | 58.3 | 91.7 |
| LLaDA left-to-right | 57.6 | 88.7 |
| Dream PLL | 92.5 | 54.8 |
| Dream ELBO | 43.3 | 93.0 |
| Dream left-to-right | 50.3 | 90.2 |
| Qwen2.5-7B | 66.6–70.6 | 91.7 |

PLL prefers the longer sentence; the likelihood-type scores prefer the shorter one. This is why PLL disagrees with the others on about 40% of these pairs. Dividing by the token count makes every score prefer the longer sentence (gaps of 57–71 points). The two columns hold different paradigms, so part of each gap is not a length bias; the autoregressive reference shows a gap of 21–25 points.

### 5.8 Dream against its autoregressive parent

On the same 6,700 pairs Qwen2.5-7B scores 81.8%. Dream scores 81.1% with PLL, 78.9% with the ELBO, 76.3% left-to-right and 74.3% confidence-first, and judges 17–21% of pairs differently from Qwen. Per-paradigm accuracies correlate 0.85–0.93. Descriptive only: Dream was trained further, so no causal reading.

## 6. Discussion

**Takeaways**

1. A grammaticality claim about a diffusion model is a claim about a model and a score. On BLiMP the score changes 12–21% of pair judgments between PLL and left-to-right DUEL, and accuracy on a phenomenon group by more than 20 points (quantifiers on long pairs, LLaDA: 75.6% with PLL, 52.5% left-to-right).
2. The ranking is stable (PLL > ELBO > DUEL) across two models with different origins, 18 context settings and both length groups. The exact likelihoods are the least accurate grammaticality scores.
3. The order of unmasking is not a detail: on short sentences most pairs can be won or lost depending on the order.
4. The Monte Carlo ELBO needs more samples than the default for pair-level use, and released code can carry sampler bias.
5. Context tokens are a second free choice of about the same weight as the score. They should be fixed on grounds other than accuracy, and reported.
6. BLiMP confounds phenomenon with sentence length and with the position of the critical token. Effects of either should not be read off raw breakdowns.

**Which score? (provisional, decided on the held-out run)** PLL is the most accurate, deterministic and as cheap as any. Against it: it is not a likelihood, and on unequal-length pairs it prefers the longer sentence. The ELBO is second, but unstable at K = 128. Confidence-first is the least accurate on long pairs and needs float32. The decision rule is fixed in `test_plan_2026-12-01.md`: a score is recommended if it ranks first with a confidence interval excluding zero, in both models and in at least 9 of 12 phenomenon groups, and its re-measurement flip rate is at most 2%.

**Why would a non-likelihood win?** Not answered here. One reading: PLL asks the model about one token with the whole sentence visible, the condition closest to low-noise training, while the DUEL orders score tokens in heavily masked states. The saved tables hold, for every mask pattern, the probability of the grammatical and the ungrammatical token at the differing position, so this can be tested directly by masking the left or the right context. Planned if time allows.

## 7. Limitations

- Development data only, so far. Design choices (context, precision, threshold) were made on it.
- Two diffusion models, one benchmark, English.
- Exact ELBO and the order analysis stop at 8 tokens.
- The 512-sample ELBO on long pairs still has a standard error of about 0.5 nats on the margin.
- The paradigm-controlled comparisons use 18–20 of 67 paradigms.
- The length and position controls show that BLiMP cannot separate these factors, not that the factors have no effect.
- Dream's shifted read-out under arbitrary masks was checked indirectly (random-mask probabilities and table accuracy), not against the authors' code.
- Figures from other papers were read with a summarising tool and must be checked against the PDFs before citing.

## 8. Still to do

- [ ] Held-out run, both models (in progress), and all tables above on it.
- [ ] Sensitivity table for the margin threshold; per-model noise next to it.
- [ ] Recommendation by the fixed rule.
- [ ] Optional: critical-token analysis from the tables; sampled unmasking orders on long sentences.
- [ ] Figures: accuracy by score and model; flip matrix; distribution of the share of orders won; seed noise against K.

## References

Status: **A** = listed in the project notes and checked on 2026-11-16 or 2026-12-01; **B** = added from memory for this draft, title and venue to be checked before citing.

**Minimal pairs and scoring**
- Warstadt et al. 2020. BLiMP: The Benchmark of Linguistic Minimal Pairs for English. TACL. https://arxiv.org/abs/1912.00582 (A)
- Linzen, Dupoux & Goldberg 2016. Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies. TACL. (B)
- Marvin & Linzen 2018. Targeted Syntactic Evaluation of Language Models. EMNLP. https://arxiv.org/abs/1808.09031 (B)
- Goldberg 2019. Assessing BERT's Syntactic Abilities. https://arxiv.org/abs/1901.05287 (B)
- Salazar et al. 2020. Masked Language Model Scoring. ACL. https://arxiv.org/abs/1910.14659 (B)
- Kauf & Ivanova 2023. A Better Way to Do Masked Language Model Scoring. ACL. https://arxiv.org/abs/2305.10588 (A)
- Sinha et al. 2023. Language Model Acceptability Judgements Are Not Always Robust to Context. ACL. https://arxiv.org/abs/2212.08979 (B)
- Hu & Levy 2023. Prompting Is Not a Substitute for Probability Measurements in Large Language Models. EMNLP. https://arxiv.org/abs/2305.13264 (B)
- FreqBLiMP 2026. https://arxiv.org/abs/2609.07153 (A; BLiMP numbers for Qwen2.5-7B)

**Masked diffusion language models**
- Austin et al. 2021. Structured Denoising Diffusion Models in Discrete State-Spaces. NeurIPS. https://arxiv.org/abs/2107.03006 (B)
- Sahoo et al. 2024. Simple and Effective Masked Diffusion Language Models. NeurIPS. https://arxiv.org/abs/2406.07524 (B)
- Ou et al. 2024. Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data. https://arxiv.org/abs/2406.03736 (B)
- Nie et al. 2025. Large Language Diffusion Models (LLaDA). https://arxiv.org/abs/2502.09992 (B for the arXiv number; model card: https://huggingface.co/GSAI-ML/LLaDA-8B-Base)
- Ye et al. 2025. Dream 7B. https://arxiv.org/abs/2508.15487 (A)
- Gong et al. 2025. Scaling Diffusion Language Models via Adaptation from Autoregressive Models. ICLR. (B)
- Improved Large Language Diffusion Models (iLLaDA) 2026. https://arxiv.org/abs/2606.25331 (A)
- Qwen Team 2024. Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115 (B)

**Likelihood, order and scoring in diffusion models**
- Turok, De Sa & Kuleshov 2026. DUEL: Exact Likelihood for Masked Diffusion via Deterministic Unmasking. https://arxiv.org/abs/2603.01367 (A)
- Yao 2026. Decoding in Order-Agnostic Language Models: Chain-Rule Deviation and Uniform Spreading. https://arxiv.org/abs/2606.00997 (A)
- DiffScore: Text Evaluation Beyond Autoregressive Likelihood 2026. https://arxiv.org/abs/2605.11601 (A)
- What Gets Unmasked First? 2026. https://arxiv.org/abs/2605.31564 (A)
- Parallelism and Generation Order in Masked Diffusion Language Models 2026. https://arxiv.org/abs/2601.15593 (A)
- Where-to-Unmask 2026. https://arxiv.org/abs/2602.09501 (A, found 2026-12-01; abstract only)
- Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models 2026. https://arxiv.org/abs/2606.23567 (A, found 2026-12-01; abstract only)

**Diffusion models on linguistic and other evaluations**
- Kosmopoulou et al. 2025. Masked Diffusion Language Models with Frequency-Informed Training. BabyLM. https://aclanthology.org/2025.babylm-main.38.pdf (A)
- Bazin et al. 2026. A Retrospective Analysis on the Use of LLMs to Study Infant Syntax Learning. https://arxiv.org/abs/2609.26539 (A)
- Guo & Tan 2026. Lost in Diffusion. Findings of ACL. https://aclanthology.org/2026.findings-acl.882/ (A)
- Bertolani et al. 2026. Diffusion Language Models: An Experimental Analysis. https://arxiv.org/abs/2606.19475 (A)
- Xu & Cai 2026. Diagnosing Subword Boundary Conflicts in DLMs. Findings of EMNLP. (A; no link recorded)

**Baselines**
- Radford et al. 2019. Language Models are Unsupervised Multitask Learners (GPT-2). (B)
- Liu et al. 2019. RoBERTa. https://arxiv.org/abs/1907.11692 (B)
