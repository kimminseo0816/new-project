# How Should We Score Diffusion Language Models on Minimal Pairs?

Paper draft · NLP Basics term project · 2026-12-04

**Status of every number in this draft.** The held-out run is done (60,300 BLiMP pairs, both models; analysed 2026-12-04). Numbers are held-out numbers unless marked *(development)*. Three things were measured only on the development subset (6,700 pairs) and are marked so: the comparison of context settings (§5.4), BF16 against float32 for the exact ELBO (§5.6), and the run of LLaDA's official likelihood script (§5.3). BF16 against float32 for PLL and left-to-right was measured on 20,100 held-out pairs of every length (§5.6), and the within-paradigm control for position on all held-out pairs (§5.5). Sampled unmasking orders on long sentences were measured on 6,700 held-out pairs (§5.2). Where held-out and development disagree, both are given. Sources: `results/analysis_*_test/report.txt` (held-out) and `results/analysis_*/report.txt` (development); the record of every decision is `decision_log.md`.

## Abstract

Minimal-pair benchmarks test grammatical knowledge by asking whether a model gives a grammatical sentence a higher score than its ungrammatical twin. For an autoregressive model the score is the sentence probability. A masked diffusion language model fills tokens in any order, so several different quantities can play that role: a Monte Carlo ELBO, a pseudo-log-likelihood (PLL), and exact likelihoods along one unmasking order (DUEL). We score two 7–8B diffusion models, LLaDA and Dream, on BLiMP with these scores and ask whether the choice changes the verdict. It does. On 60,300 held-out pairs, PLL and left-to-right DUEL give opposite judgments on 12–20% of equal-length pairs, and about two thirds of those disagreements are not near-ties. The accuracy order is the same in both models and at both sentence lengths: PLL, then the ELBO, then the two DUEL orders; on development data it was also the same in every context setting. For sentences of at most 8 tokens we compute every masked conditional, which gives the exact ELBO and the likelihood under every unmasking order: all orders agree on only 11–23% of pairs. On longer sentences, 32 sampled orders split a third of the pairs. Two things besides the score also move judgments by a comparable amount: the tokens placed around the sentence (development data), and, for the Monte Carlo ELBO at its default sample count, the random seed. Most of the apparent effect of sentence length is the mix of paradigms; with the mix held fixed a small increase in disagreement remains, clear for LLaDA and not for Dream. By a rule fixed before the held-out run, we recommend PLL for equal-length minimal pairs. It should not be used to compare sentences of different length. On pairs that differ in one token, the reason is visible directly: the grammaticality signal sits at the differing token, and the model judges that token correctly 87–91% of the time when it sees the whole sentence, 73% when it sees only the left context, and at chance with nothing visible. PLL's judgment follows that one full-context term; the likelihood-type scores also judge the token in heavily masked states.

## 1. Introduction

A model "knows" a grammatical contrast, in the minimal-pair sense, if it prefers *The cats are sleeping* to *The cats is sleeping*. The preference is read from a score. Autoregressive models have one natural score. Masked language models do not have a sentence probability, and for them the choice of pseudo-log-likelihood variant is known to change BLiMP results (Salazar et al. 2020; Kauf & Ivanova 2023).

Large masked diffusion models (LLaDA, Dream) are now evaluated with likelihood-based scores on multiple-choice tasks, and the choice of score matters there (Turok et al. 2026). They have not been evaluated on minimal pairs. Their situation differs from both earlier cases: a diffusion model defines a likelihood, but one that depends on the order in which tokens are revealed, and the usual estimate of it is stochastic.

The question of this paper is practical. If a researcher wants to say that a diffusion model has or lacks some piece of grammatical knowledge, does the conclusion depend on the score? If so, by how much, compared with noise, and which score should be used?

**Contributions**

1. The first minimal-pair evaluation of 7–8B diffusion language models, with five scores on the same pairs.
2. A measurement of how often the scores disagree on a pair, separated from seed noise and numerical noise, on two models.
3. Exact order sensitivity on short sentences: the full table of masked conditionals gives the likelihood under every unmasking order and a noise-free ELBO to test the estimates against.
4. Two further sources of variation that a user of these scores has to control: the context tokens around the sentence, and the sampler and sample count of the Monte Carlo ELBO (including a bias in the mask-count sampler of LLaDA's released likelihood script).
5. A control for the mix of paradigms: most of the apparent effect of sentence length, and on short pairs all of the apparent effect of the position of the differing token, comes from which paradigms are long or early.
6. A recommendation on which score to use, by a rule fixed before the held-out run: PLL, for equal-length pairs.
7. An explanation of the ranking from the critical token: with only one token differing, both sentences give the model the same input once that token is masked, so the model's preference at the critical token can be read in every context (whole sentence, left only, right only, nothing) and each score's margin can be split into the critical term and the terms of the tokens that see it.

## 2. Background and related work

**Minimal pairs.** Targeted syntactic evaluation compares model scores on sentence pairs that differ in one grammatical property (Linzen et al. 2016; Marvin & Linzen 2018). BLiMP (Warstadt et al. 2020) has 67 paradigms of 1,000 pairs. Acceptability judgments from language models are known to shift with preceding context (Sinha et al. 2023), and probability-based evaluation is preferred over prompting for this purpose (Hu & Levy 2023).

**Scoring masked models.** PLL sums the log-probability of each token with only that token masked (Salazar et al. 2020). It is not a likelihood and it favours multi-token words; variants that mask the rest of the word change BLiMP results for BERT-style models (Kauf & Ivanova 2023). This is the closest precedent for our question, for a different model class.

**Masked diffusion language models.** These models are trained to recover masked tokens at random masking rates (Austin et al. 2021; Sahoo et al. 2024; Ou et al. 2024). The training objective is an ELBO on the log-likelihood, estimated by Monte Carlo over random masks. LLaDA (Nie et al. 2025) is trained from scratch; Dream (Ye et al. 2025) is adapted from the autoregressive Qwen2.5-7B.

**Exact likelihood along an order.** DUEL (Turok et al. 2026) computes the exact likelihood under a deterministic unmasking rule, such as left-to-right or most-confident-first, and reports that scoring multiple-choice answers this way beats the ELBO on LLaDA-8B. Likelihoods of these models differ by order, by up to about 0.5 nats per token on LLaDA-2.1-mini (Yao 2026). Neither paper looks at pair-level judgments or linguistic benchmarks.

**Diffusion models on BLiMP.** Only small BabyLM-scale models, scored with PLL alone (Kosmopoulou et al. 2025; included in the comparison of Bazin et al. 2026).

**Gap.** No paper we found evaluates LLaDA or Dream on minimal pairs, or measures whether the score changes grammaticality judgments for diffusion models. Searches: 2026-11-16 (arXiv, ACL Anthology, GitHub) and 2026-12-01 (three web searches). A search cannot prove absence.

## 3. Hypotheses and where they stand

| | Hypothesis | Status (held-out unless marked) |
| --- | --- | --- |
| H1 | Different scores give opposite judgments on the same pair more often than noise explains. | Supported, both models. |
| H2 | The scores can be ranked by accuracy, and the ranking is stable. | Supported: PLL > ELBO > DUEL in both models, on short and long pairs. PLL is the best score in 10 (LLaDA) and 9 (Dream) of 12 phenomenon groups; the ELBO is ahead on binding and anaphor agreement, and on quantifiers for Dream. Every context setting: development only. |
| H3 | Disagreement concentrates in particular phenomena. | Supported. The ranking of phenomena agrees between short and long pairs (rank correlation 0.69 and 0.70; development had 0.40 and 0.52). |
| H4 | Judgments depend on the unmasking order. | Supported. Exactly on sentences of at most 8 tokens (all n! orders); on longer sentences with 32 sampled orders per sentence (6,700 held-out pairs), where a third of the pairs are split between 25% and 75% of orders. |
| H5 | The Monte Carlo ELBO at common sample counts is noisy enough to change judgments. | Supported; worse on long pairs. |
| H6 | Disagreement is larger when the differing token is early (left-to-right scoring has not yet seen the right context). | Partly. As a pattern in the flips: not supported on short pairs, where the raw effect disappears within paradigms; a weak trend on long pairs. As a mechanism: supported at the critical token, which left-to-right judges from the left context only and gets right 11–17 points less often at every position (§5.9); the tokens after it recover much of the loss. |
| H7 | Disagreement grows with sentence length. | Partly supported. With the paradigm mix fixed, a small increase remains: PLL vs ELBO in both models, PLL vs left-to-right in LLaDA only. Development data could not detect it. |
| H8 (not planned) | The tokens placed around the sentence change judgments. | Supported, both models (development only). |

## 4. Method

**Models.** LLaDA-8B-Base and Dream-v0-Base-7B. Qwen2.5-7B (left to right) is the autoregressive reference and Dream's parent. GPT-2 and RoBERTa validate the harness.

**Data.** BLiMP, 67,000 pairs. A development subset of 100 pairs per paradigm (6,700) was used for every design choice; the other 60,300 pairs were held out for the final numbers. Pairs fall into three groups by token count: equal length and at most 8 tokens (40% of the held-out pairs for LLaDA's tokenizer, 38% for Dream's), equal length and more than 8 (48% and 49%), unequal length (13%). Conclusions are drawn on equal-length pairs. Unequal-length pairs are reported separately (§5.7). Six held-out pairs have two identical sentences in BLiMP; they count as wrong for every score.

**Scores.** A pair is correct when score(good) > score(bad); ties count as wrong.

| Score | Definition | Model calls per sentence of n tokens |
| --- | --- | --- |
| PLL | Each token masked alone; sum of log-probabilities | n |
| ELBO, Monte Carlo | Mask count uniform on 1..n, then uniform positions; average of (n / count) × log-probabilities of the masked tokens over K draws | K (128 is the released default; we use 512) |
| ELBO, exact | The same expectation computed over all mask patterns | 2^n (n ≤ 8 only) |
| DUEL left-to-right | Exact log-likelihood revealing tokens left to right | n |
| DUEL confidence-first | Exact log-likelihood revealing the most confident position first | n, sequential |

The mean sentence length on equal-length held-out pairs is 9.5 tokens with LLaDA's tokenizer and 9.6 with Dream's.

**Conditional table.** For n ≤ 8 we run the model on all 2^n mask patterns of a sentence and store the log-probability of the true token at every masked position. Every score above is then read from the table. So is the likelihood under each of the n! unmasking orders, whose mean is the exact ELBO.

**Scoring rules.** One fixed token, `<|endoftext|>`, before and after every sentence in all three large models; it is never masked or scored. Batches hold sentences of one length, so there is no padding. The two sentences of an equal-length pair share their Monte Carlo masks. Dream reads the prediction for position *i* from the output at position *i* − 1, as its own sampler does. BF16 everywhere except confidence-first, which runs in float32 (§5.6).

**Noise.** Seed noise: the chance that two independent Monte Carlo estimates disagree on a pair. Numerical noise: judgments that change between BF16 and float32, or between two batchings. A disagreement between two scores is called robust when both margins exceed 0.5 nats (and, for the Monte Carlo ELBO, twice its standard error). The threshold was fixed before the held-out run; results at 0, 0.5, 1.0 and 2.0 nats are reported together (§5.1).

**Fixed before the held-out run.** The scoring code, the length groups, the threshold, the restriction of conclusions to equal-length pairs, and the recommendation rule (§6). The script that applies the rule was written after the held-out scoring finished and before its results were analysed.

**Validation.** GPT-2 medium and RoBERTa reproduce three published BLiMP numbers within 0.1 points (82.59 / 85.48 / 86.66 against 82.6 / 85.4 / 86.7). Thirteen unit tests on a toy model with known conditionals. Our Monte Carlo estimate, driven by the sampler of LLaDA's official script, converges to the value the table predicts for that sampler *(development)*. Scores computed directly agree with the table on short pairs: on held-out data PLL judgments differ on 1 of 23,972 (LLaDA) and 1 of 22,801 (Dream) pairs and left-to-right on 3 and 7; confidence-first in float32 gave identical judgments on all 2,671 and 2,532 development pairs.

## 5. Results (held-out pairs unless marked)

### 5.1 The scores rank the same way in both models, and disagree pair by pair

Accuracy (%), equal-length pairs. Short = at most 8 tokens, long = more than 8.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Pairs | 23,972 | 28,790 | 22,801 | 29,395 |
| PLL | 90.2 | 82.0 | 87.5 | 80.7 |
| ELBO (512 samples; exact on short: 87.4 / 84.2) | 87.3 | 79.3 | 83.9 | 78.4 |
| DUEL left-to-right | 83.0 | 75.1 | 80.9 | 75.4 |
| DUEL confidence-first | 83.9 | 74.0 | 80.1 | 72.5 |
| Qwen2.5-7B (reference) | 85.1 | 80.2 | 85.1 | 80.4 |

Development numbers were within 1.3 points on short pairs and within 2.7 points on long pairs (the largest move: Dream confidence-first on long pairs, 69.8 on development data).

Pairs judged in opposite ways by two scores (%); in brackets, robust at 0.5 nats.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| PLL vs left-to-right | 12.5 (8.5) | 19.8 (13.8) | 14.6 (9.7) | 20.2 (14.3) |
| PLL vs ELBO | 7.3 (3.1) | 14.4 (5.1) | 8.7 (3.5) | 14.9 (5.4) |
| ELBO vs left-to-right | 10.0 (4.2) | 16.2 (5.4) | 12.2 (5.2) | 15.5 (4.9) |

(The interim draft's brackets for the two ELBO rows did not apply the standard-error condition; without it the held-out values are 3.9 / 8.4 / 4.4 / 8.9 and 5.0 / 8.8 / 6.1 / 8.1.)

The score that is not a likelihood is the most accurate, and the two exact likelihoods are the least. PLL vs left-to-right involves no sampling, so these flips are not seed noise; numerical noise for these scores is 0.3–1.9% (§5.6).

PLL vs left-to-right flips (%) by margin threshold in nats (both margins above it).

| | 0 | 0.5 | 1.0 | 2.0 |
| --- | --- | --- | --- | --- |
| LLaDA short | 12.5 | 8.5 | 5.6 | 2.5 |
| LLaDA long | 19.8 | 13.8 | 9.1 | 3.7 |
| Dream short | 14.6 | 9.7 | 6.1 | 2.3 |
| Dream long | 20.2 | 14.3 | 9.6 | 4.2 |

The disagreement shrinks with the threshold and does not vanish. For comparison, precision alone changed 0–1 judgments above 0.5 nats for LLaDA and 0–7 for Dream on the development short pairs (§5.6). The full table for all score pairs is in `results/analysis_recommend_<model>_test/threshold_sensitivity.csv`.

### 5.2 Unmasking order

Sentences of at most 8 tokens, all n! orders.

| | LLaDA | Dream |
| --- | --- | --- |
| Orders under which the grammatical sentence wins, mean | 84.1% | 79.6% |
| Pairs on which every order agrees | 23% | 11% |
| Pairs on which a majority of orders prefers the grammatical sentence | 87.2% | 83.9% |

Left-to-right and confidence-first are two points in this distribution. Confidence-first is almost never the left-to-right order (0.2% and 0.1% of sentences).

**Longer sentences: 32 sampled orders.** Beyond 8 tokens the table is out of reach, so we computed the exact likelihood under 32 random unmasking orders per sentence (the two sentences of a pair share their orders), on 6,700 held-out pairs (100 per paradigm, drawn from the held-out set; 5,874 and 5,804 of them have equal length). Validation on the short pairs of that sample: the same 32 orders read from the table give the same share of orders won on 100% (LLaDA) and 99.3% (Dream) of pairs, and the mean share won matches the mean over all n! orders (84.6% against 84.6%, 79.9% against 80.0%; correlation 0.99 and 0.98 per pair). Thirty-two orders overstate how often all orders agree (51% against 23% for LLaDA), so "all 32 agree" is an upper bound.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Equal-length pairs | 2,659 | 3,215 | 2,506 | 3,298 |
| Orders under which the grammatical sentence wins, mean | 84.6% | 74.5% | 80.0% | 72.9% |
| Pairs on which all 32 orders agree (upper bound) | 50.8% | 27.8% | 33.8% | 21.4% |
| Pairs split between 25% and 75% of orders | 15.8% | 32.5% | 22.4% | 34.9% |
| Pairs on which most orders prefer the grammatical sentence | 87.0% | 78.7% | 82.9% | 78.4% |

Order dependence does not go away on long sentences: a third of the long pairs can be won or lost depending on the order. The lower mean share on long sentences is mostly the mix of paradigms, as for the other length effects (§5.5). Within paradigms (33 and 34 paradigms with at least 10 short and 10 long pairs, bootstrap over paradigms) the mean share drops by 1.8 [−4.0, +0.4] and 1.3 [−3.6, +0.9] points, while the share of pairs on which all 32 orders agree drops by 7.7 [−12.1, −3.6] and 4.7 [−8.3, −1.1] points: on long sentences the orders scatter more around a similar mean. Agreement with the majority of orders is highest for the ELBO, which is the mean over orders (94–97%), then PLL (86–93%), left-to-right (84–90%) and confidence-first (83–91%). Source: `results/analysis_orders_<model>_test/report.txt`.

### 5.3 Monte Carlo ELBO noise

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Two seeds disagree, K = 32 | 9.4% | 19.7% | 11.3% | 20.3% |
| Two seeds disagree, K = 128 | 4.7% | 11.7% | 5.7% | 12.0% |

At the released default of 128 samples, about one judgment in eight on long pairs depends on the seed. Corrected for this noise, the disagreement between the ELBO and the other scores is unchanged (PLL vs ELBO on long pairs: 14.4 → 15.1% for LLaDA, 14.9 → 15.6% for Dream); the correction was checked against the exact ELBO on short pairs (within 1 point).

A separate issue: LLaDA's released likelihood script does not draw mask counts uniformly (for 8 tokens, even counts are three times as likely as odd ones) but weights samples as if it did. Its estimate converges to a value 1.2–1.9 nats below the ELBO at 8 tokens. We confirmed this by running the script *(development)*. Equal-length pairs are barely affected, because both sentences get the same bias: the bias predicted from the tables changes 129 of 23,972 held-out judgments (13 of 2,671 on development data).

### 5.4 Context (development only)

The held-out run used the primary setting alone, so this section rests on the development subset (short pairs). Two settings that differ only in the tokens around the sentence give opposite judgments on a share of pairs comparable to the differences between scores.

| Opposite judgments between two settings | LLaDA (10 settings) | Dream (8 settings) |
| --- | --- | --- |
| Exact ELBO | 3–9% | 0.9–6.3% |
| PLL | 4–10% | 2.0–8.7% |
| Left-to-right | 7–16% | 2.9–13.8% |

With nothing around the sentence, LLaDA's predictions with all tokens masked are the same at every position. The accuracy order of the scores is the same in all 18 settings.

### 5.5 Where the scores disagree, and what sentence length and position add

PLL vs left-to-right flips (%) by phenomenon, equal-length pairs.

| Phenomenon | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Anaphor agreement | 2.8 | 7.9* | 5.1 | 11.4* |
| Determiner–noun agreement | 4.7 | 6.3 | 8.7 | 7.2 |
| Subject–verb agreement | 8.5 | 20.2 | 14.3 | 22.4 |
| Argument structure | 15.0 | 15.9 | 17.9 | 18.6 |
| Island effects | 19.6 | 28.2 | 17.4 | 29.2 |
| NPI licensing | 17.1 | 24.4 | 21.6 | 24.3 |
| Quantifiers | 19.0 | 29.4 | 21.2 | 26.4 |
| Control / raising | 15.2 | 16.9 | 14.2 | 17.5 |
| Irregular forms | 15.6 | 20.0* | 9.7 | 1.5* |
| Binding | 22.0 | 17.8 | 21.2 | 17.4 |
| Filler–gap | 16.1 | 16.3 | 16.2 | 15.9 |
| Ellipsis | – | 13.9 | – | 21.7 |

(* = fewer than 100 pairs; – = no pairs.) Local agreement is nearly immune; quantifiers, NPIs, islands and binding are where the choice of score matters most. Rank correlation of the per-phenomenon flip rate between short and long pairs: 0.69 (LLaDA), 0.70 (Dream). On development data it was 0.40 and 0.52, from groups a tenth of the size.

**Sentence length.** Flips are more frequent on long pairs (20% against 12–15%), but long and short pairs come from different paradigms. Within the 50 paradigms that have at least 20 pairs of each kind, with the paradigm mix held fixed, the difference in PLL vs left-to-right flips is +2.6 points for LLaDA (95% interval +1.4 to +3.8) and +0.6 for Dream (−0.6 to +1.9). For PLL vs ELBO it is +2.1 (+1.2 to +2.9) and +1.7 (+0.8 to +2.7). So most of the raw gap is the mix of paradigms, and a small length effect remains, clear in LLaDA. The development subset (18–20 paradigms) gave +1.4 (−2.0 to +4.9) and 0.0 (−3.7 to +3.9) and could not detect it.

**Position.** On short pairs, flips are more frequent when the differing token is early (LLaDA: 16.2% in the first third, 7.8% in the last; Dream: 16.2% and 10.3%); on long pairs the difference is small (20.8% and 18.0%; 21.6% and 19.2%). But position is almost a property of the paradigm: only 7–8% of its variance lies within paradigms. We estimate the change in flip rate from the first to the last position by least squares, raw and with paradigm means removed, with 95% intervals from a bootstrap over paradigms.

| PLL vs left-to-right flips, change from start to end (points) | Raw | Within paradigm |
| --- | --- | --- |
| LLaDA short | −14.8 [−28.5, −1.9] | +2.3 [−9.6, +12.3] |
| LLaDA long | −7.8 [−19.5, +3.7] | −9.3 [−18.8, −1.2] |
| Dream short | −9.0 [−17.7, 0.0] | +7.0 [−12.4, +26.2] |
| Dream long | −6.9 [−17.8, +3.4] | −10.5 [−19.6, −1.5] |

On short pairs, where the raw effect is large, it vanishes within paradigms (development data gave the same: −15.0 → +2.8 for LLaDA, −11.6 → −0.1 for Dream). On long pairs a within-paradigm slope in the expected direction remains in both models, but it rests on small within-paradigm differences in position: by thirds of the sentence, with paradigm means removed, flip rates differ by less than one point, and left-to-right accuracy shows no slope whose interval excludes zero. BLiMP largely ties position to phenomenon, so the explanation "left-to-right scoring has not yet seen the right context" remains untested; at most there is weak evidence for it on long pairs.

### 5.6 Precision

Judgments that change between BF16 and float32, short pairs, primary setting *(development; no float32 table was run on held-out data)*.

| | LLaDA | Dream |
| --- | --- | --- |
| PLL | 0.3% | 1.1% |
| Exact ELBO | 0.3% | 0.9% |
| Left-to-right | 0.8% | 1.9% |
| Confidence-first | 4.0% | 8.3% |

Confidence-first follows an order chosen by comparing confidences, so rounding can send it down a different path; most of its changed judgments are not near-ties (77 of 106, 121 of 210 above 0.5 nats). It needs float32. For the other scores, changes above 0.5 nats are 0–1 pairs for LLaDA and 0–7 for Dream.

On held-out data confidence-first was scored in both precisions directly: judgments change on 4.4% of short and 5.1% of long pairs for LLaDA, and on 8.1% and 8.0% for Dream.

PLL and left-to-right were re-scored in float32 on 20,100 held-out pairs (300 per paradigm), which covers long pairs:

| Judgments changed, BF16 against float32 | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Pairs | 7,965 | 9,587 | 7,566 | 9,827 |
| PLL | 0.31% | 0.74% | 1.18% | 1.67% |
| Left-to-right | 0.65% | 0.99% | 1.32% | 1.52% |
| PLL changes with both margins above 0.5 nats | 1 | 0 | 8 | 21 |

Long pairs are a little more sensitive than short ones, and Dream more than LLaDA; accuracy moves by at most 0.2 points. BF16 is adequate for both scores at every length.

### 5.7 Pairs of unequal length

| Accuracy (%), scores compared as sums | Grammatical sentence longer | Ungrammatical sentence longer |
| --- | --- | --- |
| LLaDA PLL | 95.4 | 56.8 |
| LLaDA ELBO | 57.0 | 90.7 |
| LLaDA left-to-right | 56.8 | 87.8 |
| Dream PLL | 93.4 | 53.5 |
| Dream ELBO | 44.9 | 91.9 |
| Dream left-to-right | 50.2 | 91.0 |
| Qwen2.5-7B | 62.9–64.2 | 90.9–91.0 |

(7,538 pairs for LLaDA, 8,104 for Dream.) PLL prefers the longer sentence; the likelihood-type scores prefer the shorter one. This is why PLL disagrees with the others on 37–45% of these pairs. Dividing by the token count makes every score prefer the longer sentence (gaps of 53–70 points, Qwen included). The two columns hold different paradigms, so part of each gap is not a length bias; the autoregressive reference shows a gap of 27–28 points.

### 5.8 Dream against its autoregressive parent

On the 60,300 held-out pairs Qwen2.5-7B scores 82.1%. Dream scores 81.9% with PLL, 79.7% with the ELBO, 77.2% left-to-right and 75.1% confidence-first, and judges 16–21% of pairs differently from Qwen. Per-paradigm accuracies correlate 0.91–0.95. Descriptive only: Dream was trained further, so no causal reading.

### 5.9 Why PLL wins: the critical token

Pairs whose sentences have the same length and differ at exactly one position *c* (36,060 held-out pairs for LLaDA, 35,710 for Dream, about 69% of equal-length pairs). When *c* is masked, the two sentences give the model the same input, so the log-probability of the grammatical against the ungrammatical token at *c* is the model's preference in that context (`scripts/analyze_critical.py`).

The critical token in different contexts (conditional tables, at most 8 tokens):

| The model sees | LLaDA, grammatical token preferred | Dream | The term of |
| --- | --- | --- | --- |
| The whole sentence | 90.6% | 87.2% | PLL |
| Left context only | 72.7% | 73.5% | DUEL left-to-right |
| Right context only | 67.7% | 63.4% | |
| Nothing | 50.7% | 51.0% | |

The share rises steadily with the number of visible tokens (8-token sentences: 49% → 90% for LLaDA, 53% → 87% for Dream). The left context alone is right while the whole sentence is wrong on only 1.9% and 3.0% of pairs; the reverse happens on 19.8% and 16.7%. Anaphor agreement is the one group where the left context suffices: the antecedent is on the left, the left context alone gives 99% and 96%, and the right context alone is below chance (36% and 28%).

Each score's margin split into the critical term, the terms before *c* and the terms after *c* (direct runs, every length):

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| PLL, critical term alone correct | 90.6 | 80.7 | 87.2 | 81.2 |
| PLL judgment has the sign of its critical term | 93.2 | 87.1 | 91.0 | 87.2 |
| ELBO (512 samples), critical term alone correct | 81.7 | 73.9 | 77.7 | 72.6 |
| Left-to-right, critical term alone correct | 72.7 | 68.6 | 73.5 | 70.1 |
| Left-to-right, terms after *c* alone correct | 70.4 | 66.5 | 69.7 | 66.2 |
| Left-to-right, whole margin correct | 87.6 | 79.9 | 84.3 | 79.2 |
| Pairs where PLL and left-to-right disagree: PLL right | 76.5 | 65.4 | 75.8 | 63.5 |

(Left-to-right terms before *c* are zero, as they must be: exactly zero on 99.3–99.4% of pairs, the rest BF16 batching noise.)

So PLL's judgment is, in effect, the model's full-context judgment of the critical token. The ELBO averages that judgment over all masking levels, including heavily masked states where it is near chance; left-to-right takes it from the left context only and recovers part of the loss through the tokens that come after *c* and see it. This links §5.5: at the critical token the cost of missing the right context is 11–17 points at every position with paradigm means removed, but because later tokens compensate, it leaves only a weak trace in the flip rates by position.

## 6. Discussion

**Takeaways**

1. A grammaticality claim about a diffusion model is a claim about a model and a score. On BLiMP the score changes 12–20% of pair judgments between PLL and left-to-right DUEL, and accuracy on a phenomenon group by more than 20 points (quantifiers on long pairs, LLaDA: 78.1% with PLL, 57.0% left-to-right).
2. The ranking is stable (PLL > ELBO > DUEL) across two models with different origins and both length groups, and on development data across 18 context settings. The exact likelihoods are the least accurate grammaticality scores.
3. The order of unmasking is not a detail: on short sentences most pairs can be won or lost depending on the order, and on long sentences a third of the pairs are split between 25% and 75% of sampled orders.
4. The Monte Carlo ELBO needs more samples than the default for pair-level use, and released code can carry sampler bias.
5. Context tokens are a second free choice of about the same weight as the score (development data). They should be fixed on grounds other than accuracy, and reported.
6. BLiMP confounds phenomenon with sentence length and with the position of the critical token. Raw breakdowns overstate the effect of length about threefold for LLaDA (7.3 points raw, 2.6 with the mix fixed).

**Which score?** The rule was fixed in `test_plan_2026-12-01.md` before the held-out run: a score is recommended if, on equal-length held-out pairs, it ranks first by paradigm-mean accuracy with a confidence interval excluding zero against every other score, in both models and in at least 9 of 12 phenomenon groups (C1), and its re-measurement flip rate is at most 2% (C2). Cost is reported without a pass mark (C3).

| | LLaDA | Dream |
| --- | --- | --- |
| Paradigm-mean accuracy: PLL / ELBO / left-to-right / confidence-first | 85.8 / 82.9 / 78.7 / 78.6 | 83.5 / 80.5 / 77.6 / 75.5 |
| PLL minus the next score (ELBO), 95% interval | +2.8 [+2.5, +3.1] | +2.9 [+2.6, +3.2] |
| Phenomenon groups where PLL is best | 10 of 12 | 9 of 12 |
| C1 for PLL | pass | pass |
| Re-measurement flips, worst case: PLL / left-to-right / confidence-first | 0.7% / 1.0% / 0.0% | 1.7% / 1.9% / 0.0% |
| Re-measurement flips: ELBO, long pairs, K = 512 / 128 | 6.1% / 11.7% | 6.3% / 12.0% |
| C2 for PLL | pass | pass |
| Model calls per sentence | PLL n; DUEL n; ELBO K | same |

Both models give the same verdict, so by the rule **we recommend PLL for equal-length minimal pairs.** The rule also asks for the conditions to be stated:

- On unequal-length pairs compared as sums PLL prefers the longer sentence (§5.7); the recommendation does not cover them.
- PLL is not a likelihood.
- PLL is not the best score everywhere: the ELBO is more accurate on binding and anaphor agreement in both models and on quantifiers in Dream. Dream meets the 9-group requirement exactly.
- The pass on C2 rests on batching (held-out short pairs, 0.00%) and on BF16 against float32 (held-out pairs of every length and development short pairs). The worst case for PLL is Dream's long pairs at 1.67%, close to the 2% limit.
- The rule is read as "best score in at least 9 groups". If it required the full order of all four scores in 9 groups, neither model would meet it (4 and 7 groups).

The Monte Carlo ELBO is second in accuracy and fails C2 at both sample counts. Confidence-first is the least accurate on long pairs and needs float32.

**Why does a non-likelihood win?** Because a minimal pair puts the grammaticality signal at one token, and a masked diffusion model judges that token best when it sees the whole sentence (§5.9). PLL asks exactly that question; the likelihoods answer it in part from masked states. This is a statement about pair judgments, not about likelihood as a quantity: the exact likelihoods remain the right tool where a probability is needed. The analysis is correlational and limited to one-token pairs; it does not look inside the model.

## 7. Limitations

- Design choices (context, precision, threshold) were made on the development subset; the numbers above are from the held-out pairs except where marked. The context comparison, the precision comparison for the exact ELBO and the run of the official script exist only for development data.
- Two diffusion models, one benchmark, English.
- Exact ELBO and the exact order analysis stop at 8 tokens. Beyond that, orders are sampled (32 per sentence) on 6,700 of the held-out pairs only.
- The 512-sample ELBO on long pairs still has a standard error of about 0.5 nats on the margin.
- The paradigm-controlled comparisons use 50 of 67 paradigms.
- The length and position controls show that BLiMP confounds these factors with the phenomenon. The length effect that remains is small and model-dependent; the position effect that remains on long pairs is weak and rests on little within-paradigm variation.
- The recommendation depends on the reading of the rule given in §6, and for Dream it passes at the limit.
- The agreement between the direct code and the table on held-out data (0.00–0.03%) is much closer than on development data (0.4–1.4%). Both held-out runs were on the same GPU type; we have not checked whether that is the reason.
- Dream's shifted read-out under arbitrary masks was checked indirectly (random-mask probabilities and table accuracy), not against the authors' code.
- Figures from other papers were read with a summarising tool and must be checked against the PDFs before citing.

## 8. Still to do

- [x] Held-out run, both models, and the tables above on it (2026-12-04).
- [x] Sensitivity table for the margin threshold; per-model noise next to it (§5.1, §5.6).
- [x] Recommendation by the fixed rule (§6).
- [ ] Confirm the reading of criterion C1 (Dream passes with exactly 9 groups).
- [x] Repeat the within-paradigm position check on held-out data (§5.5).
- [x] Measure PLL and left-to-right precision noise on long pairs (§5.6).
- [x] Critical-token analysis (§5.9).
- [x] Sampled unmasking orders on long sentences (§5.2; jobs 447781 and 447782, 2026-12-05).
- Experiments frozen on 2026-12-05; what remains is writing.
- [ ] Figures: accuracy by score and model; flip matrix; distribution of the share of orders won; seed noise against K.
- [ ] Check the references marked B and the figures quoted from other papers.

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
