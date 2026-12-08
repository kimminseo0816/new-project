# Decision Log: Diffusion LM Minimal-Pair Scoring Project

Course: NLP Basics term project · Base document: `diffusion_minimal_pair_plan_review.md`

Each entry: date · what was decided or found · why · status (DECIDED / PENDING / FINDING).

---

## 2026-11-16 · Session 1: Planning and data search

### Today's scope (DECIDED)
Finish the planning phase and the data-search phase today, in this order:
1. Is the topic good (novelty, contribution, conference potential)?
2. Can it be done in 2 months?
3. Is public data available? (If not, talk to the professor.)
4. Fix the timeline and phases (which experiment must be done by when).

### Step 1: Novelty check

**FINDING: the gap is still open as of 2026-11-16.** Searched again today and confirmed the base document's conclusion:
- No paper evaluates 7–8B diffusion LLMs (LLaDA, Dream) on BLiMP or minimal pairs.
- DUEL v3 (arXiv 2603.01367, revised 2026-11-04): full text checked. There is no BLiMP, minimal pair, or acceptability evaluation. "Grammaticality" appears only inside the LLM-judge prompt. Its multiple-choice tasks are MuTual, LogiQA, LSAT-RC, PIQA, LSAT-LR and HellaSwag. Its scoring rules are ELBO (MC=128), DUEL greedy-confidence and DUEL left-to-right, so the same rule set as our plan.
- EMNLP 2026 Findings "Diagnosing Subword Boundary Conflicts in DLMs" (Xu & Cai): about Dream and LLaDA, but on generation errors in sentence simplification. Not a competitor, but a possible citation on Dream's subword behavior.
- The only diffusion + BLiMP work is still the 30M BabyLM models (Kosmopoulou et al. 2025).

**FINDING: the threat is DUEL's group, not an unknown paper.** They have code, LLaDA support, and the same scoring rules, and they already moved from perplexity to multiple-choice. One BLiMP table would take them a few days. A contribution that is only "accuracy per scoring method" can be scooped. Pair-level and linguistic analysis cannot be scooped as easily.

**Assessment of contribution strength**

| Component | Strength | Note |
| --- | --- | --- |
| Accuracy table per scoring method | Weak | Expected result. Easiest to scoop. |
| RQ1a: cross-method flips vs seed-noise flips | Medium | Needed for any claim. Cheap. |
| RQ1b: which pairs and phenomena flip (critical token position, distance, subword count) | Strong | Nobody has done this. Real linguistic content. |
| RQ1c: which scoring to use (recommendation) | Medium–Strong | Answers the title. Practical value. |
| RQ2: Qwen2.5 → Dream comparison | Weak–Medium | Confounded by further training. Descriptive only. |
| RQ3: unmasking order vs grammaticality | Strongest, riskiest | Unique to diffusion. May come out null if Dream's confidence-first ≈ L2R. |

**Venue realism (my assessment, not yet a decision)**
- Course project: already more than enough with RQ1 + RQ2.
- Workshop (BlackboxNLP, CoNLL-adjacent, or an ACL/EMNLP workshop): realistic with RQ1a–c + RQ3.
- ARR Findings short paper: possible if RQ1b or RQ3 gives a clear, explainable pattern.
- Main conference long paper: unlikely in 2 months with this scope.

### Decisions so far
- **DECIDED · Target:** course project first. A workshop submission is a bonus if results allow, not a requirement. → Scope must guarantee a complete course result, with workshop-level parts as optional extensions.
- **DECIDED · Contribution sentences:** do not adopt §5 as written. Rewrite them after the RQ set is settled.
- **PENDING · RQ set:** the user asked for a plain explanation of the RQs before choosing. Explanation and recommendation given in chat (tiered structure, below).

### Step 1 verdict (FINDING)
Asked directly whether the proposal is novel and suited for research. Answer: yes, with a ceiling.
- For: verified gap; the paper type has a precedent (Kauf & Ivanova, ACL 2023); every outcome is reportable; inference only.
- Against: headline result is predictable; scoop risk from the DUEL group; ELBO, PLL and DUEL measure different quantities, so the framing must be "which quantity should serve as the grammaticality score", not "which is the true probability".
- Level: strong course project, plausible workshop paper, not a main-conference paper at this scope.

**DECIDED (by the user's go-ahead): proceed with this topic.** Proposal written to `proposal.md` (Draft 1) with the tiered RQ structure below.

**PENDING · Proposed addition (Claude's suggestion, needs the user's approval):** exhaustive-order analysis on short sentences. For n ≤ about 10–12 tokens, compute all 2^n masked conditionals to get the exact likelihood under every unmasking order. Must first check the full text of the Chain-Rule Deviation paper (only its abstract was checked).

### Facts verified today for later steps (FINDING)
- DUEL repo: minimal reference implementation, Apache-2.0, LLaDA-8B-Instruct example only, "full code coming soon". Rules implemented: LeftToRight, Confidence, Margin, ConfidenceThreshold, KLASS, Block. Other models need a wrapper where position l predicts token l. Dream is not supported out of the box.
- Dream-v0-Base-7B: on Hugging Face, Apache-2.0, BF16. LLaDA-8B-Base: on Hugging Face, MIT, BF16.
- BLiMP: `nyu-mll/blimp` on Hugging Face, CC-BY-4.0, 67 configs × 1,000 rows.
- Not yet verified: Qwen2.5-7B base availability and license; whether Dream's logits are shifted by one position.

### RQ structure (adopted in proposal Draft 1)
- **Tier 1 (must have, course-complete):** RQ1a (do scoring methods disagree more than random noise?) + RQ1c (which method should people use?) + Qwen baseline numbers.
- **Tier 2 (should have, makes it workshop-worthy):** RQ1b (where and why do they disagree?).
- **Tier 3 (stretch, decided by a week-1 pilot):** RQ3 (unmasking order). RQ2 kept as a short descriptive side result, because Qwen is run anyway.

### Step 2: Feasibility

**Constraints given by the user (DECIDED)**
- GPU: lab or school server (exact card and memory not yet known).
- Course deadline: mid-December 2026, about 4 weeks from today. Note: the original brief said "2 months". Working assumption: weeks 1–4 are the course phase, and mid-December to mid-January is the optional workshop extension.
- Solo. The user states they can put in a very large amount of time.
- Some experience with PyTorch and Hugging Face.

**FINDING: feasible.** Details in `proposal.md` §9.
- Compute: about 15–40 GPU-hours per diffusion model for full BLiMP with all 6 scores (rough estimate, not measured). ELBO is about 80% of the cost. Needs a 24 GB card.
- Tier 1: feasible by mid-December with margin.
- Tier 2 RQ1b: feasible by mid-December if the Dream wrapper works within week 2.
- Exhaustive orders and RQ3: extension phase, unless ahead of schedule. RQ3 data comes free from the confidence-first DUEL run.
- Verified: Dream shifts logits one position to the right (`generation_utils.py`), so it needs a wrapper for the DUEL reference code. Qwen2.5-7B base is on Hugging Face, Apache-2.0, 7.61B parameters.

**DECIDED (design rule):** every run saves per-pair, per-token log-probabilities and the unmasking order, so RQ1b and RQ3 need no reruns.

**Fallbacks (DECIDED):**
- Dream wrapper not working by end of week 2 → LLaDA becomes the main model, Dream is dropped or deferred.
- Server slower than assumed → ELBO K = 128 on a subset (200 pairs per paradigm) only.

**PENDING**
- [x] User: check the server's GPU model, memory, and whether jobs queue (`nvidia-smi`). → Done 2026-11-17: Slurm cluster, 80 GB H100 cards. See Session 2.
- [x] User: approve or reject the exhaustive-order addition. → Approved, see below.
- [x] Step 3 remaining checks: BLiMP token-length distribution, share of same-token-count pairs. (Chain-Rule Deviation full text: done, see below.) → Done 2026-11-17 with the Qwen tokenizer. See Session 2.

### Exhaustive-order analysis (DECIDED)
- **DECIDED: include it.** The user approved the exhaustive-order analysis. It is now RQ1d in `proposal.md` (Tier 2).
- **FINDING: prior-work check passed.** The Chain-Rule Deviation paper (arXiv 2606.00997) compares a few named reveal orders with one random seed, on 128-token C4 continuations with LLaDA-2.1-mini. It has no exhaustive enumeration, no sentence-pair comparison and no linguistic benchmark. The main text was checked; the last part of the appendix was not read.
- Scheduling stays as assessed in Step 2: tight for mid-December, realistic for the extension, unless the token-length check shows most BLiMP sentences are short enough to make it cheap.

### Korean plain-language explainer (DECIDED)
- The user asked for an easy explanation of the research in Korean. Written to `research_explained_ko.md`.
- Note: the local machine has no `datasets` or `transformers` installed, so the BLiMP token-length check has to run on the server or after installing them locally.

### Step 3: Data download

**DONE: BLiMP downloaded.** `data/blimp/` holds all 67 paradigm files (parquet, one per paradigm) plus the README, 3.9 MB in total, from `nyu-mll/blimp` on Hugging Face. Every file's size matches the Hugging Face listing. Contents not yet opened (reading parquet needs `pyarrow` or `pandas`, not installed on the Mac).

**FINDING: storage check for the model checkpoints (this Mac).**
- Free disk: about 67 GB of 494 GB (86% used).
- Exact download sizes: Dream-v0-Base-7B 15.24 GB, LLaDA-8B-Base 16.04 GB, Qwen2.5-7B 15.24 GB. Total 46.5 GB. GPT-2 and RoBERTa-base weights are about 0.5 GB each.
- The three large models would fit, leaving about 20 GB free.
- But the Mac is an M2 with 16 GB of memory, and each model is 15–16 GB of weights, so they cannot be run here. They have to be on the GPU server.

**NOT DONE: large checkpoints were not downloaded.** Reported to the user instead, because downloading 46.5 GB to a machine that cannot run them would nearly fill the disk for no use.

**PENDING**
- [x] User: decide where the large checkpoints go (recommended: download directly on the GPU server). → On the server, downloaded 2026-11-17. See Session 2.
- [ ] User: decide whether to download GPT-2 and RoBERTa-base to the Mac for local code development (about 1 GB).

### Plan for 2026-11-17 (DECIDED)
- **DECIDED:** the large checkpoints are downloaded on the GPU server, not the Mac. The user will do this on 2026-11-17.
- Written for that day: `test_plan_2026-11-17.md` (tests T0–T6 with pass criteria and a results table) and five scripts in `scripts/` (`common.py`, `download.py`, `token_stats.py`, `smoke_test.py`, `throughput.py`).
- The scripts are syntax-checked only. They were written without a GPU and have not run against the real models.

**FINDING (verified from the official sources today)**
- Dream README pins `transformers==4.46.2` and `torch==2.5.1` and asks for a GPU with at least 20 GB. LLaDA README pins `transformers==4.38.2`. → **DECIDED:** two Python environments on the server (`dream` for Dream, Qwen, GPT-2, RoBERTa; `llada` for LLaDA).
- Mask token ids: Dream 151666 (`<|mask|>`), LLaDA 126336. Both are in the models' `config.json`.
- Dream's `forward()` takes `input_ids`, `attention_mask`, `position_ids` and returns `.logits`; attention is bidirectional when no mask is passed.
- LLaDA's official `get_log_likelihood.py` is an ELBO estimator (Monte Carlo, default 128 samples) and can be the starting point for our ELBO code.

**Thresholds set in the test plan (DECIDED)**
- Speed test result ≤ 48 GPU-hours per diffusion model → full BLiMP for everything. 48–120 → ELBO K = 128 on 200 pairs per paradigm. Above 120 → everything on the subset.

**PENDING**
- [ ] Results of T1–T6 from the server.
- [ ] Step 4 (week-by-week timeline) is not written yet. It depends on the T6 speed numbers, but a provisional version can be drafted before them.

---

## 2026-11-17 · Session 2: Server setup, downloads, plan review

### Server (FINDING)
- The project was cloned from GitHub to `/mnt/home/minseo/new-project` on the lab cluster (this replaces the rsync in T0).
- The cluster uses Slurm. GPU nodes: DGX H100 (8 × 80 GB per node) in partition `h100`, plus an A100 partition. CPU-only jobs are allowed. NVIDIA driver 580.
- Compute nodes can reach Hugging Face and PyPI. Nothing is downloaded on the login node.
- `HF_HOME` is the shared lab cache `/mnt/cepheid/cache/huggingface` (38 TB free on 2026-11-17).
- There is no conda. Environments are built with `uv` (Python 3.11).

### T2 and T3 (DONE)
- Slurm job 389162 (`scripts/slurm/download.sbatch`, CPU-only, 6 min 58 s, exit code 0) built `~/envs/dream` (torch 2.5.1+cu124, transformers 4.46.2) and `~/envs/llada` (torch 2.5.1+cu124, transformers 4.38.2), then ran `download.py`.
- Size check PASS for all five: gpt2 0.55 GB, roberta 0.50 GB, qwen 15.24 GB, dream 15.24 GB, llada 16.04 GB. Qwen2.5-7B was already in the shared cache. No incomplete files and no broken links in the cache.
- Not checked: `torch.cuda.is_available()` (the job had no GPU; T5 covers it), and file checksums (the check compares sizes).
- BLiMP was not re-downloaded. It is in git under `data/blimp`, and a re-download would add an untracked `data/blimp/.cache` folder.

### BLiMP measurements (FINDING)
Qwen2.5 tokenizer, no special tokens, all 67,000 pairs. Dream and LLaDA tokenizers are still to run (T4).

| Measurement | Result |
| --- | --- |
| Tokens per sentence | min 3, median 9, mean 9.59, 90th percentile 15, 99th percentile 20, max 30 |
| Pairs with equal token count | 86.6% |
| Paradigms under 50% equal token count | `drop_argument` 42%, `intransitive` 46%, `expletive_it_object_raising` 31%, `principle_A_domain_3` 42% |
| Pairs with both sentences ≤ 6 / 7 / 8 / 9 / 10 / 12 / 14 tokens | 16.0% / 29.9% / 43.9% / 57.6% / 68.5% / 82.1% / 89.2% |
| Pairs that differ by exactly one word | 65.2% |
| Pairs that differ by word order only | 4.4% (3 paradigms) |
| Pairs that differ in the first word | 11.9% (8 paradigms, nearly every pair) |
| Equal-length pairs with exactly one differing token position | 68.5% |
| Paradigms flagged `one_prefix_method` / `two_prefix_method` | 20 / 20 of 67 |

### Plan review: six design weak points and their fixes (DECIDED, approved by the user)
All are written into `proposal.md` Draft 2 (§4, §5, §9).

1. **The noise baseline only covered ELBO.** PLL and DUEL are deterministic, so seed noise says nothing about a PLL-vs-DUEL flip, and the ELBO seed-flip rate shrinks as K grows. → Three numbers are reported separately: seed noise (ELBO, as a curve over K), numeric noise, and cross-method flips. Every pair and method saves its margin score(good) − score(bad). A flip counts as real only when both margins exceed the noise floor of their method. K = 32 and K = 128 count as one method at two noise levels, so there are five methods, not six.
2. **BF16 rounding may create flips.** BF16 keeps about 8 significant bits, so logits of size 8–32 are rounded in steps of about 0.06–0.125. This is arithmetic, not a measurement. → The pilot scores the same pairs in BF16 and float32, and at two batch sizes. If that flip rate is not small next to cross-method flips, runs use float32 (about 30 GB, fits the 80 GB cards). Ties count as wrong and are reported.
3. **"Critical token by diffing" does not work for all paradigms, and BLiMP has no licensor annotation.** → RQ1b runs on the one-word-difference pairs (65.2%). Licensor distance is limited to determiner–noun, subject–verb, anaphor and NPI paradigms. Direction is tested with the `_1`/`_2` twin paradigms. The expectation that left-to-right and any-order scores diverge most there is a hypothesis.
4. **Restricting to equal-token-count pairs is a selection effect.** Milder than feared (86.6% remain), but four paradigms lose more than half their pairs. → Accuracy is reported on all pairs. Pair-level flips are reported on equal-length pairs with a per-paradigm coverage table, and on all pairs as a check. Unequal-length pairs use independent ELBO masks and are marked.
5. **First token and padding were undecided.** 11.9% of pairs differ in the first word, and the Qwen tokenizer has no BOS token. → One fixed start token for every model, every sentence token scored, the start token never masked or scored. Batches hold only sentences of the same token length, so there is no padding.
6. **No correctness test for the diffusion scores.** → The mean of the DUEL likelihood over all orders must equal the exact ELBO (tested on a synthetic table without a GPU). PLL and DUEL must match the conditional table on short sentences. Monte Carlo ELBO must converge to the exact value. Our ELBO is compared with LLaDA's official script, and our DUEL with the reference code on LLaDA.

### Conditional table (DECIDED)
- For a sentence of n tokens, compute the model output under all 2^n mask patterns once. PLL, DUEL under any order, the exact ELBO, and Monte Carlo ELBO at any K and any number of seeds are all read from it.
- **DECIDED:** the table for pairs with both sentences ≤ 8 tokens (43.9% of pairs, at most 256 passes per sentence) moves to Tier 1. The 9–12 token range stays in Tier 2 and is decided after the speed test.
- To confirm in the pilot: Dream's shifted outputs are valid under arbitrary mask patterns. The smoke test checks one pattern only.

### Scope fixes (DECIDED)
- RQ1c: a method is recommended only if its ranking holds across BLiMP's phenomenon groups (`linguistics_term`) and on both diffusion models. Otherwise the result is "no clear winner" with the cost table.
- Output format is fixed before any full run: token ids and start token per sentence; the full table for short sentences; per-token log-probabilities, ELBO mask patterns and DUEL order for longer ones; the other sentence's token log-probability at differing positions; model, precision, batch size, seed and code commit per run.

### Start tokens (FINDING, read from the downloaded files)

| Model | Tokenizer BOS | Config `bos_token_id` | Note |
| --- | --- | --- | --- |
| Dream | `<|beginoftext|>` (151665) | 151643 (`<|endoftext|>`) | The two disagree. Default tokenization adds neither. The smoke test tries both. |
| LLaDA | `<|startoftext|>` (126080) | none | Default tokenization adds no start token (checked with the tokenizer). The smoke test tries none and `<|startoftext|>`. |
| Qwen2.5-7B | none | 151643 (`<|endoftext|>`) | |
| GPT-2 | not in the tokenizer config | 50256 | |

Correction to the review: `smoke_test.py` would not have crashed for Dream, because its tokenizer defines a BOS token. The real issue is the disagreement above.

### Script changes (DONE, not yet run on a GPU)
- `scripts/common.py`: new `start_token_candidates()`.
- `scripts/smoke_test.py`: the Dream test tries each start-token candidate; the LLaDA test tries no start token and `<|startoftext|>`; the causal test puts a start token in front and scores the first sentence token (the old comment "token 1 is identical within a pair" was wrong).
- `scripts/slurm/download.sbatch`: new.

### Known gaps, not fixed today
- The test plan's T4–T6 commands are written for a single server. On this cluster they ran through `scripts/slurm/day1_tests.sbatch` instead; the commands in the test plan were left as written.
- The citations and what the cited papers contain were not re-checked in this session.

### T4–T6 results (FINDING)
Slurm job 389233 (`scripts/slurm/day1_tests.sbatch`), 16 min 34 s on one NVIDIA A100 80GB (node A100-Zebra; the H100 partition was full). All ten steps exited with code 0. Full log: `logs/day1-389233.log`. The results table in `test_plan_2026-11-17.md` is filled in.

T4, token statistics (`results/token_stats_*.json`):

| Tokenizer | Median / mean / max tokens | Equal-length pairs | Both ≤ 8 | Both ≤ 10 | Both ≤ 12 |
| --- | --- | --- | --- | --- | --- |
| Qwen | 9 / 9.59 / 30 | 86.6% | 43.9% | 68.5% | 82.1% |
| Dream | 9 / 9.59 / 30 | 86.6% | 43.9% | 68.5% | 82.1% |
| LLaDA | 9 / 9.43 / 30 | 87.5% | 46.0% | 70.0% | 82.8% |

Qwen and Dream are identical, as expected.

T5, smoke tests:

| Model | Result | Peak GPU memory | Load time |
| --- | --- | --- | --- |
| GPT-2 | PASS | 0.5 GB | 17 s |
| Qwen2.5-7B | PASS | 15.3 GB | 200 s |
| Dream | PASS | 15.3 GB | 199 s |
| LLaDA | PASS | 16.0 GB | 223 s |

- Dream's one-position shift is confirmed on the real model: with the shift the masked position gives " Paris" (0.999); without it the top token is the next one, "," (0.988).
- Both envs report `torch.cuda.is_available()` = True.
- The start-token question is not settled by this test. Both Dream candidates give the same top-5, and LLaDA gives " Paris" (1.0) with and without `<|startoftext|>`. One sentence cannot separate them.

T6, speed (12-token inputs, BF16, A100 80GB):

| Model | Sentences/s at batch 32 / 128 / 512 / 2048 | Estimate, full BLiMP, 200 passes per sentence |
| --- | --- | --- |
| Qwen2.5-7B | 810 / 989 / 1,071 / 1,096 | not estimated (one pass per sentence) |
| Dream | 804 / 975 / 1,053 / 1,086 | about 7 GPU-hours |
| LLaDA | 758 / 875 / 917 / 944 | about 8 GPU-hours |

- **DECIDED (by the threshold set on 2026-11-16):** both estimates are under 48 GPU-hours, so the plan is full BLiMP for everything, with no subset.
- The estimate does not include the conditional table or seed reruns, and it was measured on an A100, not an H100.
- `throughput.py` now also tries batch 2048. It is about 3% faster than 512.

### Scoring harness and conditional table: code and validation (DONE)
New files: `scripts/table.py` (reads PLL, DUEL under any order, exact ELBO and Monte Carlo ELBO from a conditional table; numpy only), `scripts/scoring.py` (runs the models: same-length batches, start token, float32 log-probabilities), `scripts/score_blimp.py` (command-line scorer with the fixed output format), `scripts/published.py` (reference numbers), `tests/test_table.py` (9 unit tests, no GPU), `scripts/slurm/validate.sbatch`. GPT-2 medium was added to `common.py` and downloaded (1.52 GB), because the published GPT-2 number is for the 345M model.

Slurm job 389700, 7 min 25 s on one H100 80GB, all steps exit code 0. Log: `logs/validate-389700.log`. Outputs: `results/runs/`.

**FINDING: the harness reproduces the published numbers.** Full BLiMP, overall accuracy = mean over the 67 paradigms.

| Model and score | Ours | Published | Largest gap in a category |
| --- | --- | --- | --- |
| GPT-2 medium, left-to-right, start token, no end token | 82.59% | 82.6% (Salazar et al. 2020) | 0.1 |
| GPT-2 medium, same with an end token scored | 82.21% | 82.6% | 1.6 |
| RoBERTa-base, PLL original | 85.48% | 85.4% (Salazar et al. 2020) | 0.4 |
| RoBERTa-base, PLL word-l2r | 86.66% | 86.7% (Kauf & Ivanova 2023) | 0.3 |
| GPT-2 (124M), left-to-right | 82.51% | no reference found | |

- The published GPT-2 number matches our rule (start token, no end token) in all 12 categories, and does not match when the end token is scored. This supports the start-token rule for causal models.
- The published numbers were read from the ar5iv HTML pages through an automatic page reader. Check them against the PDFs before quoting them.
- The 9 unit tests pass, including: the mean over all orders equals the exact ELBO; for a toy model with known probabilities every order and the exact ELBO return the true log-probability; the model code rebuilds the toy table exactly.

**Note added after the review below:** the "No start token" column is affected by a position symmetry in LLaDA (all positions get identical predictions when everything is masked). Its confidence-first numbers are not meaningful.

**FINDING (preliminary): first conditional tables on LLaDA.** 300 equal-length pairs of at most 8 tokens (random sample, seed 0, out of 26,643 eligible under the LLaDA tokenizer), BF16, 81,736 table rows in about 30 s. A sample of 300 gives about ±4.5 points on an accuracy, so none of this is a result yet.

| | No start token | With `<|startoftext|>` |
| --- | --- | --- |
| Accuracy: PLL | 87.3% | 86.3% |
| Accuracy: exact ELBO | 81.7% | 84.0% |
| Accuracy: DUEL left-to-right | 79.7% | 80.3% |
| Accuracy: DUEL confidence-first | 80.3% | 76.7% |
| Flip rate between the four scores above (range over the six pairs of scores) | 8.0–13.0% | 9.0–19.0% |
| Seed-flip rate of Monte Carlo ELBO, K = 32 / K = 128 | 11.1% / 5.5% | 12.2% / 6.8% |
| Monte Carlo ELBO vs exact ELBO, K = 32 / K = 128 | 8.0% / 4.0% | 8.9% / 5.1% |
| Pairs where every unmasking order picks the same winner | 16.0% | 7.7% |
| Mean share of orders in which the grammatical sentence wins | 79.8% | 79.5% |
| Spread of the log-likelihood across orders (median standard deviation per sentence) | 1.97 nats | 2.56 nats |
| Same score computed in batches of a different size: largest difference | 0.36 nats | 1.25 nats |
| Judgment flips caused by that difference (PLL, left-to-right) | 0 | 0 |

- Seed noise at K = 128 (about 5–7%) is close to the smallest cross-method flip rates (8–9%). This is the situation weak point 1 warned about: without the exact ELBO or a margin filter, the two cannot be separated.
- The order spread is large: for most pairs, some orders prefer the ungrammatical sentence.
- **Open problem: numeric noise.** PLL and left-to-right scores change by up to 0.36–1.25 nats when the same patterns are run in different batch sizes. The unit tests and a float32 RoBERTa dry run agree to 0.0001, so BF16 rounding is the likely cause, but this is not confirmed until the same sample is run in float32.
- The start token is not settled by this sample: it helps the exact ELBO, hurts confidence-first, and increases the numeric differences.
- Cost: the full short-sentence table for LLaDA (26,643 pairs) would be about 7.3M rows, under an hour on one H100 at the measured rate in BF16.

**PENDING**
- [x] Rerun the same 300-pair sample in float32 to confirm or rule out BF16 as the cause of the numeric differences. → Confirmed, see "Float32 rerun" below.
- [ ] Direct ELBO, PLL and DUEL code checked against LLaDA's official script and the DUEL reference code; then the Dream wrapper.
- [x] T4, T5, T6. → Done, see above.
- [ ] Choose the start token for Dream and for LLaDA. The T5 output does not separate the candidates, so this goes to the pilot.
- [ ] Step 4 (week-by-week timeline). Not touched in this session.

### Float32 rerun of the 300-pair LLaDA sample (FINDING)
Slurm job 389735 (`scripts/slurm/gpu.sbatch`, new: runs one scoring command on one GPU), 21 min 40 s on an A100 80GB, exit code 0. Outputs: `results/runs/table_llada_sample300_fp32__start-*`. Peak GPU memory 40.6 GB.

**BF16 rounding is confirmed as the cause of the numeric differences.** In float32 the same scores computed in different batch sizes agree to 0.00015 nats (BF16: 0.36 and 1.25 nats).

BF16 against float32, same 300 pairs:

| Score | Sentence score difference, median / max (no start token) | Judgments that flip, no start token | Judgments that flip, with `<|startoftext|>` |
| --- | --- | --- | --- |
| PLL | 0.08 / 1.54 nats | 2 of 300 | 2 of 300 |
| DUEL left-to-right | 0.08 / 1.19 nats | 3 of 300 | 4 of 300 |
| Exact ELBO | 0.02 / 0.24 nats | 0 of 300 | 2 of 300 |
| DUEL confidence-first | 1.53 / 10.67 nats | 30 of 300 | 12 of 300 |

- For PLL, left-to-right and the exact ELBO, BF16 flips about 1% of judgments. Cross-method flip rates in float32 are 7.7–17%, so numeric noise is roughly a tenth of the signal for these three.
- Confidence-first is the exception: BF16 flips 4–10% of its judgments. The order is chosen by the largest confidence, so small rounding differences change the whole path. In BF16 this score is not reliable.
- Float32 accuracies on the sample (no start token / with start token): PLL 86.7 / 86.3, exact ELBO 81.7 / 84.7, left-to-right 79.3 / 79.7, confidence-first 79.0 / 78.0. Seed-flip rates are unchanged (K = 128: 5.6% / 6.6%). The order statistics are unchanged (all orders agree on 15.7% / 7.3% of pairs).
- The start token is still not settled.
- Cost: the float32 run took 591–672 s per start-token setting against 27–30 s in BF16. The two runs were on different cards (A100 for float32, H100 for BF16), so this is not a clean speed ratio. A same-card measurement is needed before choosing.

### Precision for the full runs (PROVISIONAL since the review below; was DECIDED)
**Correction, same day:** the confidence-first evidence in this entry is confounded by the start token. See "Review of the day's work" below. The BF16 choice for the other scores stands; the float32 choice for confidence-first is to be re-tested once the start token is fixed.

Float32 everywhere was rejected as not worth the cost. The first rough figure of 100 GPU-hours or more per model was a guess from the cross-card comparison above, not a measurement.

| Part | Precision | Why | Rough cost per model |
| --- | --- | --- | --- |
| ELBO (Monte Carlo), both PLL variants, DUEL left-to-right | BF16 | BF16 flips about 1% of judgments or fewer, against cross-method flips of 8–17%. ELBO is about 80% of the compute and its seed noise (5–7% at K = 128) is far larger than its numeric noise (0–2 of 300). | about 7–8 GPU-hours (measured, T6) |
| Conditional table for short sentences | BF16 | The exact ELBO and the all-orders statistics barely moved between BF16 and float32. This replaces the earlier suggestion to run the table in float32. | about 1 GPU-hour (measured rate) |
| DUEL confidence-first | float32 | BF16 flips 4–10% of its judgments. It is cheap: about 10 of the 200 passes per sentence. | a few GPU-hours; under about 8 even if float32 is 20 times slower |

- The margin filter stays: a flip counts as real only when both margins exceed the numeric noise floor of their method.
- The 300-pair float32 sample is kept and reported as the measured numeric noise floor.
- Confidence-first values read from a BF16 table are not used as results. The float32 run is the result.

Limits of the evidence:
- One sample of 300 pairs, all of at most 8 tokens.
- LLaDA only. Dream has not been tested and may be more or less sensitive.
- The float32 slowdown has not been measured on a single card. It only affects the confidence-first cost, and is measured when that run happens.

**PENDING**
- [ ] Repeat the BF16-against-float32 check on Dream in the pilot.
- [ ] Measure the float32 slowdown on one card when confidence-first is run.

### Review of the day's work (FINDING)
The user asked whether the results are sound and whether we are moving too fast. A check of the saved tables found one decision resting on a confounded comparison, and several weak spots.

**1. Without a start token, LLaDA cannot tell positions apart when everything is masked.**
Evidence, from the saved 300-pair tables:

| | No start token | With `<|startoftext|>` |
| --- | --- | --- |
| All tokens masked: range of the model's confidence across positions (float32, median) | 0.00001 nats | 1.17 nats |
| First token visible: same range (float32, median) | 1.24 nats | 1.13 nats |
| Sentences whose confidence-first path hits an exact tie (BF16) | 69.3% | 0% |
| Sentences with the same confidence-first order in BF16 and float32 | 1.3% | 85.2% |
| Sentences with a top-2 confidence gap under 0.01 nats somewhere on the path (float32) | 100% | 5.8% |

- With every token masked and nothing in front, the input looks the same from every position, so the predictions are identical at every position. The first token that confidence-first reveals is then chosen by rounding. This is consistent with LLaDA using relative position encoding; that architectural reason was not checked in the model code, only the behaviour was measured.
- It also affects the other scores: the all-masked row of the table carries no position information without a start token.
- LLaDA's official `get_log_likelihood.py` (read today) never scores a bare sequence. It scores an answer given a visible prompt, and tokenizes with the tokenizer's defaults, which add no start token.

**2. Consequence for the precision decision.** The figure "BF16 flips 4–10% of confidence-first judgments" mixed two things. The 10% (30 of 300) is the no-start-token run, where the order is decided by rounding. With a start token it is 4% (12 of 300), with the same order in 85% of sentences. Float32 for confidence-first may still be right, but it has to be re-tested with the start token fixed. Even in float32 with a start token, 32% of sentences have a top-2 confidence gap under 0.05 nats somewhere on the path, so confidence-first is sensitive to small changes by its nature.

**3. Start token (RECOMMENDED, not yet confirmed by the user).** Use a start token for LLaDA (`<|startoftext|>`), on the ground of finding 1, not on accuracy. Choosing the start token by which gives the higher BLiMP accuracy would be tuning on the test data. For Dream a start token is required anyway; which of its two candidates is still open and must also be chosen on a ground other than accuracy.

**4. Other weak spots found in the review**
- Seed noise: the 5–7% seed-flip rate at K = 128 comes from our sampler, which draws the number of masked tokens independently per sample. LLaDA's official script spreads the mask counts evenly over each batch of 16 (stratified), which should have lower variance. Our figure probably overstates the noise of the official estimator.
- The 300-pair sample is narrow: 50 of 67 paradigms, sentences of at most 8 tokens, 4 pairs in one phenomenon group.
- LLaDA's scores are not validated. The harness was validated with GPT-2 and RoBERTa only. Our ELBO has not been compared with the official script.
- Dream is untested beyond one smoke-test sentence.
- Two rules in the proposal cannot be applied as written: "the margin exceeds the noise floor" has no number, and the RQ1c rule (ranking must hold in every phenomenon group and both models) would almost always give "no clear winner".
- Design choices (precision, start token) were made while looking at BLiMP results. A fixed development subset and a written analysis plan are needed before the full runs.
- The cost estimate of 10–17 GPU-hours per model excludes seed reruns for sentences too long for the table, which could double or triple it.
- The novelty claims and the cited papers' contents were taken from the 2026-11-16 notes and not re-verified. The published BLiMP numbers were read through an automatic page reader and not checked against the PDFs.
- Nothing from 2026-11-17 is committed.

**What stands**
- The harness reproduces three published BLiMP numbers (overall within 0.1 points).
- The table arithmetic is unit-tested.
- BF16 rounding causes the batch-size differences (float32 agrees to 0.00015 nats).
- For PLL, left-to-right and the exact ELBO, BF16 flips 0–4 of 300 judgments, in both start-token settings.

**PENDING**
- [ ] User: confirm the start token for LLaDA.
- [ ] Re-test confidence-first in BF16 against float32 with the start token fixed.
- [ ] Compare our LLaDA ELBO with the official script, and add its stratified sampler.
- [ ] Set aside a development subset of BLiMP and write the analysis plan with concrete thresholds (noise floor, RQ1c criterion).
- [ ] Choose Dream's start token on a ground other than accuracy.

### Start and end options for LLaDA: all ten combinations (FINDING)
The user asked to try every option and report all of them, rather than fix one in advance.

Setup: development subset (`data/splits/dev_pairs.csv`, new: 100 pairs per paradigm, seed 20261117, 6,700 pairs; the other 60,300 are held out). Of these, the 2,671 equal-length pairs of at most 8 tokens under the LLaDA tokenizer (56 paradigms). Conditional table, BF16. Slurm job 390707, 2 h 18 min on one A100 80GB, exit code 0. Runs: `results/runs/startopts_llada_dev__*`. Comparison: `scripts/compare_runs.py` (new) → `results/compare_startopts_llada_dev.json`. The prompt text is `Here is a sentence:` followed by a newline, an arbitrary choice.

Accuracy (%). One accuracy has a standard error of about 0.7 points.

| Before the sentence | After | PLL | Exact ELBO | DUEL left-to-right | DUEL confidence-first | All masked: confidence range across positions (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| nothing | nothing | 87.6 | 84.2 | 80.6 | 80.2 | 0.00 |
| nothing | `<|endoftext|>` | 89.5 | 86.8 | 82.0 | 82.5 | 0.37 |
| `<|startoftext|>` | nothing | 87.3 | 84.6 | 81.9 | 80.9 | 1.18 |
| `<|startoftext|>` | `<|endoftext|>` | 89.4 | 86.9 | 83.0 | 81.8 | 1.24 |
| `<|endoftext|>` | nothing | 89.7 | 87.1 | 82.6 | 83.1 | 0.77 |
| `<|endoftext|>` | `<|endoftext|>` | 90.6 | 88.1 | 84.1 | 85.5 | 0.67 |
| prompt | nothing | 89.3 | 88.1 | 84.1 | 83.6 | 2.36 |
| prompt | `<|endoftext|>` | 90.2 | 88.2 | 84.1 | 85.1 | 2.67 |
| `<|startoftext|>` + prompt | nothing | 88.7 | 87.7 | 83.8 | 83.3 | 2.12 |
| `<|startoftext|>` + prompt | `<|endoftext|>` | 89.5 | 88.0 | 84.2 | 85.3 | 3.23 |

Judgments that flip between two options (range over the 45 pairs of options), and pairs judged the same way under all ten:

| Score | Flips between two options | Same in all ten |
| --- | --- | --- |
| Exact ELBO | 2.5–8.6% | 85.6% |
| PLL | 4.2–9.8% | 81.5% |
| DUEL left-to-right | 7.1–16.1% | 66.3% |
| DUEL confidence-first | 9.2–17.5% | 58.9% |

- The ranking of the scores is the same under all ten options: PLL > exact ELBO > left-to-right ≈ confidence-first.
- An end token raises accuracy in almost every case (by 0 to 3 points).
- Highest accuracies: `<|endoftext|>` on both sides, prompt + end token, `<|startoftext|>` + prompt + end token. The differences among these three are within the error.
- Lowest: nothing at all, and `<|startoftext|>` alone. The option recommended earlier on principle (`<|startoftext|>`, no end token) is among the worst on accuracy. It does remove the position symmetry (range 1.18 against 0.00), but so does every other option.
- The choice of start and end changes judgments about as often as the choice of score does (cross-method flips were 8–17% on the 300-pair sample). This is a second source of variation that the project did not plan for.
- Monte Carlo ELBO seed-flip rate at K = 128: 4.4–5.7% across the options (our sampler, not the official stratified one).
- With an end token, confidence-first almost never follows the left-to-right order (0.0–0.3% of sentences); without one it does for 6–29%.

Limits: BF16 only, so the confidence-first column is unreliable (see the precision review); sentences of at most 8 tokens; 56 of 67 paradigms; development subset. No option has been run in float32 on this subset.

**DECIDED (2026-11-20, by the user's go-ahead): the primary setting for LLaDA is `<|endoftext|>` before and after the sentence.** Grounds: it is in the top accuracy group, it needs no arbitrary prompt text, and GPT-2 and Qwen use the same token as their start token. All ten options stay in the report as a robustness table. The choice was made on the development subset, so final numbers come from the held-out pairs.

---

## 2026-11-20 · Session 3: Interim analysis and validation runs

The user asked to run whatever can be run now, with interim analysis alongside.

### Qwen2.5-7B baseline (FINDING)
Slurm job 399303, full BLiMP, left-to-right, start token `<|endoftext|>`, BF16. **Overall 82.05%** (7 ties). Run: `results/runs/ar_qwen`. No published number was checked against it. For scale: GPT-2 medium scored 82.59% with the same harness.

### Interim analysis of the ten LLaDA settings (FINDING, exploratory)
`scripts/analyze_dev.py` (new), CPU job 399312, 33 s. Report and CSV files: `results/analysis_startopts_llada_dev/`. Data: 2,671 development pairs (equal length, at most 8 tokens), BF16. Unless stated, numbers are for the primary setting.

**Where the scores disagree**

| Phenomenon | Pairs | PLL | Exact ELBO | Left-to-right | PLL vs left-to-right flips |
| --- | --- | --- | --- | --- | --- |
| anaphor agreement | 199 | 99.5 | 100.0 | 99.0 | 1.5% |
| determiner–noun agreement | 587 | 99.0 | 97.3 | 94.7 | 5.3% |
| subject–verb agreement | 312 | 96.8 | 95.2 | 91.0 | 7.7% |
| argument structure | 379 | 87.9 | 83.9 | 83.6 | 12.7% |
| island effects | 265 | 92.8 | 86.8 | 82.6 | 13.2% |
| quantifiers | 158 | 67.1 | 65.8 | 54.4 | 16.5% |
| NPI licensing | 326 | 84.0 | 78.8 | 75.8 | 16.9% |
| control / raising | 69 | 76.8 | 71.0 | 78.3 | 18.8% |
| irregular forms | 188 | 98.4 | 98.4 | 80.3 | 20.2% |
| binding | 168 | 76.2 | 79.2 | 73.2 | 24.4% |
| all | 2,671 | 90.6 | 88.1 | 84.1 | 11.9% |

- Agreement phenomena barely depend on the score. Binding, irregular forms, control/raising, NPI licensing and quantifiers do.
- **Position of the differing token predicts the flips.** PLL vs left-to-right flips: 15.9% when the first differing token is in the first third of the sentence, 12.5% in the middle, 5.7% in the last third. Left-to-right accuracy is 76.9% / 85.9% / 91.4% in the three positions; PLL is 88.9% / 88.4% / 95.5%. A reading consistent with this: left-to-right must score the critical token before it has seen the words to its right. This is a hypothesis; no test of the mechanism was run.
- Pairs that differ in one token position flip less (9.8%) than pairs that differ in two (25.7%) or more (18.9%).
- Sentence length (3–8 tokens) makes little difference.

**Margins.** Median |margin|: PLL 7.4 nats, exact ELBO 3.5, left-to-right 3.4. Flips that survive a threshold on both margins:

| Scores | All flips | Both margins > 0.5 nats | Both > 1 nat |
| --- | --- | --- | --- |
| PLL vs exact ELBO | 6.5% | 3.4% | 1.6% |
| PLL vs left-to-right | 11.9% | 7.7% | 5.7% |
| Exact ELBO vs left-to-right | 8.9% | 4.4% | 2.6% |

Numeric (BF16) differences were typically 0.02–0.1 nats per sentence, so a 0.5-nat threshold is well above them. A sizeable share of the flips is not borderline.

**Cross-score flips are stable across the ten settings:** PLL vs exact ELBO 6.5–8.2%, PLL vs left-to-right 10.7–14.6%, exact ELBO vs left-to-right 8.9–11.8%.

**Seed noise of Monte Carlo ELBO (read from the tables, 20 seeds, shared masks within a pair)**

| K | Seed-flip rate, independent sampler | Seed-flip rate, official sampler | Flips against the exact ELBO, official sampler |
| --- | --- | --- | --- |
| 16 | 12.8% | 12.1% | 8.5% |
| 32 | 8.8% | 8.4% | 5.9% |
| 64 | 6.3% | 6.0% | 4.3% |
| 128 | 4.4% | 4.1% | 3.0% |
| 256 | 3.0% | 2.9% | 2.2% |
| 512 | 2.0% | 1.9% | 1.5% |

- The official sampler is only slightly less noisy than ours. The earlier worry that our figure overstated the noise was mostly unfounded.
- At the official default of K = 128, about 4% of judgments change with the seed, and 3% differ from the exact ELBO.

**Unmasking orders.** The grammatical sentence wins under 84.9% of orders on average. A majority of orders is right for 88.2% of pairs (the exact ELBO is right for 88.1%). All orders agree for 22.2% of pairs; for 11.7% of pairs most orders prefer the ungrammatical sentence.

**The end token's effect differs by phenomenon** (for example, left-to-right on irregular forms loses 10 points with it, and island effects gain 9). No pattern has been established.

### The official LLaDA sampler does not draw mask counts uniformly (FINDING; confirmed by running the official code, see the comparison entry below)
Source: `third_party/llada_official/get_log_likelihood.py`, copied unmodified from github.com/ML-GSAI/LLaDA at commit 9182493 (fetched on a compute node).

- The script sets the number of masked tokens in a batch of 16 with `round(linspace(k, k + 15·n/16, 16))`. `torch.round` rounds halves to the even number, so for most lengths some counts come up more often than others. For n = 8, even counts are three times as likely as odd ones (1.5 against 0.5 of the uniform rate). For n = 6 and 12 the skew is 1.125–1.25 against 0.75–0.875. Only multiples of 16 are exactly uniform.
- The estimator still weights each sample by n / (number masked), as if the counts were uniform. So it does not converge to the ELBO for these lengths.
- Size, computed exactly from the saved tables (primary setting): mean bias −1.51 nats per sentence at n = 8, −0.56 at n = 4, −0.26 at n = 6, and +0.08 to +0.16 at n = 3, 5, 7. Maximum 2.77 nats.
- For equal-length pairs the two sentences get nearly the same bias, so only 13 of 2,671 judgments change. For pairs of unequal length the bias would differ between the two sentences (about 1.7 nats between a 7-token and an 8-token sentence, against a median margin of 3.5). That case has not been measured: the tables hold equal-length pairs only.
- For long sequences the effect should be small, because neighbouring mask counts contribute similar amounts. This was not measured either.
- **Status:** derived from the formula and from our own copy of the sampler (`table.sample_masks_stratified`, unit-tested against the derived distribution). `scripts/compare_official.py` (new) runs the official function and tests three predictions: the mask-count distribution, the value the official estimate converges to, and its spread. It has not been run: an attempt to execute the downloaded script on the login node was blocked by the session's permission check, and running it needs the user's approval.

### Unit tests
`tests/test_table.py` now has 10 tests (added: the official sampler's count distribution and limit).


**PENDING**
- [x] User: approve running `scripts/compare_official.py` (executes the downloaded official script on a GPU node). → Approved and submitted by the user; see "Comparison with the official LLaDA code" below.
- [x] Float32 result for the primary setting; then settle the precision for confidence-first. → Done, see "Float32 re-test" below.
- [ ] Measure the official sampler's bias on unequal-length pairs.
- [ ] Write the analysis plan with thresholds (candidate from the margin table: both margins above 0.5 nats).
- [ ] Dream wrapper.

### Float32 re-test with the start token fixed (FINDING)
Slurm job 399304, 40 min 55 s on one H100 80GB, exit code 0. Primary setting (`<|endoftext|>` before and after), all 2,671 development pairs, float32. Run: `results/runs/startopts_llada_dev_fp32__start-eos__end-eos`. Comparison: `results/compare_primary_bf16_vs_fp32.json`.

BF16 against float32, same pairs:

| Score | Sentence score difference, median / 99th percentile | Judgments that flip | Of those, float32 margin above 0.5 nats |
| --- | --- | --- | --- |
| PLL | 0.07 / 0.32 nats | 9 of 2,671 (0.34%) | 0 |
| Exact ELBO | 0.06 / 0.69 nats | 7 (0.26%) | 0 |
| DUEL left-to-right | 0.22 / 1.51 nats | 22 (0.82%) | 1 |
| DUEL confidence-first | 0.20 / 6.35 nats | 106 (3.97%) | 77 |

- Accuracies are the same within 0.3 points in both precisions (PLL 90.6 / 90.7, exact ELBO 88.1 / 88.3, left-to-right 84.1 / 84.1, confidence-first 85.5 / 85.2).
- In float32, batch size changes a score by at most 0.001 nats.
- Confidence-first follows the same order in both precisions for only 69.2% of sentences.

**The provisional precision decision is now supported by a clean test** (start token fixed, 2,671 pairs instead of 300):
- BF16 for PLL, exact ELBO, Monte Carlo ELBO and left-to-right. With a 0.5-nat margin filter, BF16 changes 1 judgment in 2,671 across these three scores.
- Float32 for confidence-first. Its BF16 flips are mostly not borderline (77 of 106 have a margin above 0.5 nats), so a margin filter does not rescue it.
- Cost of float32 for the full development table on an H100: 2,397 s. Confidence-first alone needs about n passes per sentence, not the full table, so it is far cheaper than this.

Still open: the same check on Dream.

### Comparison with the official LLaDA code (FINDING)
Slurm job 399476, submitted by the user (the session's permission check blocked the assistant from submitting it), 14 min 25 s on one A100 80GB, exit code 0. `scripts/compare_official.py` ran the unmodified official `get_log_likelihood()` 16 times (128 samples each) on 91 sentences per setting, for two settings without an end token, in BF16. Output: `results/compare_official_llada.json`, log `logs/gpu-399476.log`.

All three predictions held.

| Check | `<|endoftext|>` in front | `<|startoftext|>` in front |
| --- | --- | --- |
| Mask-count distribution drawn by the official code vs our derivation | identical to sampling error at every length 3–8 (n = 8: 0.5 / 1.5 alternating) | same |
| Official mean vs our predicted limit, in standard errors: mean / SD / share beyond 2 | −0.01 / 1.20 / 11% | 0.04 / 1.16 / 8% |
| Official mean vs our exact ELBO, in standard errors: mean / SD / share beyond 2 | −1.56 / 2.31 / 43% | −1.76 / 3.36 / 56% |
| Official mean minus exact ELBO at n = 8 | −1.22 nats | −1.93 nats |
| Spread of the official estimate / spread of our copy of its sampler | 0.90–0.97 | 0.92–1.03 |

- **Our LLaDA scoring is validated against the authors' code.** The official estimate converges to the value we compute from the conditional table for its sampler (mean difference 0 within error), and its spread matches our copy of the sampler.
- **The official sampler's bias is confirmed.** The official estimate does not converge to the ELBO at these lengths: it is off by −1.2 to −1.9 nats at 8 tokens and −0.4 to −1.0 at 4 tokens, as predicted.
- Small excess in the agreement test: the standard-error-scaled differences have SD 1.2 instead of 1.0, and 8–11% lie beyond 2 instead of about 5%. Likely contributors, not tested separately: the standard error comes from only 16 repeats, and the official code and our table run in BF16 with different batch sizes (typical BF16 differences are 0.06–0.2 nats per sentence).
- Limits: sentences of 3–8 tokens, two settings, 91 sentences each, equal-length pairs' grammatical sentences only. The effect on unequal-length pairs and on long sequences is still unmeasured.

Consequence for the project (PROPOSED, for the user to confirm): report Monte Carlo ELBO with a sampler that draws mask counts uniformly (unbiased), and report the official sampler next to it as "what the released code computes".

## 2026-12-01 · Session 4: Dream, long sentences, and the must-have follow-ups

The user asked whether the findings generalise: run Dream, and test longer sentences. Then asked for a plan of the must-have follow-ups, to run as soon as the running jobs finished. Plan: `test_plan_2026-12-01.md`.

### New code (DONE)
- `scripts/score_direct.py`: scores pairs of any length straight from the model (PLL, left-to-right, confidence-first, Monte Carlo ELBO with 512 samples per sentence). Equal-length pairs share their masks; unequal-length pairs get independent masks. No exact ELBO beyond 8 tokens: the 512-sample mean stands in for it.
- `tests/test_direct.py`: 3 unit tests against the toy model (direct scores equal the table's). All pass, with the 10 earlier tests.
- `scripts/check_dream_shift.py`, `scripts/analyze_long.py`, `scripts/analyze_plan1201.py`.
- No Dream wrapper was needed: `get_logits` already applies Dream's one-position shift, and the table code runs on it unchanged.

### Jobs (all exit code 0)
| Job | What | GPU | Time |
| --- | --- | --- | --- |
| 440358 | Pilot: Dream shift check, small table and direct samples | A100 | 13 min |
| 440364 | Dream table, 2,532 dev pairs of at most 8 tokens, 8 start/end settings, BF16 | A100 | 1 h 41 min |
| 440365 | Dream table, primary setting, float32 | A100 | 1 h 42 min |
| 440366 / 440368 | Direct scoring of all 6,700 dev pairs, Dream / LLaDA, BF16 | H100 | 46 / 52 min |
| 440367 / 440369 | Confidence-first in float32, all dev pairs, Dream / LLaDA | H100 | 9 / 9 min |

Total about 5.5 GPU-hours. Primary setting for Dream: `<|endoftext|>` before and after (PROPOSED by the assistant, not yet confirmed by the user). Grounds, none of them accuracy: it is the value in Dream's config, Qwen's start token, and the same as LLaDA's primary setting.

### Dream's logit shift under arbitrary masks (FINDING)
Random masks on 40 sentences per length. With the shift the true token gets more probability than without it, both when the left neighbour is visible (mean log p −5.85 against −8.72) and when it is masked (−8.26 against −9.50). The second gap is small, and the two cases are not matched for the number of masked tokens. The stronger evidence that the shifted read-out is right is that Dream's table accuracies are in LLaDA's range.

### The direct code agrees with the table (FINDING)
Same pairs, same setting, short pairs only.

| Score | LLaDA judgments that differ | Dream |
| --- | --- | --- |
| PLL (both BF16, different batches) | 0.37% | 0.63% |
| Left-to-right (both BF16) | 0.75% | 1.42% |
| Exact ELBO against the 512-sample mean | 1.57% (1.43% expected from sampling noise) | 1.58% (1.86% expected) |
| Confidence-first (both float32) | 0 of 2,671 | 0 of 2,532 |

### Dream repeats the LLaDA findings on short pairs (FINDING, exploratory)
2,532 development pairs, primary setting, BF16 except confidence-first.
- Accuracy: PLL 87.3%, exact ELBO 84.5%, left-to-right 81.2%, confidence-first 81.3% (float32). Same order as LLaDA.
- Flips between scores: PLL vs exact ELBO 8.8%, PLL vs left-to-right 14.5%, exact ELBO vs left-to-right 11.5%.
- Unmasking orders: the grammatical sentence wins under 79.9% of orders on average; all orders agree on 11% of pairs (LLaDA 22%).
- Context: over the 8 settings, two settings give opposite judgments on 0.9–6.3% of pairs for the exact ELBO, 2.0–8.7% for PLL, 2.9–13.8% for left-to-right. The prompt settings score 2–3 points higher than the bare tokens. The score order is the same in all 8 settings.
- Seed noise of Monte Carlo ELBO at K = 128: 5.6% (LLaDA 4.1%).
- Position of the differing token: PLL vs left-to-right flips are 17.6% / 15.2% / 9.7% for the start / middle / end third. Same direction as LLaDA.

### Precision on Dream (FINDING)
BF16 against float32, primary setting, 2,532 pairs.

| Score | Judgments changed | With both margins above 0.5 nats | Above 1.0 |
| --- | --- | --- | --- |
| PLL | 28 (1.11%) | 7 | 3 |
| Exact ELBO | 23 (0.91%) | 0 | 0 |
| Left-to-right | 48 (1.90%) | 3 | 0 |
| Confidence-first | 210 (8.29%) | 121 | 71 |

Dream is two to three times as sensitive to precision as LLaDA. Confidence-first needs float32 here too. For PLL, 7 changed judgments (0.28%) survive the 0.5-nat filter, above the 0.1% limit set in the plan, so the threshold has to rise or be reconsidered (see open decisions).

### Long sentences (FINDING, exploratory)
All 6,700 development pairs. Groups: equal length and at most 8 tokens; equal length and more than 8; unequal length.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Pairs | 2,671 | 3,195 | 2,532 | 3,268 |
| PLL accuracy | 90.6 | 81.1 | 87.2 | 79.6 |
| ELBO (512 samples) accuracy | 87.8 | 78.3 | 84.4 | 76.2 |
| Left-to-right accuracy | 84.0 | 73.1 | 81.1 | 73.2 |
| Confidence-first accuracy (float32) | 85.2 | 72.8 | 81.3 | 69.8 |
| PLL vs left-to-right flips | 11.9 | 20.2 | 14.6 | 20.5 |
| of which both margins above 0.5 nats | 8.0 | 13.9 | 9.8 | 14.8 |

- The score order holds in both models and both length groups.
- Monte Carlo ELBO is noisier on long pairs: seed-flip rate at K = 128 is 12.1% (LLaDA) and 12.5% (Dream), against 4–5% on short pairs.
- The position effect does not hold on long pairs: PLL vs left-to-right flips are 21.1 / 20.2 / 17.6% (LLaDA) and 22.4 / 18.4 / 20.9% (Dream) for the start / middle / end third.
- Against Qwen on the same 6,700 pairs (81.8%): Dream PLL 81.1%, ELBO 78.9%, left-to-right 76.3%, confidence-first 74.3%. Per-paradigm accuracies correlate 0.85–0.93 with Qwen's.

### E1: the larger flip rate on long pairs is mostly paradigm mix, not length (FINDING)
Paradigms with at least 20 short and 20 long pairs: 20 (LLaDA), 18 (Dream). With the paradigm mix held at the short group's, PLL vs left-to-right flips go from 15.2% to 16.6% for LLaDA (difference +1.4, 95% interval −2.0 to +4.9) and from 17.3% to 17.3% for Dream (−3.7 to +3.9). Long exceeds short in 11 of 20 and 7 of 18 paradigms. By the plan's rule the claim is: flips are larger on the long half of BLiMP, and length could not be separated from the phenomena. Accuracy is lower on long pairs with the mix held fixed, clearly so only for confidence-first (−6.1 and −8.6 points).

### E2: sampling noise does not inflate the flips against Monte Carlo ELBO (FINDING)
- Check on short pairs: the noise-corrected estimate from 512 samples matches the flip rate against the exact ELBO within 1 point (LLaDA PLL 7.3 against 6.7; Dream left-to-right 11.9 against 11.8).
- On long pairs the corrected rate is close to the raw one: PLL vs ELBO 14.6 → 15.3% (LLaDA), 15.6 → 16.2% (Dream). No extra GPU run is needed.
- Strict count (ELBO margin above 2 standard errors and the other margin above 0.5 nats): 4.9–6.2% on long pairs.

### E3-1: on unequal-length pairs every score has a length bias (FINDING)
Scores compared as sums. Accuracy when the grammatical sentence is the longer one / when the ungrammatical one is: LLaDA PLL 95.0 / 55.3, ELBO 58.3 / 91.7, left-to-right 57.6 / 88.7; Qwen 66.6 / 91.7. Dream has the same shape. PLL favours the longer sentence and the other scores the shorter one, which is why PLL disagrees with them on about 40% of these pairs. Dividing by the token count does not fix it: every score then favours the longer sentence (gaps of 57–71 points). The two subsets hold different paradigms, so part of each gap is paradigm mix; Qwen's own gap is 21–25 points.

### Novelty re-check (FINDING)
Three web searches on 2026-12-01 found no paper that evaluates LLaDA or Dream on BLiMP or minimal pairs. DUEL is listed at NeurIPS 2026; its summaries still report perplexity and six multiple-choice tasks. Its full text was not re-read today.

### The position effect is a paradigm effect (FINDING)
The user asked why the position effect disappears on long pairs. Checked on the saved runs, equal-length pairs, PLL vs left-to-right flips.
- The relative position of the differing token is almost a property of the paradigm: only 7–8% of its variance lies within paradigms, in both length groups and both models.
- With paradigm means removed, the effect is gone on short pairs too. Change in flip rate from sentence start to sentence end: LLaDA short −15.0 points raw, +2.8 within paradigm; Dream short −11.6 raw, −0.1 within paradigm. Long pairs: −8.0 → +5.2 (LLaDA), −8.1 → +1.6 (Dream). No intervals were computed, and the within-paradigm estimates rest on little variation.
- Flip rates by the number of tokens to the right of the differing token show no consistent trend in either group.
- Consequence: the 2026-11-20 finding "flips concentrate where the differing token is early" cannot be read as an effect of position. BLiMP does not vary position independently of the phenomenon, so the explanation "left-to-right must guess the critical word before seeing its right context" is untested, not supported. A test needs the saved alt-token tables (masking the left or the right context of the critical token directly), which is the optional analysis listed in the plan.

### Decisions (DECIDED by the user, 2026-12-01)
- **Conclusions are drawn on equal-length pairs only.** Unequal-length pairs are reported separately, with the length-bias table. Criterion C3 of the plan is dropped.
- **The margin threshold stays at 0.5 nats for both models.** The user's reasoning: raising it because one model is more sensitive to precision is weaker than applying one fixed criterion and accounting for the difference. The assistant agrees. The report gives flip rates at 0, 0.5, 1.0 and 2.0 nats side by side and the precision noise of each model.
- **Dream's primary setting is `<|endoftext|>` before and after**, the same as LLaDA and Qwen.

## 2026-12-04 · Session 5: Held-out results and the recommendation

The six held-out jobs submitted on 2026-12-01 finished on 2026-12-02. This session ran the fixed analysis on them (no GPU) and applied the rule C1–C3 of `test_plan_2026-12-01.md`. Nothing in the analysis was chosen after looking at held-out results, with the exceptions listed under "What was fixed when". Reports: `results/analysis_long_<model>_test/`, `analysis_table_<model>_test/`, `analysis_plan1201_<model>_test/`, `analysis_recommend_<model>_test/`.

### Jobs (all exit code 0; times from `sacct`)
| Job | What | Node | Elapsed |
| --- | --- | --- | --- |
| 440475 | Dream, direct scoring, 60,300 held-out pairs, BF16 | A100-Zebra | 17 h 33 min |
| 440476 | Dream, confidence-first in float32 | A100-Zebra | 3 h 26 min |
| 440477 | Dream, table for pairs of at most 8 tokens (22,801 pairs) | A100-Zebra | 1 h 34 min |
| 440478 | LLaDA, direct scoring, 60,300 held-out pairs, BF16 | A100-Zebra | 19 h 28 min |
| 440479 | LLaDA, confidence-first in float32 | A100-Zebra | 3 h 32 min |
| 440480 | LLaDA, table for pairs of at most 8 tokens (23,972 pairs) | A100-Zebra | 1 h 47 min |
| 446629 | Held-out analysis, both models, CPU only | A100-Zebra | 47 min |
| 446684 | The Dream half of the analysis again, CPU only (redundant, see below) | A100-Zebra | 13 min |

- **GPU time: 47.3 A100 GPU-hours, against 21 planned.** The plan multiplied the development run times by 9, and the development direct runs had been on H100 (46 and 52 minutes, so 6.9 and 7.8 hours expected). All six held-out jobs landed on A100, where direct scoring took 17.6 and 19.5 hours, about 2.5 times as long (confidence-first in float32: 3.4 and 3.5 hours against 1.5 planned). The table jobs, whose estimate came from A100, were on target (1.6 and 1.8 hours against 2). Project total is now 56.9 GPU-hours (`gpu_usage.md`).
- The runs record code commit `033ee3f` with no uncommitted changes (`meta.json`), so start condition 3 of the plan held.
- Job 446684 was not needed. While 446629 was running, its LLaDA table step took 33 minutes and the assistant judged that the 1-hour limit would be hit, so it queued the Dream half separately. 446629 then finished all eight steps in 47 minutes (Dream's table step took 13). Both jobs wrote the same Dream output files; the analysis is deterministic (fixed seeds), the files were checked afterwards for completeness, and the last writer was 446684. For this the sbatch file got a 3-hour limit and an optional `MODELS` variable; no analysis script was touched.

### What was fixed when (FINDING)
- Fixed on 2026-12-01, before the held-out jobs: the scoring code, the length groups, the 0.5-nat threshold, equal-length pairs as the basis for conclusions, criteria C1 and C2 and the verdict rule.
- Written on 2026-12-04, after the held-out scoring had finished but before its results were analysed: `scripts/analyze_recommend.py`, which turns C1–C3 into code. Two details were settled only there. (1) "Mean over paradigms" uses paradigms with at least 50 equal-length pairs; in the held-out set that is all 67, so the cut-off changes nothing. (2) The plan's C1 says the ranking must be the same "in both models and in at least 9 of 12 phenomenon groups". The script reads this as: the winning score is the best score in at least 9 of the 12 groups. That is the reading already written in `paper_draft.md` on 2026-12-01 ("ranks first ... in at least 9 of 12 phenomenon groups"). The stricter reading, the full order of all four scores repeated in a group, is reported below too; it would not pass.
- `analyze_long.py` and `analyze_plan1201.py` were only given the held-out run names (and a memory-saving loop in one bootstrap). `analyze_dev.py` was run unchanged on the held-out tables, so the second line of `analysis_table_<model>_test/report.txt` still says "Exploratory. Development subset only". That line is wrong for these two reports; the first line names the held-out run. PENDING: fix the label (cosmetic).

### Held-out accuracy next to development (FINDING)
Equal-length pairs. Short = at most 8 tokens, long = more than 8. Development numbers in brackets. ELBO is the 512-sample mean; confidence-first is float32.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Pairs | 23,972 (2,671) | 28,790 (3,195) | 22,801 (2,532) | 29,395 (3,268) |
| PLL | 90.2 (90.6) | 82.0 (81.1) | 87.5 (87.2) | 80.7 (79.6) |
| ELBO, 512 samples | 87.3 (87.8) | 79.3 (78.3) | 83.9 (84.4) | 78.4 (76.2) |
| Left-to-right | 83.0 (84.0) | 75.1 (73.1) | 80.9 (81.1) | 75.4 (73.2) |
| Confidence-first | 83.9 (85.2) | 74.0 (72.8) | 80.1 (81.3) | 72.5 (69.8) |
| Exact ELBO (table) | 87.4 (88.1) | – | 84.2 (84.5) | – |
| Qwen2.5-7B on the same pairs | 85.1 (85.2) | 80.2 (78.7) | 85.1 (85.0) | 80.4 (78.8) |

- All 60,300 pairs: LLaDA PLL 84.0, ELBO 82.2, left-to-right 78.3, confidence-first 77.8; Dream 81.9, 79.7, 77.2, 75.1; Qwen 82.1.
- Unequal-length pairs (7,538 for LLaDA, 8,104 for Dream): LLaDA 72.2 / 77.2 / 75.4 / 73.2, Dream 70.2 / 72.2 / 73.9 / 70.2, Qwen 79.8 and 79.7.
- The order PLL > ELBO > the two DUEL scores holds in both models and both length groups, as on development data. The order of the two DUEL scores is not stable (LLaDA short: confidence-first ahead by 0.9; elsewhere left-to-right ahead by 0.8 to 2.9).
- Six held-out pairs, the same six in both models, have identical "good" and "bad" sentences in BLiMP (five in `principle_A_case_2`, one in `passive_1`). They are ties and count as wrong for every score. They are 0.01% of the pairs.

### Held-out flips between scores, and the threshold table (FINDING)
Pairs judged in opposite ways by two scores (%), equal-length pairs; development in brackets.

| | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| PLL vs left-to-right | 12.5 (11.9) | 19.8 (20.2) | 14.6 (14.6) | 20.2 (20.5) |
| PLL vs ELBO | 7.3 (7.3) | 14.4 (14.6) | 8.7 (9.1) | 14.9 (15.6) |
| ELBO vs left-to-right | 10.0 (9.4) | 16.2 (16.5) | 12.2 (11.7) | 15.5 (16.4) |
| PLL vs exact ELBO (table) | 7.2 (6.5) | – | 8.3 (8.8) | – |

Sensitivity to the margin threshold, held-out (`threshold_sensitivity.csv`). A flip is counted when both margins exceed the threshold; with the Monte Carlo ELBO its margin must also exceed 2 standard errors.

| Scores | Group | LLaDA 0 | 0.5 | 1.0 | 2.0 | Dream 0 | 0.5 | 1.0 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLL vs left-to-right | short | 12.5 | 8.5 | 5.6 | 2.5 | 14.6 | 9.7 | 6.1 | 2.3 |
| | long | 19.8 | 13.8 | 9.1 | 3.7 | 20.2 | 14.3 | 9.6 | 4.2 |
| PLL vs ELBO | short | 7.3 | 3.1 | 1.9 | 0.6 | 8.7 | 3.5 | 1.8 | 0.5 |
| | long | 14.4 | 5.1 | 3.3 | 1.0 | 14.9 | 5.4 | 3.4 | 1.2 |
| ELBO vs left-to-right | short | 10.0 | 4.2 | 2.1 | 0.5 | 12.2 | 5.2 | 2.6 | 0.5 |
| | long | 16.2 | 5.4 | 3.0 | 0.9 | 15.5 | 4.9 | 2.7 | 0.6 |
| PLL vs confidence-first | short | 11.8 | 7.8 | 5.3 | 2.2 | 14.5 | 9.6 | 6.4 | 2.6 |
| | long | 21.4 | 15.6 | 11.1 | 5.2 | 22.0 | 16.2 | 11.6 | 5.6 |
| Left-to-right vs confidence-first | short | 12.6 | 7.5 | 4.4 | 1.4 | 14.6 | 8.4 | 4.7 | 1.3 |
| | long | 21.2 | 13.9 | 8.9 | 3.3 | 18.7 | 11.6 | 7.0 | 2.5 |

- At the fixed 0.5 nats, PLL and left-to-right still disagree on 8.5–9.7% of short and 13.8–14.3% of long pairs. At 2.0 nats 2.3–4.2% remain. The existence of the disagreement does not depend on the threshold; its size does.
- The precision noise to hold against these numbers was measured on development data only: above 0.5 nats, 0 to 1 changed judgments of 2,671 for LLaDA and 0 to 7 of 2,532 for Dream (PLL, exact ELBO, left-to-right).
- The rows with the ELBO fall faster because of the 2-standard-error condition. Without it, PLL vs ELBO above 0.5 nats is 3.9 / 8.4% (LLaDA short / long) and 4.4 / 8.9% (Dream).

### Noise, held-out (FINDING)
- Monte Carlo ELBO, two seeds disagree at K = 128: LLaDA 4.7% short, 11.7% long; Dream 5.7%, 12.0% (development 4.3 / 12.1 and 5.4 / 12.5). At K = 32: 9.4 / 19.7 and 11.3 / 20.3. At K = 512, estimated from the standard errors: 2.4 / 6.1 and 2.9 / 6.3.
- E2 replicates. Short pairs: the noise-corrected flip rate against the Monte Carlo ELBO matches the rate against the exact ELBO within 1 point (LLaDA PLL 7.6 against 7.2, left-to-right 10.2 against 9.8; Dream 9.0 against 8.3, 12.5 against 12.0). Long pairs, PLL vs ELBO: 14.4 raw, 15.1 corrected (LLaDA); 14.9, 15.6 (Dream). Strict count on long pairs: 4.9–6.6%.
- Direct code against the table, short pairs: PLL 1 of 23,972 and 1 of 22,801 judgments differ, left-to-right 3 and 7 (development: 0.37–1.42%). The median score difference is 0.000. HYPOTHESIS, not checked: on development data the two runs were on different GPU types (H100 and A100) and here both were on A100, so the two computations are nearly bit-identical and this check says little about batching noise on the held-out set.
- Confidence-first, BF16 against float32, held-out direct runs: LLaDA 4.4% short, 5.1% long (2.3 and 2.5% above 0.5 nats); Dream 8.1% and 8.0% (4.4 and 4.7%). Development had 7.8 / 5.1% for LLaDA and 3.2 / 6.4% for Dream in the same comparison. The conclusion "confidence-first needs float32" stands; the size per group moved by several points.
- No float32 table was run on the held-out set (as planned), so BF16-against-float32 for PLL, exact ELBO and left-to-right remains a development-only measurement.

### Unmasking orders, held-out (FINDING)
Pairs of at most 8 tokens, all n! orders. LLaDA: the grammatical sentence wins under 84.1% of orders on average (development 84.9), every order agrees on 23.1% of pairs (22.7), a majority of orders is right on 87.2% (88.2). Dream: 79.6% (79.9), 10.5% (11.1), 83.9% (84.2). Confidence-first is the left-to-right order for 0.2% and 0.1% of sentences.

### E1 on held-out: a small length effect appears, mostly for LLaDA (FINDING, differs from development)
With ten times the data, 50 paradigms (not 18–20) have at least 20 short and 20 long pairs.

| Flip rate, long minus short | LLaDA, mix held fixed | LLaDA, mean within paradigm | Dream, mix held fixed | Dream, mean within paradigm |
| --- | --- | --- | --- | --- |
| PLL vs left-to-right | +2.6 [+1.4, +3.8] | +2.9 [+1.8, +4.0] | +0.6 [−0.6, +1.9] | +0.9 [−0.3, +2.0] |
| PLL vs ELBO | +2.1 [+1.2, +2.9] | +2.3 [+1.4, +3.2] | +1.7 [+0.8, +2.7] | +2.4 [+1.5, +3.3] |
| ELBO vs left-to-right | +1.2 [+0.2, +2.3] | +1.2 [+0.2, +2.2] | −0.6 [−1.6, +0.5] | −0.7 [−1.7, +0.3] |

- Development result (20 and 18 paradigms): PLL vs left-to-right +1.4 [−2.0, +4.9] for LLaDA and 0.0 [−3.7, +3.9] for Dream, read as "length could not be separated from the phenomena". The held-out point estimates lie inside those intervals; the intervals are now three times narrower.
- By the plan's rule for E1: PLL vs ELBO flips grow with length in both models. PLL vs left-to-right and ELBO vs left-to-right flips grow with length in LLaDA only. Long exceeds short in 39 of 50 paradigms for LLaDA (sign test p < 0.001) and 29 of 50 for Dream (p = 0.32).
- The effect is small next to the raw gap. Raw, PLL vs left-to-right flips are 12.5% short and 19.8% long for LLaDA; with the paradigm mix fixed the gap is 2.6 points. Most of the raw gap is still the mix of paradigms.
- HYPOTHESIS: the PLL vs ELBO increase may partly be Monte Carlo noise, which is larger on long pairs. The noise-corrected rates above do not suggest this (correction raises the rate), but the E1 table uses raw flips.
- Accuracy with the mix fixed, long minus short: LLaDA −0.9 to −1.7 points for all four scores, each interval at or below zero; Dream −1.0 to +0.5, only PLL's interval excluding zero. **The large drop of confidence-first on long pairs seen on development data (−6.1 and −8.6 points) did not replicate** (held-out −1.3 [−2.4, −0.3] and −0.6 [−1.7, +0.5]).

### By phenomenon, held-out (FINDING)
- Same picture as development: determiner–noun agreement and anaphor agreement flip least (PLL vs left-to-right 2.8–8.7%, leaving aside the 38 and 44 long anaphor pairs), island effects, NPI licensing, quantifiers and binding most (17–29%).
- The ranking of phenomena is more stable than development suggested. Spearman correlation of the flip rate between short and long pairs: 0.69 (LLaDA) and 0.70 (Dream), 11 phenomena; development gave 0.40 and 0.52 on 9 and 8.
- Several development numbers from small groups moved by 5 points or more, e.g. island effects on short pairs for LLaDA (12.8 → 19.6), irregular forms on short pairs for LLaDA (19.7 → 15.6), binding on short pairs for Dream (27.0 → 21.2).
- Largest accuracy gap from the score alone, LLaDA quantifiers on long pairs: PLL 78.1%, left-to-right 57.0% (development 75.6 and 52.5).
- Position of the differing token, raw, PLL vs left-to-right flips for the start / middle / end third: LLaDA short 16.2 / 12.4 / 7.8, long 20.8 / 19.5 / 18.0; Dream short 16.2 / 16.3 / 10.3, long 21.6 / 19.3 / 19.2. Same shape as development. The within-paradigm control that explained this away was a one-off check on development data and was not rerun; PENDING if the paper keeps that claim.

### Unequal-length pairs, held-out (FINDING, replicates)
Accuracy when the grammatical sentence is the longer one / when the ungrammatical one is, scores compared as sums: LLaDA PLL 95.4 / 56.8, ELBO 57.0 / 90.7, left-to-right 56.8 / 87.8, confidence-first 53.9 / 86.1; Dream PLL 93.4 / 53.5, ELBO 44.9 / 91.9, left-to-right 50.2 / 91.0, confidence-first 48.2 / 86.1; Qwen 62.9 / 91.0 and 64.2 / 90.9 (gap 28.0 and 26.7 points; development 25.2 and 21.1). PLL disagrees with the other scores on 37–39% (LLaDA) and 42–45% (Dream) of these pairs. Per-token means: every score favours the longer sentence, gaps of 53–70 points including Qwen.

### Official sampler bias, from the held-out tables (FINDING)
The bias of the mask-count sampler of LLaDA's released script, predicted from the tables: mean absolute bias 1.49 nats at 8 tokens (development 1.51); it changes 129 of 23,972 judgments (0.54%; development 13 of 2,671). Applied to Dream's tables as a what-if: 141 of 22,801. The run of the official script itself was done on development sentences only.

### Dream against Qwen, held-out (FINDING)
All 60,300 pairs: Qwen 82.1%; Dream PLL 81.9, ELBO 79.7, left-to-right 77.2, confidence-first 75.1. Dream judges 15.6–20.5% of pairs differently from Qwen; per-paradigm accuracies correlate 0.91–0.95 (development 0.85–0.93). For LLaDA: 14.6–19.5% and 0.87–0.95.

### The fixed rule C1–C3 (FINDING)
| | LLaDA | Dream |
| --- | --- | --- |
| Paradigm-mean accuracy, equal-length pairs: PLL / ELBO / left-to-right / confidence-first | 85.77 / 82.94 / 78.71 / 78.55 | 83.47 / 80.54 / 77.57 / 75.52 |
| PLL minus ELBO, points [95% interval] | +2.8 [+2.5, +3.1] | +2.9 [+2.6, +3.2] |
| PLL minus left-to-right | +7.1 [+6.7, +7.4] | +5.9 [+5.6, +6.3] |
| PLL minus confidence-first | +7.2 [+6.9, +7.6] | +8.0 [+7.6, +8.4] |
| Groups (of 12) where PLL is the best score | 10 | 9 |
| Groups where it is not | anaphor agreement, binding (ELBO best) | anaphor agreement, binding, quantifiers (ELBO best) |
| Groups with the full four-score order | 4 | 7 |
| **C1 for PLL** | **PASS** | **PASS** (at the limit of 9) |
| C2, worst re-measurement flip rate: PLL | 0.34% | 1.11% |
| C2: left-to-right | 0.82% | 1.90% |
| C2: confidence-first (float32 twice) | 0.00% | 0.00% |
| C2: ELBO at K = 512 / K = 128, long pairs | 6.1% / 11.7% | 6.3% / 12.0% |
| **C2 for PLL (limit 2%)** | **PASS** | **PASS** |
| C3, model calls per sentence (mean length 9.5 / 9.6 tokens) | PLL n, DUEL n, ELBO K = 512 | same |
| Verdict of the script | recommend PLL | recommend PLL |

- **Joint verdict by the fixed rule: PLL is recommended** for equal-length minimal pairs. Both models pass C1 and C2 with PLL and give the same order of the four scores by paradigm-mean accuracy.
- Conditions attached, as the rule requires: (1) not for unequal-length pairs compared as sums, where PLL favours the longer sentence (56.8% and 53.5% accuracy when the ungrammatical sentence is longer); (2) PLL is not a likelihood; (3) on binding and anaphor agreement, and on quantifiers for Dream, the ELBO is more accurate than PLL.
- What the C2 figures for PLL rest on: batching on the held-out short pairs (0.00%, see the hypothesis above about why this is so low) and BF16 against float32 on development short pairs (0.34% and 1.11%). Other PLL re-measurements on record are also below 2% (direct against table on development: 0.37% and 0.63%). There is no precision re-measurement on long pairs.
- Dream passes C1 with exactly 9 groups, and under the stricter reading of C1 (full order in at least 9 groups) neither model would pass (4 and 7). The verdict depends on the reading fixed on 2026-12-01.
- The Monte Carlo ELBO fails C2 at both sample counts in both models. Left-to-right for Dream is close to the limit (1.90%).

### What did not replicate from development (FINDING)
1. "Flips do not grow with sentence length once the paradigm mix is fixed." On held-out data there is a small increase: PLL vs ELBO in both models, PLL vs left-to-right in LLaDA only (+2.6 points). The raw 6–7 point gap is still mostly paradigm mix.
2. The drop of confidence-first accuracy on long pairs with the mix fixed (−6.1 / −8.6 points) is −1.3 / −0.6 on held-out data.
3. The short-against-long rank correlation of phenomenon flip rates is 0.69 / 0.70, not 0.40 / 0.52.
4. The size of confidence-first's precision sensitivity per length group (direct runs) moved in opposite directions for the two models.
5. Development validation noise between the direct and the table code (0.4–1.4%) is 0.00–0.03% on held-out data, probably for a hardware reason (hypothesis above).

Everything else in the Session 4 findings replicated within about 1 point for the headline numbers: the accuracy order, the size of the flips, robust flips at 0.5 nats, seed noise, order sensitivity, the length bias on unequal pairs, and Dream's closeness to Qwen.

### Decisions
- DECIDED (by the rule fixed on 2026-12-01, applied by the assistant): the paper recommends PLL for equal-length pairs, with the three conditions above.
- PENDING (for the user): confirm the reading of C1 ("best in at least 9 of 12 groups") given that Dream passes at exactly 9.
- PENDING: rerun the within-paradigm position check on held-out data, or state in the paper that it is a development-only result.
- PENDING: fix the "Development subset only" line that `analyze_dev.py` prints for held-out tables.
- PENDING: figures; check the B-status references; optional critical-token analysis from the saved tables.

## 2026-12-04 · Session 6: PLL precision on long pairs, position check on held-out data

The user asked to finish what was still open and push everything. Two items from Session 5 were run: the precision re-measurement of PLL on long pairs (the missing C2 evidence) and the within-paradigm position check on held-out data. Neither changes the recommendation.

### Precision of PLL and left-to-right on held-out pairs of every length (FINDING)
Jobs 447070 (LLaDA) and 447071 (Dream): `score_direct.py --subset test --per-paradigm 300 --dtype fp32 --scores pll,l2r` (20,100 held-out pairs, seed 0), compared with the BF16 held-out run on the same pairs. A100, 2.46 and 2.37 GPU-hours. The size (300 pairs per paradigm, not all 900) was chosen before the run to keep cost down; about 9,600 long pairs per model are enough to measure a rate near 1%.

| Judgments changed, BF16 against float32 (equal-length pairs) | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| Pairs | 7,965 | 9,587 | 7,566 | 9,827 |
| PLL | 0.31% | 0.74% | 1.18% | 1.67% |
| Left-to-right | 0.65% | 0.99% | 1.32% | 1.52% |
| PLL, changed and both margins above 0.5 nats | 1 | 0 | 8 | 21 |
| Left-to-right, same | 3 | 0 | 2 | 6 |

- Short-pair rates agree with development (PLL 0.34% and 1.11%; left-to-right 0.82% and 1.90%).
- Long pairs are somewhat more sensitive, Dream more than LLaDA, as on short pairs. The worst case for PLL is 1.67% (Dream, long), under the 2% limit of C2.
- Accuracy moves by at most 0.2 points between the two precisions. Median absolute change of a margin: 0.07–0.12 nats (LLaDA), 0.12–0.24 (Dream).
- `analyze_recommend.py` now adds these rows to C2. C2 for PLL: PASS in both models (worst case 0.74% and 1.67%). Left-to-right also passes (0.99% and 1.90%; the 1.90% is development short pairs). Verdict unchanged: recommend PLL.

### Position check on held-out data (FINDING)
`scripts/analyze_position.py` (new) repeats the 2026-12-01 check with intervals: ordinary least-squares change in a rate from the first to the last token position of the first differing token, raw and with paradigm means removed, 95% bootstrap intervals that resample paradigms (2,000). On development data it reproduces the earlier point estimates exactly (LLaDA short −15.0 raw, +2.8 within; long −8.0, +5.2); the development intervals are 20–30 points wide.

| PLL vs left-to-right flips, change from start to end (points) | raw | within paradigm |
| --- | --- | --- |
| LLaDA short | −14.8 [−28.5, −1.9] | +2.3 [−9.6, +12.3] |
| LLaDA long | −7.8 [−19.5, +3.7] | −9.3 [−18.8, −1.2] |
| Dream short | −9.0 [−17.7, 0.0] | +7.0 [−12.4, +26.2] |
| Dream long | −6.9 [−17.8, +3.4] | −10.5 [−19.6, −1.5] |

- Short pairs, where the raw effect is large: within paradigms it is gone in both models. Same conclusion as development, now on ten times the data.
- Long pairs: within paradigms there is a slope in the direction of the hypothesis (more flips when the differing token is early) in both models, intervals just below zero. Caveats: only 8% of the variance of the position lies within paradigms, so the slope extrapolates from small within-paradigm differences to the full sentence span; by thirds, with paradigm means removed, flip rates differ by less than 1 point (LLaDA 20.0 / 19.8 / 19.5, Dream 20.7 / 19.9 / 19.9). Left-to-right accuracy shows no within-paradigm slope whose interval excludes zero (+9.9 [−3.0, +24.6], +11.2 [−1.4, +24.4]).
- Twelve within-paradigm slopes were estimated (3 rates × 2 length groups × 2 models); three intervals exclude zero (the two long-pair flip slopes and LLaDA's short-pair PLL accuracy, −12.0 [−18.3, −6.2]), so some of this could be chance. Full tables: `results/analysis_position_<model>_test/`.
- Reading for the paper: the raw position effect is a paradigm effect. There is at most weak evidence for a position effect on long pairs, and it is not visible in left-to-right accuracy. The mechanism ("left-to-right has not seen the right context") stays untested; the critical-token analysis from the tables remains the way to test it.

### Other changes
- `analyze_dev.py` labels held-out tables correctly; the two held-out table reports were corrected (Session 5 PENDING, done).
- GPU: 4.8 A100 GPU-hours this session; project total 61.7 (`gpu_usage.md`).
- `1204_종합정리.md` and `paper_draft.md` updated with both findings.

### Decisions
- PENDING (for the user, unchanged): the reading of C1 (Dream passes with exactly 9 groups).
- DONE: precision re-measurement on long pairs; within-paradigm position check on held-out data; report header fix.
- PENDING: figures; check the B-status references; optional critical-token analysis.

## 2026-12-05 · Session 7: Why PLL wins (critical token), sampled orders on long sentences, experiments frozen

### Critical-token analysis (FINDING)
`scripts/analyze_critical.py`, no GPU (job 447784 for held-out data; development data run locally). Pairs whose sentences have the same length and differ at exactly one position c: 36,060 (LLaDA) and 35,710 (Dream) held-out pairs. With c masked the two sentences are the same input, so the model's preference between the grammatical and the ungrammatical token at c can be read in any context.

| The model sees (tables, <= 8 tokens) | LLaDA | Dream |
| --- | --- | --- |
| whole sentence (PLL's critical term) | 90.6% | 87.2% |
| left context only (left-to-right's critical term) | 72.7% | 73.5% |
| right context only | 67.7% | 63.4% |
| nothing | 50.7% | 51.0% |

- The share of mask patterns under which the grammatical token is preferred rises monotonically with the number of visible tokens (8 tokens: 49 → 90%, 53 → 87%).
- PLL's judgment has the sign of its critical term on 93.2 / 87.1% (LLaDA short / long) and 91.0 / 87.2% (Dream) of pairs. ELBO critical term: 81.7 / 73.9 and 77.7 / 72.6%. Left-to-right critical term: 72.7 / 68.6 and 73.5 / 70.1%; its terms after c recover part of the loss (whole margin 87.6 / 79.9 and 84.3 / 79.2%).
- Where PLL and left-to-right disagree, PLL is right in 76.5 / 65.4% (LLaDA) and 75.8 / 63.5% (Dream).
- Critical-term gap, whole sentence minus left only, with paradigm means removed: 10.8–16.7 points in every third of the sentence. This is the mechanism behind H6, and it is consistent with the weak position effect in the flips: later tokens compensate.
- Development data gives the same picture within 1–2 points.
- Check: left-to-right terms before c are exactly zero on 99.3–99.4% of pairs (identical inputs); the rest is BF16 batching noise (largest 0.76 nats).
- Reading: PLL wins because a minimal pair puts the signal at one token and the model judges that token best with the whole sentence visible. Correlational; one-token pairs only.

### Sampled orders on long sentences
`score_direct.py --scores orders --orders 32` (new score, unit-tested against the table), 6,700 held-out pairs (100 per paradigm), jobs 447781 and 447782 (1 A100 each, 1 h 25 min and 1 h 19 min). Analysis: `scripts/analyze_orders.py`, CPU job 447853. Serves H4 beyond 8 tokens.

- Validation on the short pairs of the sample: the same 32 orders read from the table give the same share of orders won on 100.00% (LLaDA) and 99.28% (Dream) of pairs; the mean share matches all n! orders (84.6 vs 84.6, 79.9 vs 80.0; per-pair correlation 0.986, 0.980). "All 32 agree" overstates "all n! agree" (50.8 vs 22.6, 33.8 vs 11.5): an upper bound.

| Equal-length pairs | LLaDA short | LLaDA long | Dream short | Dream long |
| --- | --- | --- | --- | --- |
| pairs | 2,659 | 3,215 | 2,506 | 3,298 |
| mean share of orders won | 84.6 | 74.5 | 80.0 | 72.9 |
| all 32 orders agree (upper bound) | 50.8 | 27.8 | 33.8 | 21.4 |
| split 25–75% of orders | 15.8 | 32.5 | 22.4 | 34.9 |
| majority of orders right | 87.0 | 78.7 | 82.9 | 78.4 |
| accuracy of the mean over orders | 87.1 | 79.8 | 84.2 | 79.1 |

- Long minus short within paradigms (33 / 34 paradigms, bootstrap): mean share −1.8 [−4.0, +0.4] / −1.3 [−3.6, +0.9]; all 32 agree −7.7 [−12.1, −3.6] / −4.7 [−8.3, −1.1]; split 25–75% +3.9 [+0.6, +7.5] / −0.2 [−4.0, +3.9]. The drop in the mean is paradigm mix (as in H7); within paradigms the orders scatter more.
- Agreement with the majority of orders (short / long): ELBO-512 97.2 / 93.7 and 96.2 / 94.0, PLL 93.1 / 86.2 and 91.4 / 86.1, left-to-right 90.2 / 83.5 and 88.8 / 85.0, confidence-first 91.2 / 82.9 and 89.8 / 82.7.
- FINDING: H4 holds beyond 8 tokens. No change to the three conclusions or the recommendation. Experiments are now frozen.

### Decisions
- DECIDED (user, 2026-12-05): no more scattered experiments. Experiments are frozen after the two order jobs; what remains is writing (conclusions first), figures and references. The user asked for a clear conclusion and research direction.
- New summary `1205_종합정리.md` replaces `1204_종합정리.md`, organised around three conclusions: (1) the score changes judgments beyond noise, (2) PLL for equal-length pairs by the fixed rule, (3) why: the critical token is judged best in full context.
- PENDING (user): the reading of C1.

## 2026-12-08 · Session 8: Closing the weak points a reviewer would attack

The user asked to close the weak points found in a critique of the conclusions (C1 reading, context setting, unequal-length pairs, label noise, scope of the critical-token analysis), and lifted the 2026-12-05 experiment freeze for this purpose. Everything below was written down and committed **before** any of the new jobs ran.

### Plan, fixed before the runs (PLAN)
**R1. Is the PLL recommendation robust to the context setting?** The development check (Sessions 2 and 4) covered sentences of at most 8 tokens only, and in LLaDA's prompt settings the PLL − exact ELBO gap shrank to 1.0–2.0 points. The held-out results used the primary setting only.
- Settings: the two with the smallest development PLL − exact ELBO gap per model, that is, the worst cases for PLL. LLaDA: `bos+prompt` / none (gap 1.0) and `prompt` / none (1.2). Dream: `eos+prompt` / none (1.9) and `bos+prompt` / none (2.3). Prompt text as before (`Here is a sentence:` and a newline).
- Data: held-out, 100 pairs per paradigm, seed 0: the same 6,700 pairs as the sampled-order runs. Held-out, not development, because the settings were picked on development data.
- Scores: PLL, left-to-right and Monte Carlo ELBO (K = 512) in BF16; confidence-first in float32, in a separate job, as in the primary runs.
- Pass mark, per model and setting, on the equal-length pairs of the sample: PLL has the highest paradigm-mean accuracy of the four scores, and the 95% paired-bootstrap interval (within paradigms, 2,000 resamples) of PLL minus every other score excludes zero. The primary setting is reported on the same pairs for comparison, and short and long pairs separately.
- Reading: if all four settings pass, the recommendation does not depend on the context setting. If any fails, the recommendation is stated for the primary setting only, and the failing setting is named.
- Cost: 8 jobs, 1 GPU each. Estimate 4–5 GPU-hours on H100, up to about 12 on A100.

**R2. Unequal-length pairs included (no GPU).** Paired-bootstrap interval of PLL minus each other score on all 60,300 held-out pairs and on the unequal-length pairs alone, primary setting.

**R3. Critical span beyond one-position pairs (no GPU).** The critical-token analysis covered the 69% of equal-length pairs that differ at one position, which are the pairs that flip least. Extension to pairs that differ at two or more positions, with D the set of differing positions: (a) direct runs, every length: margin = terms at D + terms elsewhere, accuracy of each part and how often the judgment follows the D part; (b) tables, at most 8 tokens: with all of D masked the two sentences are the same input, so the sum over D of log p(good token) − log p(bad token) is the model's preference in that context; same contexts as before (whole sentence = only D masked, left only, right only, nothing).

**R4. Label noise (no GPU).** Recompute the PLL − ELBO gap after removing the paradigms with the lowest human agreement in BLiMP's human validation, if the per-paradigm numbers can be obtained; otherwise report that the pairs wrong under all eight model-score combinations contribute nothing to any gap between scores.

### R1: the recommendation does not depend on the context setting (FINDING)
Jobs 452711–452718 (8 jobs, 1 GPU each, 7.4 GPU-hours; LLaDA `bos+prompt` ran on an A100, the rest on H100). Analysis `scripts/analyze_robust.py`, CPU job 453143. 100 held-out pairs per paradigm; equal-length pairs: 5,874 (LLaDA), 5,804 (Dream). Paradigm-mean accuracy, PLL / ELBO-512 / left-to-right / confidence-first (float32), and PLL − ELBO with 95% paired-bootstrap interval:

| Model | Setting | PLL | ELBO | L2R | Conf | PLL − ELBO | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LLaDA | primary, same pairs | 86.1 | 83.1 | 78.1 | 78.8 | +3.0 [+2.1, +3.8] | |
| LLaDA | `bos+prompt` / none | 85.4 | 82.9 | 77.8 | 78.3 | +2.5 [+1.6, +3.3] | PASS |
| LLaDA | `prompt` / none | 86.0 | 83.2 | 78.7 | 78.5 | +2.8 [+2.0, +3.7] | PASS |
| Dream | primary, same pairs | 84.5 | 81.9 | 78.4 | 76.6 | +2.6 [+1.7, +3.4] | |
| Dream | `eos+prompt` / none | 87.0 | 84.0 | 80.3 | 80.3 | +3.0 [+2.2, +3.8] | PASS |
| Dream | `bos+prompt` / none | 87.1 | 84.6 | 80.8 | 80.5 | +2.5 [+1.7, +3.3] | PASS |

- PLL minus the two DUEL scores: 6.3–7.6 points, every interval above zero. Long pairs alone: PLL − ELBO 2.3–3.3 points.
- Against the primary setting on the same pairs, PLL judgments change on 8.1–10.0% of pairs, ELBO on 5.8–6.5%.
- The development gaps of 1.0–2.3 points (short pairs, picked as the smallest of 18) did not hold on held-out data: regression to the mean.
- Dream scores about 2–4 points higher on every score with the prompt; order unchanged.
- Correction to earlier wording: across the 18 development settings the order that holds is PLL > ELBO > the two DUEL scores; the two DUEL scores swap. Flips between two settings range 1–18%, not 1–16%.

### R2–R4 (FINDING)
- R2: all 60,300 held-out pairs, PLL − ELBO +1.8 [+1.5, +2.1] (LLaDA), +2.2 [+1.9, +2.5] (Dream). Unequal-length pairs alone: −5.0 [−6.4, −3.8] and −2.0 [−3.3, −0.6]; PLL also trails left-to-right there. The restriction to equal-length pairs is a limit on the recommendation, not what makes PLL win.
- R3: equal-length pairs differing at k positions (LLaDA short: k=1 80%, k=2 5%, k≥3 15%; long: 59 / 6 / 36%). PLL's judgment has the sign of the terms at the differing positions on 84–88% of pairs with k ≥ 3, 70–85% with k = 2. PLL is the most accurate score in every cell except long pairs with k = 2 (5% of long pairs), where the ELBO leads: 77.0 vs 75.1 (LLaDA), 78.0 vs 68.3 (Dream). With every differing position masked at once (identical inputs, tables, <= 8 tokens), the preference for the grammatical tokens is right on only 48–58% of pairs even with the rest of the sentence visible (ties under 1%): with several differing tokens, the signal needs the differing tokens to see each other. The identical-input argument of the critical-token analysis holds for k = 1 only (69% of equal-length pairs).
- R4: BLiMP human validation per paradigm (`data/blimp_human/`). PLL − ELBO after removing paradigms below 85% human agreement: +1.3 [+1.0, +1.6] (LLaDA), +1.5 [+1.2, +1.9] (Dream); below 90%: +1.8, +2.1. The gap halves but stays above zero. Spearman correlation between human agreement and the gap: −0.26, −0.28. Part of PLL's lead comes from paradigms with doubtful labels (e.g. `wh_vs_that_with_gap`, where the ELBO scores 14–29%).
- C1 reading: `paper_draft.md` stated "ranks first … in at least 9 of 12 phenomenon groups" in commit `da69aee` (2026-12-01 04:29 UTC), seven minutes after the rule was fixed and a day before the held-out jobs finished.

### Effect on the conclusions
- Conclusion 2 (PLL for equal-length pairs) holds under every check. New caveats: the lead halves without low-agreement paradigms; on long pairs differing at exactly two positions the ELBO is ahead.
- Conclusion 3 (critical token) is narrowed to one-position pairs; for multi-position pairs the claim is that the differing positions decide the judgment and need to see each other.
- Summary for the user: `1208_허점보완.md`. Experiments are frozen again.
