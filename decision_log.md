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
- [ ] User: check the server's GPU model, memory, and whether jobs queue (`nvidia-smi`).
- [x] User: approve or reject the exhaustive-order addition. → Approved, see below.
- [ ] Step 3 remaining checks: BLiMP token-length distribution, share of same-token-count pairs. (Chain-Rule Deviation full text: done, see below.)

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
- [ ] User: decide where the large checkpoints go (recommended: download directly on the GPU server).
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
