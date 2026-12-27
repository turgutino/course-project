# StartLux-Decision: AutoThink Decision Models with RL for Calibrated Deliberative Decisions (arXiv 2610.17309v1, 12 Oct 2026)

Authors: Xialie Zhuang, Zunhai Su, Jia Pan, Ngai Wong, Guanhua Chen, Chuan-Wei Kuo
(StartLux; The University of Hong Kong; Southern University of Science and Technology).
Code: github.com/StartLuxLabs/StartLux-Decision. Licence: arXiv perpetual non-exclusive (v1).
Read status: **READ — full text via the arXiv HTML (v1), 2026-11-18**, including Sections 1-7 and the
abstract. Appendices A-D were skimmed (data composition, proofs of policy-aware calibration,
evaluation details), not read line by line. Every number below is from the text read.

## Why this note exists

This is the paper behind the model family used in our E0 audit (`runs_e0/startlux_*`), and the
most likely referent of the supervisor's word **"startlux"** (2026-10-08 message). The project had
used the weights from a server cache but had never located or read the paper; it was missing from
`INDEX.md` until 2026-11-18.

## What the model is

A family of **decision models, 0.8B-27B**. A request is an input state (text/JSON, optionally
images) plus typed questions; each question is a `choice` among named options, a binary (`noul`),
or a level on an ordered scale (2-10 levels). For each question the model returns a **probability
distribution over the options**, giving both a prediction and a confidence.

- **Readout:** option letters A-Z in the prompt; the logits at the final prompt position are
  temperature-scaled and softmaxed (Eq. 1). No separate prediction head. Up to 26 options per
  readout; longer lists are processed in groups of 25 with a final round. Context up to 262,144
  tokens.
- **Instant variant:** single forward pass; **bidirectional attention in the full-attention
  layers** (linear-attention layers stay causal). Gains up to +2.4 DI points over the causal
  equivalent at four of five scales.
- **AutoThink variant ("Read-or-Think"):** causal one-pass readout `p0`; if `max_k p0,k >= g = 0.9`
  the answer is returned directly, otherwise the model generates up to 4,096 reasoning tokens and
  reads `p1`; the default answer is `(1-alpha) p0 + alpha p1` with **alpha = 0.75**.
  On 7,800 DecisionPivot items the 27B model answers 39% directly (96% accurate) and reasons on the
  other 61%, where accuracy rises from 57% to 93% (1,783 errors fixed, 94 introduced).

## Training (three stages)

1. **Full-parameter SFT** on *Lux-Release* (~2.7M examples for 0.8B-9B; ~0.8M for 27B), public
   datasets reformulated as typed decisions; candidate options permuted by a hash to reduce
   position bias; examples overlapping DI test sets or the 231 public JevBench v1.4.2 items (and
   their parent groups) are excluded. Soft cross-entropy on the option distributions. Per-question-type
   temperature fitted afterwards — **all fitted temperatures exceed 1, i.e. the raw model is
   overconfident** (the opposite of what Strands Decider reports for itself).
2. **Adapter training** on *Lux-Rounds* (~1.7M), then merged; Instant gets bidirectional attention.
   Released Instant checkpoints are weight averages of 3-4 runs.
3. **Reasoning supervision** (4k-21k examples per model) + **RLCD2**.

## RLCD2 (the paper's main methodological contribution)

Reward (Eq. 5):
`r(x,tau) = S(p1(x,tau), t) - S(p0(x), t) - lambda * max(0, |tau| - B)`
where `S` is a **decision-weighted proper scoring rule** (uniform + Beta(8,2) mixture over the
confidence range, so errors near operational thresholds matter more), `B` is a soft length budget,
`lambda = 1e-4` per token beyond it, and both `p0`/`p1` come from a **frozen copy** of the starting
model. Optimised with a GRPO-style clipped objective, KL-regularised to the reference policy,
advantages clipped to [-5, 5], and no within-group std normalisation.

**Effect (Table 2, 2,986 held-out examples, reasoning always invoked):** termination within the
4,096-token limit rises from 89.5% to 99.3% at 4B and from **45.9% to 93.9% at 9B**; mean trace
length falls 2,494 -> 868 tokens at 9B (**-65%**) and -37% at 4B; default-answer accuracy is
largely unchanged (74.35 -> 74.82 at 4B, 80.38 -> 80.48 at 9B, 79.07 -> 79.54 at 27B).

## Headline results

- **Decision Index 0.3 (public subset):** Instant beats the strongest comparable-scale open-weight
  decision models (all from the Decision 3.0 family of vLLM Semantic Router) by **7.4-16.9 points**;
  the 4B Instant beats all evaluated reference models; the **27B AutoThink reaches 73.4**.
  Caveat stated by the authors: the public DI subset was also a development benchmark (data recipe,
  attention variants and seed averages were chosen on it), so those scores are **not independent**.
- **DecisionPivot** (new benchmark, 13 generated families x 600 contrast pairs, 7,800 core items):
  27B Instant 75.4% pair accuracy vs Decision 3.0 d3 71.3%, Perplexity Decider v1.1 70.1%,
  **hosted Jev 31.0%**, GLM-5.3 82.2%; **27B AutoThink 86.9% (best)**, AutoThink beats Instant by
  **11.5-18.4 points**. DecisionPivot was not used for any development choice — it is the paper's
  independent evaluation.
- **Calibration on DecisionPivot (15 bins):** AutoThink error 2.4 / 3.3 / 5.2 pp (4B/9B/27B) vs
  Instant 7.3 / 6.4 / 5.1; Perplexity Decider v1.1 8.9, hosted Jev 13.8, Clef 19.3. The 27B AutoThink
  is the only variant underconfident on average.
- **Latency** (vLLM 0.31, one H200, 1,024-token prompts, BF16): 31 ms (0.8B), 32 (2B), 41 (4B),
  42 (9B), 98 ms (27B).

## Section 5.4 — policy-induced miscalibration (most relevant to our thesis)

- With a 9B verifier, responses individually assigned **80-90% confidence are 92% correct**; after
  selecting the highest-scoring response from **32 candidates**, accuracy at the same confidence
  falls to **78%**.
- After conventional calibration, selected responses are overconfident in **111 of 113**
  generator-verifier pairs at N=16; the gap grows with candidate count in all 126 runs.
- **Threshold certification:** thresholds certified on individual predictions (fixed-sequence
  Clopper-Pearson at 95%) **do not preserve their error bounds after selection** — at a 5% target,
  best-of-16 violated the bound in **44 of 67** pairs; certifying on policy-selected responses gave
  no violations.
- Confidence-based routing (their think-gate, and cascades that escalate uncertain decisions) shows
  the same effect for 11 of 12 models.

## Section 5.5 — policy-aware calibration

Apply the deployed policy to labelled calibration examples, then calibrate conditional on the
information the policy uses: for gates and cascades, stratify by routing-confidence quantiles and
fit isotonic within each stratum; for selection, fit a logistic model on reported confidence, mean
candidate score, N and log N, then isotonic on its output; certify thresholds separately per route.
Over **184 settings** (best-of-N, think-gate, cascade, select-then-think) signed confidence-accuracy
gaps shrink from **[-11.7, +20.5] to [-2.7, +2.1] pp**. Residual overconfidence up to **6.1 pp**
when transferred to unseen datasets (the authors note the distribution-shift sensitivity).

## Relevance to our project

1. **Identity of "startlux".** This paper is the family behind our E0 audit (StartLux-Decision-2B,
   accuracy 0.848, ECE10 0.067, AUROC 0.874). It strengthens — but does not by itself prove — the
   reading of the supervisor's "startlux"; the supervisor still has to confirm.
2. **A direct threat to a naive reading of our guarantee.** Our X17/X20/X22 guarantee is stated on
   the *realised loss of the policy*, chosen on labelled calibration queries, which is exactly the
   policy-level certification this paper advocates. But our *signal* calibration (ECE 0.026 on
   individual queries) is exposed to the selection effect: if the same confidence is used both to
   calibrate and to select/escalate, individual-level calibration does not transfer. Their 44/67
   violation result is a warning we should quote in Chapter 3/5 rather than ignore.
3. **A possible extension for our framework:** per-route (per-task) isotonic calibration is already
   what our per-task z-scoring and threshold selection approximate; their quantile-stratified
   isotonic is a cleaner formulation and could be cited as related work for the calibration layer in
   `FRAMEWORK_DESIGN.md`.
4. **Not a competitor to our method:** they route *within one model* (reason or not), not between a
   cheap and an expensive model; there is no cost model and no cross-model routing experiment. So it
   does not overlap our contribution, but it is the closest decision-model work on confidence.
5. **Their AutoThink gate (p_max >= 0.9 then answer) is itself a confidence-threshold cascade**, and
   their measured gate behaviour (answer 39%, reason 61%) is a useful comparison point for our
   threshold discussion.

## Caveats to keep

- The public DI 0.3 subset was used for development; only DecisionPivot is independent.
- Jev is hosted with an undisclosed parameter count; comparisons against it are not size-matched.
- The AutoThink gate (0.9), fusion weight (0.75) and reasoning budget were tuned on held-out data
  from the training distribution, not on DI.
- Appendices (data composition, proofs of Propositions 1-5, per-benchmark tables) were skimmed only.
- Single lab (StartLux) reporting on its own model family and its own new benchmark.
