# What Confidence Routing Is Actually Doing: Auditing Routing, Calibration, and Commitment in Multi-Agent Deliberation (arXiv 2609.27822v1, 2026-08-18)

Authors: Jingyan Jiang, Huihuo Zheng, Rajeev Thakur, Chih-Hsuan Yang (Argonne National Laboratory). Preprint, not peer reviewed.
Read status: PARTIAL: lines 1-330 of ~19 pages (abstract, intro, protocol, metrics, setting). NOT read: results sections, cross-model grid details, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2609.27822

## Setting
NOT LLM-tier routing: a multi-agent broadcast deliberation where each agent reports a verbalized confidence and the highest-confidence agent speaks next. 4,181 olympiad-math problems with gpt-oss-120b agents (11,122 selected poll blocks, 23,391 valid labeled candidates); repeated on a 2x2 grid adding gemma-4-31B-it and a biology MCQ benchmark. Extraction-validated correctness with an LLM judge for residual cases (self-judge with cross-judge checks).

## The relevant lesson (abstract, verified)
- Three things must be measured SEPARATELY before raw confidence is used for deployment decisions: routing (does the argmax pick a correct candidate), calibration (does the score behave like a probability), commitment (does the public answer match the polled one).
- Primary cell: confidence discriminates (AUROC 0.72) but is strongly overconfident (79% stated confidence vs 52% accuracy). A cross-fitted, tier-stratified isotonic procedure cuts ECE from 0.278 to 0.008 on held-out candidates, BUT does not recover missing discrimination: raw AUROC is only 0.537 and 0.440 in the two Gemma cells (0.440 is below chance, meaning the confidence ranks wrongly).
- Routing is setting-dependent: five fixed routers are within 1.1 pp of each other on gpt-oss/math; raw-confidence argmax is 5.6 and 11.2 points BELOW random-valid selection in the two Gemma cells.
- Calibration cross-fitting uses problem_uid as the leakage-control unit (a question never appears in both folds) and problem clusters for bootstrap CIs.
- Brier score is a proper scoring rule that a rank-preserving recalibration cannot game (their point).

## Why it matters for us
- Direct empirical support for: (a) recalibration can drive ECE near zero on held-out data while AUROC stays poor, so report AUROC and ECE separately and never present low ECE as evidence of usefulness; (b) use cross-fitting and group-level splits (no leakage of near-duplicates between calibration and test); (c) include Brier score.
- Caution: verbalized confidence from LLM agents; not directly Decider-like signals.
