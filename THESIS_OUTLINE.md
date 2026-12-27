# Thesis outline (working draft, 2026-10-24; refreshed 2026-10-30)

Working title (official): Research on Cost-Aware & Uncertainty-Calibrated LLM Router. Everything below is a proposal built from the results so far; nothing here has been agreed with the supervisor. Numbers refer to experiments/CARDS.md and REPORT_E2.md.

## 1. Problem and motivation
Choose, per query, between a cheap and an expensive LLM so that final accuracy is kept while cost falls. Priority: accuracy first, cost second (supervisor). Positioning sentence to keep honest: query-only routers plateau (Lu et al. 2026), so extra evidence is needed; we study (a) the cheap model's own token probabilities as that evidence, (b) cost-aware ranking, (c) how much of the gain is just task-type routing, and (d) calibration and transfer.

## 2. Related work (grouped; every item has a note in literature/notes with its read status)
- Routing and cascades: FrugalGPT, Hybrid LLM, RouteLLM, AutoMix, Self-REF / confidence tokens, Cascade Routing (Dekoninck), early-abstention cascades, Lookahead Routing, Routing Plateau, RouterBench, LLMRouterBench, RouterEval, RouterArena.
- Calibration and conformal approaches: UCCI, CAUC, Conformal Cascade, CP-Router, RACER, calibration + cascading + cleaning, Confidence Tokens critique ("calibration does not guarantee routing quality").
- Evaluation hazards: Unsolvability ceiling, routing collapse, selection-valid diagnostics (Opportunity is not Realizability), task-type decomposition (Most of the routing gap is task type).
- Decision models: Strands Decider 2B, StartLux-Decision 2B (calibration audit E0).
- Prompt optimisation: GEPA, GEPA ConfidenceAdapter, RPT, guarded query routing study (GEPA best for no model; indirect evidence).
Note to self: novelty claims need a deeper search than the snippet sweep done so far.

## 3. Data and evaluation protocol
- LLMRouterBench (MIT): 5 datasets with Qwen3-8B and gpt-5, 2,435 queries; alignment by index; billed cost.
- Protocols: cross-fitting, training-chosen thresholds (honest), leave-one-dataset-out, few-shot recalibration, bootstrap and fold-seed variation; references: random escalation, dataset prior, perfect-knowledge bound.
- Supervisor dataset (when it arrives): same pipeline, plus a labelled calibration sample per task type.

## 4. Methods
1. Own-confidence features from teacher-forced token probabilities (13 features), logistic estimator, calibration check (ECE, reliability, isotonic option).
2. Cost-aware escalation ranking: P(cheap wrong) x P(expensive right | cheap wrong) / predicted expensive cost.
3. Threshold choice on training data with a tolerance, fallback to the expensive model, safety margin for small calibration samples.
4. Direct pre-answer cost-aware router (dataset, length, optional embedding) as the main competing design.

## 5. Experiments and findings (each with its caveat)
- E0: decision-model confidence on JevBench (ECE about 0.065, AUROC about 0.875, order sensitivity).
- Headroom: perfect cascade about 80-89% saving; many-model oracle inflated; task-type lookup beats best single by 2.7 points.
- Signals: own probabilities AUROC 0.85-0.86 vs length 0.79 vs prior 0.52; calibrated; features ablations; GBM +0.009.
- Honest savings with P(wrong) ranking: 9-11 / 19-20 / 34-35% at 1 / 2 / 5 points; cost-aware ranking C: 16.8 / 25.6 / 47.8%.
- Task-type effect: dataset-only cost-aware router 9.3 / 21.8 / 47.9%; query embedding hurts.
- Within a task type: 51% (code) and 54% (MMLU-Pro) at 5 points vs random 23-26%.
- Price sensitivity: cascade needs a cheap model costing a few percent of the expensive one; the direct router degrades more gracefully.
- Negative results to report: hidden-state probes (AUROC +0.009 alone, +0.018 combined, no saving gain, X13); query embeddings (Q4, X8); three-tier cascade via DeepSeek-R1 (47.9% vs 47.8% at 5 points, X4).
- Accuracy-first regime (supervisor's priority): ranking C saves 3.2% at zero loss and 11.0% at half a point; exceeding always-gpt-5 accuracy is not reached (X18).
- Guarantee validity (X20): the uncorrected selection of X17 has the same savings as the formally valid fixed-sequence rule (6.3 / 14.8 / 34.8%); a union bound costs 2-4 points (4.4 / 12.0 / 30.5%). The technique itself is known (BARGAIN, betting tests): cite, do not claim.
- Guarantees: empirical Bernstein bound needs about 1,000+ calibration queries to beat random, betting bound about 400-800 (X15-X16); guaranteed saving 6.3 / 14.8 / 34.8% at 1 / 2 / 5 points with 0% violations against plain thresholds that violate the target in 50-100% of the draws at 1 and 5 points (X17); both bounds validated by simulation (coverage 99.6-100% at nominal 90%).
- Transfer: thresholds do not transfer across datasets; about 25 labelled queries per task type recover most of the target; safety margin about 1.5 points.

## 6. Discussion and limitations (must appear in the thesis)
Our token-probability signal is shown for a reasoning model with long outputs; for short-answer outputs of small models single-token entropy is reported to be near zero (Mudgal 2026, 2609.20824), so the signal may not transfer to short multiple-choice answers.
One cheap model and one pair, five datasets, benchmark prices, recomputed (not sampling-time) probabilities, 16k-token cap, no confidence intervals in some tables, pooled results dominated by two datasets, novelty not established.

## 7. Possible extensions (choose with the supervisor)
Second cheap model (non-reasoning) with its own probabilities; three-tier cascade; the supervisor's dataset; conformal guarantee on the accuracy loss; a GEPA or prompt-optimisation pilot for a Decider-style router (kept as a hypothesis); a deployable framework (plugin in LLMRouter, API server, configuration, tests).

## 8. Software contribution (built, verified)
The package routerkit (routerkit/README.md): signals, cross-fitted estimator, rankings A/B/C, honest and guaranteed calibration, cascade executor with pluggable backends, direct pre-answer router, generic dataset format, calibration-size guard, TOML config, evaluation CLIs; 30 unit tests; every module reproduces the corresponding experiment script exactly (cards P1-P3, R1, R5-R7). Missing: real model backends, serving layer, second dataset adapter (supervisor dataset).

## 9. Evidence map (chapter -> card -> result file in runs_lrb/)
- Signal quality and calibration: Q1-Q3 (honest_*, q23_*), X13 (x13_*).
- Cost-aware ranking and honest savings: Q7, Q8 (q7_*, q8_*), P3 (evalranked_*).
- Task-type effect and within-task value: X7-X9 (x7_*, x8_*, x9_*), P-direct R7 (evaldirect_*).
- Transfer and few-shot recalibration: Q9, Q10 (q9_*, q10_*).
- Price and partner sensitivity: X5, X14 (x5_*, x14_*).
- Uncertainty and guarantees: X11, X12, X15-X17 (x11_* ... x17_*, evalguar_*), bound validity (CARDS section on test_bounds.py).
- Extensions tried: X4 three-tier (x4_*), X13 hidden states.
- Reproduction: REPRODUCE.md; overview: PROJECT_STATUS.md; summary report: REPORT_E2.md.

## 10. Deliverables to agree on
Written thesis, code and configuration repository, reproducibility script, short presentation (formats and dates unknown).
