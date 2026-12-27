# E2 report: an own-confidence, cost-aware cascade on LLMRouterBench

Date: 2026-10-24, updated 2026-11-01 (section 4b and the summary numbers; written during unattended work windows; numbers copied from experiments/CARDS.md and runs_lrb/). The thesis drafts in thesis/ are the more recent and better structured account; this report stays as the working record. Status: working report, not a paper. Every number has a source file; caveats are listed in section 6.

**Summary of what the evidence supports (consolidated at 21:20; reproduction guide: REPRODUCE.md):**
1. Signal. The cheap model's own token probabilities (recomputed by re-reading its recorded output) predict its own errors clearly better than answer length or the task prior (AUROC 0.85-0.86 vs 0.79 vs 0.52) and are calibrated (ECE10 0.026). Hidden-state probes add at most +0.01-0.02 AUROC and no saving (X13); query embeddings add nothing.
2. Ranking. Ranking escalations by P(cheap wrong) x P(expensive right) / predicted expensive cost beats ranking by P(wrong) alone at every tolerance (honest saving 16.8 / 25.6 / 47.8% at 1 / 2 / 5 points of accuracy loss vs 11.7 / 20.2 / 34.0%, five fold seeds, reproduced by the package; the bootstrap run of Section 3 gives 16.9 / 25.5 / 48.9% vs 12.7 / 21.6 / 33.8% on seed 0, within the seed spread; random escalation 2.2 / 7.9 / 24.8%; perfect-knowledge bound about 80 / 83 / 89%).
3. Task type. At the 5-point tolerance a pre-answer router that sees only the dataset identity saves the same 47.9% (48.3% in the seed-0 bootstrap run) once the ranking is cost-aware, so the pooled headline is mainly a task-type effect. The own-probability signal adds value at tight tolerances (+7.4 points of saving at 1 point, +4.4 at 2 points over the dataset-only router; X12) and, analysed inside one task type, it is the source of the saving (51.0% on code, 54.3% on MMLU-Pro at 5 points vs 23.2% and 26.2% for random escalation; X9).
4. Robustness. The result is not specific to gpt-5: with DeepSeek-R1, Gemini-2.5-Pro, Qwen3-235B-thinking and Kimi-K2 as expensive partner the cascade saves 62 / 78 / 70 / 58% at 5 points (X14; Kimi is the trivial always-cheap case). It needs the cheap model to cost only a few percent of the expensive one: at 3x / 10x the cheap price the saving falls to 41% / 17%, while a direct pre-answer router keeps 45% / 35% (X5).
5. Transfer and calibration. Thresholds chosen on other task types do not keep the accuracy target (loss 6.3 / 8.5 points for targets 2 / 5; X9, Q9). With labelled calibration queries from the target task mix the target can be kept: an empirical-Bernstein risk-controlled threshold never exceeded the target but needs about 1,000+ queries (X15); a betting-bound threshold needs about 400-800 (saving 23.5% at 400, 28.6% at 800, 34.8% with all about 1,900; zero violations; X16); a 1.5-point safety margin saves 37-39% with no violations from about 400 queries but has no formal guarantee; below about 200 queries the plain threshold violates the target 40-70% of the time.
6. What is not shown: results for another cheap model, transfer without calibration data, novelty, real serving costs (details in sections 5 and 6).

## 1. Question
A cheap model answers first; a second, expensive model is called only when needed. Can the cheap model's own token probabilities decide, per query, when to escalate, and how much cost does that save at a given accuracy loss compared with always calling the expensive model? Priority (supervisor): final accuracy first, cost second.

## 2. Setup
- Data: LLMRouterBench (MIT, 33 models, per-query outputs with scores and billed costs). Queries aligned by `index` (verified, runs_lrb/align_check_20261022.md). Main pair: cheap = Qwen3-8B (a reasoning model, mean 3.7k-15k output tokens), expensive = gpt-5. Five datasets with both models and a binary score: AIME (60), GPQA (198), LiveCodeBench (1,055), LiveMathBench (121), MMLU-Pro (1,001): 2,435 queries. Always-gpt-5 accuracy 0.857, always-cheap 0.680, cheap wrong on 32.0%. Cost = the benchmark's billed cost (hosted prices), cheap cost always paid, gpt-5 cost paid on escalation (a cascade, not pre-answer routing).
- Signals: (a) dataset prior; (b) answer length (completion tokens); (c) own-token-probability features: the cheap model re-reads its own recorded output in one teacher-forced pass (Qwen3-8B, default chat template, outputs capped at 16k tokens) and we compute mean / minimum / 5th-percentile log-probability, share of tokens with p < 0.5, mean entropy and mean top-1 minus top-2 margin, on the whole output and the last 256 tokens, plus a truncation flag; (d) query-embedding PCA (Qwen3-Embedding-0.6B). The benchmark itself has no token probabilities.
- Estimators: logistic regression (features z-scored within dataset) for P(cheap wrong); ridge for the log of the predicted gpt-5 cost; logistic regression for P(gpt-5 right | cheap wrong).
- Evaluation: cross-fitted 5 folds, several fold-seeds; thresholds chosen on training queries only (inner cross-fit) and applied to held-out queries ("honest protocol"); tolerance = allowed accuracy loss versus always-gpt-5.

## 3. Results
Reference: a perfect-knowledge cascade (escalate only queries where the cheap answer is wrong and gpt-5 is right, cheapest first) would save about 80 / 83 / 89% of the cost at 1 / 2 / 5 points of loss; random escalation saves 2.2 / 7.9 / 24.8%.

| step | result | source |
|---|---|---|
| Signal quality (AUROC of P(cheap wrong)) | prior 0.52, length 0.79, own token probabilities 0.85, all combined 0.86, GBM 0.87 | cascade3, q23 |
| Calibration (held-out) | raw logistic ECE10 0.026, Brier 0.140; isotonic ECE10 0.012 but no gain in saving | q23 |
| Honest saving with P(wrong) ranking (1 / 2 / 5 pts) | prior 6.0 / 6.0 / 10.1%; length 1.6 / 6.5 / 22.7%; own probabilities 9.4 / 18.5 / 35.0%; all 11.5 / 20.1 / 33.9% | honest |
| Accuracy-cost curves | the P(wrong) ranking beats random escalation only at budgets of 75% or more; at 10-50% it equals random | curves |
| Cost-aware ranking C = P(wrong) x P(gpt-5 right) / predicted cost | accuracy at 20 / 35 / 50% budget 0.751 / 0.779 / 0.805 vs 0.710 / 0.731 / 0.757 (P(wrong) only) | q7 |
| Honest saving with ranking C (1 / 2 / 5 pts) | 16.8 / 25.6 / 47.8% (A: 11.7 / 20.2 / 34.0%; B: 13.7 / 23.6 / 45.0%) | q8 |
| Query embeddings | alone AUROC 0.68 and 20.3% at 5 pts; no gain on top of the own-probability signal | q4 |
| Pre-answer cost-aware router, features dataset only (X8) | 9.3 / 21.8 / 47.9% saving at 1 / 2 / 5 pts; with prompt length 11.1 / 23.7 / 48.5%; with the query embedding 10.2 / 18.5 / 42.1% (the embedding hurts) | x7, x8 |
| Other expensive partners (X14, honest, 2 / 5 pts) | DeepSeek-R1-0528 38.3 / 61.7%; Gemini-2.5-Pro 64.6 / 78.1%; Qwen3-235B-thinking 51.3 / 70.1%; Kimi-K2 51.2 / 58.1% (trivial always-cheap case); the cascade beats the dataset-only router clearly with the intermediate-cost partners | x14 |
| Other pairs (gpt-5-chat, gemini-2.5-flash) | the cheap model alone is within about 2 points, so every signal ties; the right policy is the cheap model | cascade3, honest |

Hidden states (X13): a linear probe on the cheap model's hidden states reaches AUROC 0.869 (best block: layer 18, mean of the last 256 output tokens, 32 PCA components) and 0.878 combined with the token-probability features, versus 0.860 for the token probabilities alone, but the honest saving does not change (all paired intervals contain 0), so the cheap token-probability features are enough.

Which features matter: the whole-output group is the strongest (AUROC 0.81), log-probability features 0.77, entropy only 0.73, margin only 0.71, last-256-tokens only 0.71; a binary "reasoning hit the 16k cap" flag alone reaches 0.76 and saves 25.6% at 2 points (more than the full model there, less at 5 points) (q23). By dataset the probability features help most on knowledge sets (MMLU-Pro 0.785 vs length 0.681; GPQA 0.734 vs 0.693), while length is already strong on code and AIME (0.94, 0.89) (honest).

Intervals (X12): cascade C saves 16.9 / 25.5 / 48.9% at 1 / 2 / 5 points, 95% bootstrap [14.3, 19.7] / [22.4, 28.8] / [45.0, 52.9]; the direct dataset-only router 9.5 / 21.1 / 48.3%; the difference C minus dataset-only is +7.4% [4.4, 10.3] at 1 point, +4.4% [0.5, 8.3] at 2 points and +0.7% [-3.2, 4.5] at 5 points; C beats the P(wrong) ranking by +4.1 / +3.9 / +15.2 points (all intervals exclude 0).

![summary of honest savings](runs_lrb/summary_savings.png)

Figure: honest realised cost saving at 1 / 2 / 5 points of accuracy loss; error bars are 95% query bootstrap intervals (seed 0) where available (X12); numbers copied from experiments/CARDS.md (script experiments/plot_summary.py).

## 4. The important limitation
Leave-one-dataset-out (q9): a threshold chosen on four datasets does not keep the accuracy target on the fifth (pooled realised loss 6.3 / 8.5 points for targets 2 / 5; LiveCodeBench 14-18 points; MMLU-Pro escalates everything). The cost-aware ranking behaves partly like a dataset-level rule. With k labelled queries of the new dataset (q10), the pooled loss at the 5-point target is 5.6-6.1 points from k = 25 on, with 38-42% saving; tight tolerances (2 points) stay 0.8-2.1 points above target. So the method needs a small labelled calibration sample (about 25 queries per task type with the outcomes of both models) and a safety margin of about 1 point.

Risk control (X15): an empirical-Bernstein upper bound on the accuracy loss (delta 0.1) gives thresholds that never exceeded the 5-point target (realised loss 2.8 points, 34.0% saving in-distribution with about 1,900 calibration queries), but it needs roughly 1,000 or more calibration queries to save more than random escalation (saving 0 / 0 / 8.9 / 23.6 / 32.5% at 100 / 200 / 400 / 800 / 1,600 queries); the 1.5-point margin rule saves 37-39% with no violations from about 400 queries; with 25-200 labelled queries of a new task type the plain rule exceeds the target 45-69% of the time.

A betting-based confidence bound (X16) is tighter: the guaranteed threshold saves 4.4 / 14.5 / 23.5 / 28.6 / 33.2 / 34.8% with 100 / 200 / 400 / 800 / 1,600 / all calibration queries and never exceeded the 5-point target, so about 400-800 labelled queries are enough for a guaranteed rule (in-distribution only).

Guaranteed savings at three targets (X17, betting bound, in-distribution): 34.8 / 14.8 / 6.3% at 5 / 2 / 1 point targets with about 1,900 calibration queries, 29.1 / 10.7 / 3.3% with 800 and 22.3 / 6.7 / 1.1% with 400, always without violations (the plain threshold saves 49.0 / 25.6 / 17.0% but exceeds its target in many draws).

Validity check: a simulation of the two bounds on loss distributions like ours (experiments/test_bounds.py) gives coverage of 99.6-100% at nominal 90% for n = 100-1,600, so both are valid but conservative; a less conservative bound could save more at the same guarantee.

Three-tier check (X4): adding DeepSeek-R1 as a middle tier chosen per task does not help (47.9% vs 47.8% saving at 5 points, within seed noise).

Accuracy-first regime (X18): when the loss target is tight the savings shrink: ranking C saves 3.2% at zero loss and 11.0% at half a point; no router exceeds the accuracy of always calling gpt-5.

## 4b. Update 2026-10-30 (plus 2026-11-01 notes at the end of this section) (after the first report; details in CARDS.md and PROJECT_STATUS.md sections 3b-3c)
- The cascade and direct designs, the honest protocol and the finite-sample guarantee are now in a tested package (routerkit, 41 unit tests) that reproduces Q1, Q8, X7 and X17 exactly (cards P1-P3, R1-R8).
- Guarantee: the selection with a fixed-sequence betting rule is formally valid and gives the X17 savings; a plug-in betting bound with permuted losses raises them to 7.7 / 16.3 / 36.4% at 1 / 2 / 5 points (29.8% at 5 points with 400 calibration queries) with no violations, and the whole selection procedure kept violation rates at or below 1.3% in simulation (X20, X21b, X21c, X22b). The technique is known (BARGAIN and others): an application, not a new method.
- Accuracy headroom is small: a perfect selector between the two answers would add at most 2.6 points (X19); in the accuracy-first regime the honest saving is 3.2% at zero loss (X18).
- Literature: closest papers read partially (Bouchard on cascade depth, BARGAIN, Basu on bound ablation); none shows our exact ranking in the parts read; no claim of novelty.
- Thesis drafts (English) exist for all five chapters in thesis/ (unreviewed).

Further additions of 2026-11-01: (i) the four packaged evaluations were re-run from scratch and give tables identical line by line to the stored ones (W2); (ii) a benefit-regression baseline (the idea closest to the numerator of ranking C in the literature) is no better than ranking by P(wrong) (32.4% vs 34.0% at 5 points), and dividing it by the predicted cost gives 47.1% against 47.8% for ranking C, so the cost division is the main ingredient and the decomposition adds +2.8 / +1.5 / +0.7 points at 1 / 2 / 5 points (X24); (iii) on a new task type the guaranteed saving at 5 points is 13-21% with 400-600 labelled queries and transfer-informed betting does not help (X23c).

## 5. What this does and does not show
- Shows: on this benchmark and pair, the cheap reasoning model's own token probabilities are a clearly better predictor of its errors than answer length or the task prior (and well calibrated without extra work); ranking by expected gain per expected cost instead of P(wrong) alone improves accuracy at a fixed budget by 4 points at 20-50% budgets; in-distribution about half of the cost can be saved for a 5-point accuracy loss; BUT a cost-aware router that only knows the dataset identity saves the same amount at that tolerance (X8), so the saving is mainly a task-type effect, and the own-probability signal contributes mostly at tight tolerances (1-2 points) and at the budget extremes.
- Does not show: transfer to new task types without calibration data; anything about other cheap models (only Qwen3-8B has probability features); results on a cheap/expensive pair with a small quality gap; real serving costs (benchmark billed prices are used); an accuracy gain over the expensive model (all numbers are cost savings at a tolerated loss).
- Not novelty claims: only a shallow search of recent work was done (notes/novelty-sweep-2026-10-24.md, snippets only). Related ideas exist (calibrated confidence cascades, UCCI, Conformal Cascade, early abstention, lookahead routing).

## 6. Caveats (all of them)
One cheap model, one expensive model, five datasets (two have under 200 queries), one benchmark; token probabilities are recomputed from recorded text with the default chat template, not the sampling-time probabilities of the benchmark's serving stack, and outputs beyond 16k tokens are cut (flagged); the label "cheap wrong" is the benchmark score below 0.5 (execution- or answer-match-based); 9 gpt-5 records have cost 0 (failed calls); a log-cost floor is used inside the cost model; part of the cost-aware gain is dataset-level cost heterogeneity (code answers are expensive, multiple-choice answers cheap); thresholds are selected on the training objective; the random reference in leave-one-dataset-out is calibrated on the evaluated set; no confidence intervals for the Q10 table; first Q1 script crashed on an unpack bug (fixed) and the first cascade table had a two-point "oracle" row that was not an upper bound (corrected in LOG.md).

## 7. Next steps (candidates)
1. Replicate with a second cheap model (DOWNLOAD_REQUEST.md proposes DeepSeek-R1-0528-Qwen3-8B, 16.4 GB, about an hour of GPU; needs the user's yes) and with a non-reasoning model, to see whether the probability signal and the ranking gain hold.
2. Test the cost-aware ranking, the betting-bound threshold and the calibration-sample size on the supervisor's dataset once per-model outcomes exist.
3. A three-tier cascade (cheap, mid-price, expensive) and a predictable-bet version of the confidence bound (tighter than the fixed-grid one).
4. A deeper novelty check and fuller reading of the closest works (Lookahead Routing, Routing Plateau, Confidence Tokens, UCCI, Conformal Cascade, early-abstention cascades) before any claim of novelty; a robustness test of the signals to query paraphrases (needs new model runs).
5. Turn the prototypes into the reusable framework sketched in FRAMEWORK_DESIGN.md if the deliverable includes software.
