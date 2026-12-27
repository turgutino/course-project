# Chapter 3. Methods (DRAFT, 2026-10-30; not reviewed by the supervisor)

Every number in this chapter comes from a result file or card named in brackets (experiments/CARDS.md, runs_lrb/). Papers are cited only with the read status recorded in literature/INDEX.md.

## 3.1 Problem setting
A pool has a cheap model C and an expensive model E. For a query x the correctness scores s_C(x), s_E(x) in [0, 1] and the costs c_C(x), c_E(x) (billed price of the recorded call) are known for evaluation. A routing policy decides, per query, between

- the **cascade**: call C; keep its answer, or escalate to E after seeing it (cost c_C + c_E on escalation);
- the **direct router**: choose C or E before any call (cost of the chosen model only).

The quality of a policy is its accuracy; its price is its total cost. Following the supervisor's priority, accuracy comes first: a policy is allowed an accuracy loss of at most a tolerance tau (1, 2 or 5 points) relative to always calling E, and among such policies the cheapest is preferred. The reported saving is 1 - cost(policy) / cost(always E). A query is called *wrong* for C when s_C < 0.5.

## 3.2 Data
LLMRouterBench (MIT licence; 548,059 per-(query, model) records; alignment by the record index, checked for all 30 dataset/splits) [CARDS: alignment check, runs_lrb/align_check_*]. The study pair is C = Qwen3-8B (a reasoning model) and E = gpt-5 on five datasets with Qwen3-8B outputs: AIME, GPQA, LiveCodeBench, LiveMathBench, MMLU-Pro; 2,435 queries; always-E accuracy 0.857, always-C accuracy 0.680, C wrong on 32.0% of queries [runs_lrb/honest_20261024_170757.md]. Further expensive partners (DeepSeek-R1-0528, Gemini-2.5-Pro, Qwen3-235B-thinking, Kimi-K2, gpt-5-chat, Gemini-2.5-flash) use the same queries [X14].

## 3.3 Signals
**Own-confidence features (post-answer).** The recorded output of C is re-read by C itself in one teacher-forced pass (default chat template, 16,384-token cap, no sampling), and 13 features are computed from the token probabilities: mean, minimum and 5th-percentile log-probability, share of tokens with probability below 0.5, mean entropy and mean top-1/top-2 margin, each over the whole output and over its last 256 tokens, and a flag for outputs cut at the cap [experiments/lrb_logprob.py; features in runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl]. These are recomputed probabilities, not the probabilities of the benchmark's sampling run (a limitation, Section 3.8). Features are z-scored inside each dataset with statistics from the fitting part only [routerkit/signals.py].

**Query-only features (pre-answer).** Task type (one-hot), normalised prompt length, and 32 principal components of the Qwen3-Embedding-0.6B embedding of the prompt [routerkit/direct.py].

Hidden-state probes of C and query embeddings were also tested and did not improve the signal (hidden states: AUROC +0.009 alone, +0.018 combined, no saving gain [X13]; embeddings add nothing [Q4, X8]), so they are not part of the final method.

## 3.4 Estimators and escalation rankings
A logistic regression (C = 1) estimates P(C wrong | features). For the cost-aware ranking two more models are fitted on the same training data: a ridge regression of log E-cost on task, length features (with a smearing correction) giving the predicted cost of calling E, and a logistic regression of "E right" among the queries where C is wrong. Three rankings decide which queries to escalate first [routerkit/ranking.py]:

- A: P(C wrong);
- B: P(C wrong) / predicted E-cost;
- C: P(C wrong) x P(E right | C wrong) / predicted E-cost.

Ranking C is the expected accuracy gained per unit of expected cost: it avoids spending E on queries E also fails and on queries that are expensive for E. It is stated here as a heuristic, not derived from an optimality theorem. Related decision-theoretic work exists (Dekoninck et al.; Bouchard: threshold cascades with first-order conditions, and scores trained to predict the benefit of escalation, i.e. the quality difference between the large and the small model). The numerator P(C wrong) x P(E right | C wrong) is the probability that escalation gains a point and so is close to such a benefit target; the explicit decomposition and the division by the predicted cost of E are our additions. A benefit-regression baseline run in the same protocol (Chapter 4.3) shows that the cost division is the main ingredient and the decomposition adds a smaller gain.

## 3.5 Threshold choice (honest protocol)
Scores of the training queries are obtained out of fold (inner 4-fold cross-fit) so that the threshold is not tuned on scores the model has already fitted. The threshold is the cheapest one whose accuracy on the training queries is at least the always-E training accuracy minus tau; if there is none, E is called alone [routerkit/calibrate.py]. The threshold is then applied to the held-out fold (outer 5-fold, stratified by task, repeated over 5 fold seeds) and accuracy and cost are pooled over held-out folds. All reported savings and losses are these *realised* values; thresholds tuned on the test queries are never reported.

## 3.6 Finite-sample guarantee
For a calibration sample of n queries let d_i = s_E(x_i) - s_policy(x_i) be the per-query loss (in {-1, 0, 1} for binary scores). A threshold is admitted when an upper confidence bound on E[d] is at most tau, with failure probability delta = 0.1.
- **Bounds.** An empirical Bernstein bound and a betting bound (Waudby-Smith and Ramdas style, a fixed grid of 8 bets with a union bound over the bets) [routerkit/bounds.py]. Their coverage was checked by simulation at 99.6-100% for a nominal 90%: valid but conservative [test_bounds.py card].
- **Selection.** Thresholds are chosen by fixed-sequence testing: candidates are ordered from escalate-everything to cheapest and the walk stops at the first failure, which is valid without a union bound over thresholds [routerkit/guarantee_fs.py; X20, X21b].
- **Tighter variant.** The grid of 8 bets is replaced by a single predictable plug-in bet, applied to the losses in a fixed random order that does not depend on the labels (the bound is valid for any such order, but efficient only when the order is exchangeable); coverage 97-100% in simulation [routerkit/bounds_plugin.py, guarantee_fs3.py; X22a, X21c].
- **Status of the technique.** Betting tests and sequential threshold selection for cascades were published (BARGAIN, read partially, notes/bargain-zeighami2025.md), so this chapter claims an application and a measurement of the calibration size needed, not a new method.

## 3.7 Reference policies
Random escalation calibrated to the same tolerance (analytic); the dataset-only cost-aware router (task identity and nothing else); the perfect-knowledge cascade (escalate the cheapest queries where C is wrong and E is right), computed as an upper bound [lrb_oracle_bound.py]. Reporting also includes seed standard deviations (5 fold seeds) and query-level paired bootstrap intervals [X12].

## 3.8 Limitations of the method (to repeat in the thesis discussion)
- Only Qwen3-8B has probability features. A second cheap model (DeepSeek-R1-0528-Qwen3-8B) is downloaded and its recorded outputs are extracted, but its features need a free GPU, which was held by another user for eight days [X28]; free-signal baselines for five cheap models are in Chapter 4.7 (X30).
- Probabilities are recomputed by teacher forcing, with the default chat template, not taken from the sampling run.
- Single-token entropy was reported to be near zero for 2-5 token answers of sub-3B models (Mudgal 2026, read via a fetch agent, partial); our signal is evaluated for long reasoning outputs only.
- The calibration assumes labelled queries of the target task type; thresholds from other task types do not keep the target [Q9], a few dozen labelled queries recover it only roughly [Q10], and 400 or more are needed for the guarantee to save more than a little [X16, X17, X20]. For a new task type the per-task feature normalisation must use that task's own unlabelled features, otherwise the scores are constant (found in X23).
- The guarantee assumes i.i.d. calibration losses; the mild dependence created by cross-fitted scores is not covered, and the simulation of the whole selection used synthetic data [X21b].
