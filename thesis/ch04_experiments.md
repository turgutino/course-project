# Chapter 4. Experiments and results (DRAFT, 2026-10-30; not reviewed by the supervisor)

All results: Qwen3-8B (cheap) and gpt-5 (expensive) on the 2,435 LLMRouterBench queries of five datasets unless a section says otherwise; always-gpt-5 accuracy 0.857, always-cheap 0.680. "Loss" = accuracy lost against always-gpt-5 (points); "saving" = 1 - cost / cost of always-gpt-5; both are realised on held-out folds with thresholds chosen on training data only (Section 3.5). Each table names its result file in runs_lrb/ and its card in experiments/CARDS.md. Different scripts use different numbers of fold seeds, so the same quantity can differ by about one point between tables (Section 4.12).

**Findings in brief.**
1. The cheap model's own token probabilities predict its errors (AUROC 0.85-0.86); a cost-aware cascade saves 16.8 / 25.6 / 47.8% at accuracy losses of 1 / 2 / 5 points (Section 4.3).
2. At 5 points a router that knows only the task type saves as much (47.9%); the own-probability signal adds a significant saving at 1 and 2 points and inside a task type (Sections 4.4-4.5).
3. The saving needs a cheap model that costs a few percent of the expensive one (Section 4.6) and holds for other expensive partners (Section 4.7).
4. Thresholds do not transfer across task types; a few dozen labelled queries recalibrate them roughly (Section 4.8).
5. A statistical guarantee on the loss is possible but costs 10-15 points of saving and needs hundreds of calibration queries, more on a new task type (Section 4.9).
6. With accuracy first the saving is small (3.2% at zero loss) and nothing beats the expensive model (Section 4.10); several extensions did not help (Section 4.11).

## 4.1 Reference points
Random escalation at the same tolerance saves 2.2 / 7.9 / 24.8% at 1 / 2 / 5 points (analytic). The perfect-knowledge cascade (escalate only where the cheap model is wrong and gpt-5 is right, cheapest first) saves about 80 / 83 / 89% [runs_lrb/oracle_bound_20261022_b.md]. The honest numbers below sit between these two.

## 4.2 The cheap model's own probabilities carry a signal
Cross-fitted AUROC for "the cheap model is wrong": own-probability features 0.85-0.86, answer length alone 0.79, dataset prior 0.52; the probabilities are calibrated (ECE with 10 bins 0.026) [Q1-Q3: runs_lrb/honest_20261024_170757.md, q23_20261024_171715.md]. A gradient-boosted model adds 0.009 AUROC over logistic regression [Q3].

## 4.3 Honest savings of the cascade (main table)
Five fold seeds, outer 5-fold, inner 4-fold [runs_lrb/evalranked_20261030_193419.md, reproducing Q8].

| ranking | 1 point: loss / saving | 2 points | 5 points |
|---|---|---|---|
| A: P(wrong) | +1.01 / 11.7% | +1.86 / 20.2% | +4.77 / 34.0% |
| B: P(wrong) / cost | +0.90 / 13.7% | +1.55 / 23.6% | +4.85 / 45.0% |
| C: P(wrong) x P(E right) / cost | +0.96 / 16.8% | +1.72 / 25.6% | +4.88 / 47.8% |

Seed standard deviations are 0.4-1.6 points. Ranking by P(wrong) with the same kind of threshold gives 9.4 / 18.5 / 35.0% in the original Q1 run (V3 probability features only) [eval_20261030_183558.md]. Query-level paired bootstrap on seed 0 [X12: x12_20261024_190709.md]: cost-aware C minus P(wrong) A is +4.1% [1.9, 6.7], +3.9% [0.7, 7.1], +15.2% [10.1, 20.0] at 1 / 2 / 5 points, all intervals above zero.

**Benefit regression as a baseline.** The closest published idea scores queries by a regression of the benefit of escalation (the quality difference s_E - s_C). In the same protocol [X24: x24_20261101_135924.md]:

| ranking | 1 point | 2 points | 5 points |
|---|---|---|---|
| A: P(wrong) | 11.7% | 20.2% | 34.0% |
| D: benefit regression | 11.5% | 18.5% | 32.4% |
| E: benefit regression / predicted cost | 14.0% | 24.1% | 47.1% |
| C: P(wrong) x P(E right) / cost | 16.8% | 25.6% | 47.8% |

The benefit regression alone is no better than ranking by P(wrong); dividing by the predicted cost is what produces the large gain (E against D: +2.5 / +5.6 / +14.7 points). The explicit decomposition of ranking C adds a smaller gain over E (+2.8 / +1.5 / +0.7 points, seed standard deviations 0.9-1.6, so only suggestive at 1 and 2 points).

![Figure 4.1: realised savings](figures/fig4_1_savings.png)
*Figure 4.1. Realised savings by router at 1, 2 and 5 points (thesis/figures/fig4_1_savings.png; values from the result files listed in figures/SOURCES.txt).*

## 4.4 How much of this is the task type?
A pre-answer router that sees only the dataset identity (and, in a second variant, prompt length) and is cost-aware reaches nearly the same savings [X8: x8_dataset_*, x8_dataset+length_*]:

| router | 1 point | 2 points | 5 points |
|---|---|---|---|
| dataset identity only | 9.3% | 21.8% | 47.9% |
| dataset identity + prompt length | 11.1% | 23.7% | 48.5% |
| + 32 embedding components (X7) | 10.2% | 18.5% | 42.1% |
| cascade with own probabilities, ranking C | 16.8% | 25.6% | 47.8% |

Paired difference cascade C minus dataset-only (seed 0, bootstrap): +7.4% [4.4, 10.3] at 1 point, +4.4% [0.5, 8.3] at 2 points, +0.7% [-3.2, 4.5] at 5 points [X12]. So at 5 points the headline saving is a task-type effect (the router that only knows the dataset does as well); the own-probability signal adds a significant amount only at tight tolerances. The query embedding hurts [X7, X8].

## 4.5 Value of the signal inside one task type
On the three datasets large enough to analyse alone, realised loss / saving at 5 points [X9: x9_20261024_181658.md], cost-aware C versus analytic random escalation: LiveCodeBench +5.12 / 51.0% vs 23.2%; MMLU-Pro +5.00 / 54.3% vs 26.2%; GPQA +3.64 / 10.3% vs 15.5% (198 queries, below random). The signal doubles the saving of random escalation where there are about 1,000 queries, and is not useful with 198.

## 4.6 Price of the cheap model
The saving depends on how cheap the cheap model really is. Savings at 5 points when the cheap model's per-query cost is scaled [X5: x5_20261024_183657.md]: x0.1: cascade 50.9%, direct dataset-only 49.2%; x1 (real): 47.8% / 48.0%; x3: 41.0% / 45.1%; x10: 17.2% / 35.2%; x30 (cheap costs about as much as gpt-5): cascade 0%, direct 6.7%. The cascade pays for the cheap call on every query, so it needs a cheap model costing a few percent of the expensive one; the direct router degrades more gracefully.

![Figure 4.2: price sensitivity](figures/fig4_2_price.png)
*Figure 4.2. Saving at a 5-point tolerance when the cheap model's cost is scaled.*

## 4.7 Other expensive partners
With DeepSeek-R1-0528, Gemini-2.5-Pro, Qwen3-235B-thinking and Kimi-K2 as the expensive model (same cheap model, same protocol), cascade C saves 61.7 / 78.1 / 70.1 / 58.1% at 5 points; with Kimi-K2 (accuracy 0.730 against 0.680) the answer is nearly always the cheap model [X14: x14_20261024_202712.md]. The conclusion does not hinge on gpt-5. With the dataset-only cost-aware router over 20 pairs (5 cheap models x 4 expensive models, the same five datasets) the saving at 5 points is 40-75% for strong cheap models with a real price gap (cheap cost below 5% of the expensive one), 24-27% for two much weaker cheap models (accuracy 0.44), and 0-17% when the expensive model costs about as much as the cheap hosted reasoning model; the median over the 20 pairs is 20.3% [X27: x27_20261101_144926.md]. A cheaper model alone is not enough: a price gap is needed. A cascade that uses only free signals (task, prompt length and the cheap model's completion length) is not better than this direct router when the cheap model costs 3-7% of the expensive one (gpt-5), but at a cost ratio around 1% (gemini-2.5-pro as the expensive model) it wins clearly at tight tolerances, for example 60.8 / 66.1 / 77.7% against 28.4 / 39.7 / 75.1% for Qwen3-8B [X29: x29_20261101_162859.md]. For Qwen3-8B and gpt-5 the probability features add +6.8 / +3.2 / -0.8 points of saving over this free-signal cascade at 1 / 2 / 5 points. The light and flagship pools of the benchmark overlap on these five datasets only, so a broader set of datasets could not be tested.

![Figure 4.4: savings across 20 pairs](figures/fig4_4_pairs.png)
*Figure 4.4. Saving at the 5-point tolerance against the cost ratio of the pair, for the dataset-only direct router (X27) and the free-signal cascade (X29).*

## 4.8 Transfer across task types
A threshold chosen on four datasets does not keep the tolerance on the fifth: pooled leave-one-dataset-out loss for ranking C is +6.28 points at a 2-point target and +8.53 at 5 points [Q9: q9_20261024_173740.md]; per dataset the loss ranges from -1.65 to +18.2. With k labelled queries (outcomes of both models) of the new task type used to re-choose the threshold, pooled C at the 2-point target gives loss +6.00 / +2.84 / +4.06 / +3.14 points for k = 10 / 25 / 50 / 100, against +6.45 for the transferred threshold [Q10: q10_20261024_174657.md; 30 random draws]. From k = 25 on the loss falls from +6.45 to between +2.8 and +4.1 points (not monotone in k, 30 draws), i.e. an overshoot of one to two points over the target remains: a few dozen labelled queries recover the target only roughly.

## 4.9 Statistical guarantees on the loss
Loss is measured against ground truth (Section 3.6), delta = 0.1, calibration on all training queries of each outer fold (about 1,900), 2 fold seeds.

**Plain versus guaranteed thresholds** [X17: x17_20261024_212654.md; X20: x20_20261030_210425.md]:

| target | plain threshold: loss / saving / violations | fixed-sequence, 8-bet bound: loss / saving / violations | union-bound version: saving |
|---|---|---|---|
| 1 point | +0.99 / 17.0% / 50% | +0.14 / 6.3% / 0% | 4.4% |
| 2 points | +1.79 / 25.6% / 0% | +0.76 / 14.8% / 0% | 12.0% |
| 5 points | +5.11 / 49.0% / 100% | +2.96 / 34.8% / 0% | 30.5% |

Plain thresholds overshoot the target in 50% and 100% of the draws at 1 and 5 points; the guaranteed rule never does, at a cost of 10-15 points of saving.

![Figure 4.3: guarantee](figures/fig4_3_guarantee.png)
*Figure 4.3. Guaranteed versus plain thresholds.*

**A tighter bound.** A single predictable bet (plug-in betting bound) applied to the losses in a fixed random order is tighter than the 8-bet bound, especially with few calibration queries (saving, no violations in any cell) [X22b: x22b_20261030_215554.md]:

| calibration queries | 1 point: 8-bet / plug-in | 2 points | 5 points |
|---|---|---|---|
| about 1,900 | 6.3% / 7.7% | 14.8% / 16.3% | 34.8% / 36.4% |
| 800 | 2.8% / 4.8% | 10.1% / 13.8% | 27.9% / 30.8% |
| 400 | 0.0% / 0.0% | 6.7% / 9.7% | 25.0% / 29.8% |

Without the permutation the plug-in bound is order-sensitive and saved less on task-ordered data [X22: x22_20261030_215507.md]. With the empirical Bernstein bound about 1,000 calibration queries are needed to beat random escalation [X15].

**Across pairs.** For the 10 cheap/expensive pairs with a price gap (free-signal ranking, full calibration, 2 fold seeds, 3 targets, 30 cells) the guaranteed rule never exceeded the target, while the plain threshold exceeded it in at least one seed in 15 of the 30 cells; the guarantee costs on average 8.3 / 7.3 / 8.0 points of saving at 1 / 2 / 5 points (5.4-11.2 at 5 points) [X31: x31_20261101_182906.md].

**Validity of the whole selection procedure** was checked by simulation on a synthetic population (delta = 0.1): violation rates of 0.0-0.7% for the 8-bet rules [X21b: x21b_20261030_211016.md] and 0.0-1.3% for the plug-in rule with permuted losses, also when the sample is stored sorted by score [X21c: x21c_20261030_215853.md]. These are applications of known techniques (Section 3.6).

**On a new task type** the guarantee is much more expensive. With the other four tasks as source, the held-out task normalised with its own unlabelled features, and k labelled queries of the new task, the guaranteed saving at the 5-point target is [X23c: x23c_20261030_223935.md]:

| held-out task | k = 100 | 200 | 400 | 600 |
|---|---|---|---|---|
| LiveCodeBench | 2.2% | 8.9% | 13.3% | 15.5% |
| MMLU-Pro | 6.2% | 17.3% | 20.6% | 21.2% |

At the 2-point target nothing is certified below k = 400 (savings 0.7-2.8% above it). Warm-starting the bound with the source tasks' loss statistics (transfer-informed betting) changes the savings by less than 1.5 points.

## 4.10 Accuracy-first regime
At a target of zero loss the honest saving of ranking C is 3.2%, at half a point 11.0%; for a target above always-gpt-5 every ranking falls back to gpt-5 (0% saving) [X18: x18_20261030_202859.md]. The perfect selector between the two answers would reach 0.883 (+2.6 points), and the cheap model's features predict gpt-5's errors among the queries the cheap model gets right with AUROC 0.70 (0.77 on LiveCodeBench), which is probably a difficulty signal and is not exploited by any of the routers [X19, X19b: x19_20261030_203402.md, x19b_20261030_203448.md]. Large savings need a loss of several points.

## 4.11 Negative results
Hidden-state probes of the cheap model: AUROC +0.009 alone and +0.018 combined, no saving gain [X13: x13_20261024_201626.md]. Query embeddings add nothing to the post-answer signal [Q4: q4_20261024_171850.md]. A three-tier cascade through DeepSeek-R1 saves 47.9% against 47.8% for two tiers at 5 points, within seed noise [X4: x4_20261030_200436.md]. Hard-decision models (Strands Decider, StartLux-Decision) were audited for calibration only (ECE about 0.065, AUROC about 0.875 on a separate benchmark) and were not compared as routing signals [E0].

A second benchmark was examined for the task-type question (RouterEval leaderboard correctness matrices: 3,811 common models on 38 sub-benchmarks of one leaderboard family, accuracy only, no cost). With random pools of 3-20 models, choosing the best model per sub-benchmark closes only 4-14% of the gap between the best single model and the per-query oracle [X26: x26_20261101_144139.md], far from the 72% reported by a published task-type study on another benchmark. The setting differs from ours (many models of similar quality ranking, no cost, no cascade), so it neither confirms nor contradicts the cost-aware result of Section 4.4: it shows that the size of a task-type effect depends on the pool and on the objective.

## 4.12 Reading the tables
(1) Numbers for the same router differ by up to a point between scripts because the number of fold seeds and the threshold grid differ (cascade C at 5 points: 47.8% with 5 seeds, 48.9% for seed 0 and 47.9% mean of 3 seeds in the bootstrap run). (2) Pooled results are dominated by two datasets (LiveCodeBench, MMLU-Pro: 84% of the queries). (3) Costs are the benchmark's billed prices with its hosted Qwen3-8B reasoning traces; with other prices the ranking of designs changes (Section 4.6). (4) One cheap model has probability features.
