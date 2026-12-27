# Results at a glance (2026-11-01; every number has a result file in runs_lrb/ and a card in experiments/CARDS.md)

Setting unless stated: cheap Qwen3-8B, expensive gpt-5, 2,435 queries of 5 reasoning datasets (LLMRouterBench); always-gpt-5 accuracy 0.857, always-cheap 0.680; "saving" = cost saved against always calling gpt-5 at an accuracy loss of 1 / 2 / 5 points, realised on held-out folds with thresholds chosen on training data only.

| question | answer | card, file |
|---|---|---|
| Does the cheap model's own probability profile predict its errors? | AUROC 0.85-0.86 (answer length alone 0.79, task prior 0.52) | Q1-Q3, honest_20261024_170757 |
| How much does a cascade save, ranked by P(wrong)? | 11.7 / 20.2 / 34.0% | Q8, evalranked_20261030_193419 |
| ... ranked by expected gain per unit cost (ranking C)? | 16.8 / 25.6 / 47.8% | same |
| Where does the gain over P(wrong) come from? | the division by the predicted cost (benefit regression alone 32.4% at 5 points; with cost 47.1%) | X24, x24_20261101_135924 |
| How much is just the task type? | a router that knows only the dataset (+ prompt length) saves 9.3-11.1 / 21.8-23.7 / 47.9-48.5% | X8, x8_* |
| Where does the probability signal matter? | tight tolerances: +7.4 / +4.4 / +0.7 points over the dataset-only router (paired bootstrap, significant at 1 and 2); +6.8 / +3.2 / -0.8 over a free-signal cascade | X12, X29 |
| Inside one task type? | LiveCodeBench 51.0%, MMLU-Pro 54.3% at 5 points against 23-26% for random escalation | X9 |
| Price dependence? | cheap model price x10: cascade 17.2%, direct router 35.2% at 5 points; no price gap: 0-17% | X5, X27 |
| Other pairs? | 20 pairs: dataset-only router 40-75% at 5 points with a strong cheap model and a flagship expensive model; median 20.3% | X27, x27_20261101_144926 |
| Cascade or direct router? | the cascade wins only around a 1% cost ratio (up to +32 points at 1 point with gemini-2.5-pro) | X29, x29_20261101_162859 |
| Do thresholds transfer to a new task type? | no: loss 6.3 / 8.5 points for targets 2 / 5; a few dozen labelled queries recalibrate only roughly | Q9, Q10 |
| Accuracy first? | 3.2% saving at zero loss, 11.0% at half a point; nothing beats always-gpt-5; oracle selector at most +2.6 points | X18, X19 |
| Guarantee on the loss? | plain thresholds violate the target in half of the cells; the plug-in betting rule never did: 7.7 / 16.3 / 36.4% with about 1,900 calibration queries (29.8% at 5 points with 400); costs about 8 points | X22b, X31 |
| Guarantee on a new task type? | 13-21% at 5 points with 400-600 labelled queries; transfer-informed betting does not help | X23c |
| Extensions that did not help | hidden-state probes (+0.009 AUROC), query embeddings, a third tier (47.9% vs 47.8%) | X13, Q4, X4 |
| Second benchmark | RouterEval: no cost or probabilities; task-type lookup closes only 4-14% of the best-single-to-oracle gap | X26, x26_20261101_144139 |
| Is the software reproducible? | 44 unit tests; four packaged commands re-run give identical tables | W2, routerkit/README.md |

Not shown (yet): the probability signal for a second cheap model (X28 waits for a free GPU), any result on the supervisor's dataset, novelty (closest prior work: Bouchard 2026, BARGAIN 2025, Basu 2026; see thesis Chapter 2).
