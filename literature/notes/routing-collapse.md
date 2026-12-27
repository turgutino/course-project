# When Routing Collapses: On the Degenerate Convergence of LLM Routers (arXiv 2602.03478v1, 2026-02-03)

Authors: Guannan Lai, Han-Jia Ye (Nanjing University). Code: github.com/AIGNLAI/EquiRouter. Preprint.
Read status: READ lines 1-460 of ~17 pages (abstract, intro, related work, definition, diagnosis, start of EquiRouter section). NOT read: EquiRouter details, experiments tables, RCI definition details, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2602.03478

## Claim
As the cost budget grows, learned routers that predict a scalar score per model converge to calling the strongest (most expensive) model almost always ("routing collapse"), while the oracle uses GPT-4 for fewer than 20% of RouterBench queries. Seen on RouterBench (11 models) and the multimodal MMR-Bench (MLPRouter and GraphRouter nearly always use the single strongest model; EmbedLLM and AvengersPro put over 80% on the two strongest).

## Diagnosis (verified in text)
- Not a generalization problem: collapse persists when routers are trained and evaluated on the same data (Appendix B.1 protocol, not read).
- Cause: objective-decision mismatch. Routing is an argmax over a budget-feasible set, so only the ORDER of predicted scores matters; near-ties are common, so small prediction errors flip the choice.
- RouterBench has near-ties almost everywhere: at the largest budget, Pr(margin between best and second-best model <= 0.05) = 94.90% (tie rate also 94.90%). I.e. in 94.9% of RouterBench queries the best and second-best models perform identically or nearly so.
- Controlled test: adding Gaussian noise to the oracle's per-model scores progressively produces collapse.

## Proposal (abstract and intro only)
EquiRouter: learn per-instance model rankings instead of scalar scores, with lightweight model representations; new metric Routing Collapse Index (RCI) = fraction of queries where the router makes a dominated choice or misses a strictly cheaper model with comparable performance. Claims: about 17% cost reduction on RouterBench at GPT-4-level performance, 12% on MMR-Bench (numbers from abstract/intro; tables not read).

## Why it matters for us
- Matters mainly for the later COST stage. In the performance-first stage the objective is accuracy, but near-tie structure in the data still matters: with binary 0/1 correctness many models tie, and a router/threshold that is "right" on tied queries is not informative.
- Report which fraction of our dataset queries are ties (all models right or all wrong): these queries cannot separate routers; evaluate also on the informative subset.
- Add a decision-level metric to our evaluation (e.g. cheaper-model usage at equal accuracy, RCI-like), not only accuracy-cost curves.
- A router that outputs calibrated probabilities for each tier and compares them (rank-based decisions) is exposed to the same near-tie fragility; thresholds on calibrated "cheap suffices" probability (cascade style) avoid argmax over near ties.
