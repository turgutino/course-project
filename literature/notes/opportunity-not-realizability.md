# Opportunity Is Not Realizability: Selection-Valid Diagnostics for Multi-LLM Routing (arXiv 2608.08265, 8 Aug 2026)
Authors: Shihab (Iowa State), Ahsan, Swaqeeb (BRAC University). Read status: READ abstract, introduction, related work, setup/estimands, selection-valid inference (statements of theorems 1-8), confirmatory design and the first confirmatory results table; NOT read: appendices (proofs, pilot, per-router tables) and the second half of the results. Date read: 2026-10-22.

## Core ideas
- Three separate quantities: (1) outcome-oracle opportunity G_out = P(any model correct) - best fixed model accuracy; (2) signal-restricted opportunity G_Z = what a Bayes-optimal router could get from a declared PRE-answer signal Z (prompt, task tag, embedding); (3) realized gain of a trained router on untouched test data, which can be negative. Ordering 0 <= G_Z <= G_out. Signals computed from candidate responses are POST-answer signals with a different cost regime.
- Selection problem: choosing the best fixed model on the same sample and then running a paired test is invalid. They give Clopper-Pearson-based confidence intervals for G_out that stay valid after selecting the best model, simultaneous intervals over a router family (Bonferroni), exact certificates for finite signals, and a (1 - 1/e) greedy guarantee for building complementary model pools (submodular coverage).
- Route by predicted per-model correctness probability, not by one arbitrary class label per query (multi-correct items otherwise become noisy multiclass labels).

## Empirical audit
8 small checkpoints from 6 families (TinyLlama 1.1B to Mistral 7B) on ARC-C (300), HellaSwag (300), GSM8K (200), MMLU (300), plus code and factual QA; 50/50 calibration/test split, test opened once, routers cross-fitted 5-fold. Oracle gap certified at 9.7 to 30.7 points on every task, yet the strongest deployable prompt router recovers only 7.5 to 14.4% of it, and the simultaneous interval for the best of 11 tested policies has lower limit zero on all four datasets. Conclusion: strong routers beat the best fixed model, and most of the gap remains.

## Limits
Small pools (small models), small n (200-300 per dataset), accuracy only (the cost-aware extension is in an appendix), one hardware setup; the theory applies standard tools carefully; the authors say the oracle-vs-fixed comparison itself is not new.

## Consequences for us (my reading)
1. Report our headroom as the three-level ladder, not just oracle minus best single. Our "+19 points with 20 models" is G_out; the realistic target is a small fraction of it (they find 7.5-14.4%).
2. Use selection-valid or at least held-out evaluation: pick the baseline model on a calibration split and evaluate on a split opened once; report McNemar / paired bootstrap, not raw point gaps.
3. Be explicit whether a signal is pre-answer (query only, e.g. Decider/StartLux reading the query) or post-answer (needs the cheap model's output or logprobs). The cost accounting differs: post-answer signals require running the cheap model first.
4. A failed router only lower-bounds its hypothesis class; do not over-read negative results.
