# Chapter 1. Introduction (DRAFT, 2026-10-30; not reviewed by the supervisor)

## 1.1 Motivation
Large language models differ widely in price: on the benchmark used here a call to the flagship model gpt-5 costs about thirty times as much as a call to the open 8-billion-parameter reasoning model Qwen3-8B hosted by the benchmark provider (the cheap model costs 3.4% of the expensive one per query on average [X5]). Many queries do not need the flagship: the cheap model answers 68% of the queries of five reasoning benchmarks correctly, against 86% for the flagship. A system that sends each query to the cheapest model that is good enough could cut cost, if it can tell which queries those are.

## 1.2 Problem
Two designs are studied. A *router* picks one model before any call. A *cascade* calls the cheap model first and escalates to the expensive one when the cheap answer is not trusted; it pays for the cheap call on every query. In both, a score estimates how likely the cheap model is to fail, and a threshold on the score turns it into a decision. Following the supervisor's priority, the objective is accuracy first and cost second: keep the accuracy within a stated tolerance of always calling the expensive model, and then save as much cost as possible. The requirement that the stated tolerance holds on queries not used for tuning (a *realised* tolerance), and ideally with a statistical guarantee, is central.

## 1.3 Research questions
1. Does the cheap model's own token-probability profile of its answer tell when it is wrong, and how much cost can an honest cascade save with it?
2. Does ranking escalations by expected accuracy gain per unit cost improve on ranking by failure probability alone?
3. How much of the saving comes from the signal, and how much from knowing the task type or the price ratio?
4. Do calibrated thresholds transfer to a new task type, and how many labelled queries are needed to recalibrate?
5. What can be guaranteed in finite samples, and what does the guarantee cost?

## 1.4 Contributions
- An honest evaluation protocol (cross-fitted scores, thresholds chosen on training data only, realised held-out accuracy and cost, several fold seeds, paired bootstrap) and its application to a cascade and a direct router on LLMRouterBench (Chapters 3-4).
- Evidence that the cheap reasoning model's own aggregated token probabilities predict its errors (AUROC 0.85-0.86) and that cost-aware ranking raises the realised saving at 5 points from 34.0% to 47.8%, mostly through the division by the predicted cost, as a benefit-regression baseline shows (Chapter 4.3).
- A decomposition showing that at a 5-point tolerance a router that knows only the task type matches this saving (47.9%), and that the own-probability signal adds a significant saving only at tight tolerances and within a task type (Chapters 4.4-4.5): a caution for the evaluation of routers.
- Quantified limits: thresholds do not transfer across task types; a few dozen labelled queries recalibrate them only roughly; the saving collapses when the cheap model is not much cheaper (across 20 cheap/expensive pairs it needs a real price gap); accuracy-first targets leave small savings (3.2% at zero loss) (Chapters 4.6-4.10).
- A tested software package that reproduces the main results exactly from configuration files (the honest cascade, the cost-aware rankings, the direct router and the guaranteed thresholds; the other experiments remain scripts with documented commands in REPRODUCE.md), including a finite-sample guarantee on the accuracy loss. The guarantee technique is known from earlier work; our part is the application and the measured calibration size (Chapter 3.6).
Negative results are reported with equal weight (hidden-state probes, query embeddings, a third tier).

## 1.5 Scope and limits
One cheap model (the only one for which probability features were computed), one benchmark with five datasets and 2,435 queries, benchmark-billed costs. Claims of novelty are not made; the closest related work is reviewed in Chapter 2.

## 1.6 Structure
Chapter 2 reviews related work, Chapter 3 the methods, Chapter 4 the experiments, Chapter 5 discusses the results and concludes.
