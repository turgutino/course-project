# Calibration-Aware Uncertainty Cascades for Efficient Heterogeneous Model Collaboration (arXiv 2609.11446v1, 2026-09-10)

Authors: Yilin Zhang*, Han Jiang*, Cai Xu, Ying Liu, Wei Zhao (Xidian University)
Read status: READ main body up to the start of the experiments (abstract, intro, related work, method, theory, setup, Table 1; lines 1-760 of 1,845 of extracted full text, PDF downloaded directly). NOT read: remaining experiment text (vision results, 3-model chains, fusion analysis, ablations), appendix. Replaces the earlier summary-tool note.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2609.11446

## Method (exact)
- Task shape: finite candidate set (MCQ options or image classes); each model gives logits.
- Per-model calibration: ONE scalar temperature T_m fit by NLL on a calibration set D_cal. Calibrated confidence p_m(x) = max softmax(z_m/T_m).
- Shared stopping threshold tau0 = the large model's accuracy on D_cal. Accept small model if p_s(x) >= tau0, else call the large model.
- Selective fusion after deferral: compute complementarity rate CR = (N_gain - N_loss)/N_cal on D_cal among samples where p_s > p_l (N_gain: small right and large wrong; N_loss: reverse). Fuse only if CR > 0. Fusion: standardized calibrated logits weighted by confidence.
- CAUC-RF: recursive fusion along a chain of M models with pairwise temperatures (alpha_j, beta_j) fit on D_cal; threshold tau_B chosen on a separate cascade-validation set D_val to meet a cost budget B.
- Theory: Prop 1: P(correct | p >= tau) >= (tau - eps)/q_tau, with eps = E|eta(P) - P| (calibration error), q_tau = accepted fraction. Prop 2: regret of the unified threshold vs oracle <= eps_s (average calibration error). Both are simple; the proofs are one-line.

## Data and baselines
6 MCQ benchmarks (MMLU, LogiQA, MathQA, MedMCQA, PIQA, SocialIQA) + vision (Caltech256, iWildCam ID/OOD, ImageNet). Main pair Ministral-3-8B -> Gemma-4-26B; chain Qwen3.5-4B -> Ministral-3-14B -> Gemma-4-31B. Baselines: RouterDC, Benchmark Routing, RouteLLM, GraphRouter, EmbedLLM; FrugalGPT, Margin Sampling, Post-Hoc-Embed; Asymmetric Duo ensemble. Splits: original validation set halved into D_cal and D_val (PIQA, MedMCQA use original validation as test and take D_cal/D_val from a training pool). Routers "performance-first", cascades "approximately cost-matched". All use saved model outputs.

## Table 1 numbers I checked (Ministral-8B -> Gemma-26B)
- MMLU: 8B 75.94, 26B 79.08 (cost 26), CAUC 80.57 (cost 20.44), Asymmetric Duo 80.65 (cost 34), Margin Sampling 79.80 (cost 20.34).
- LogiQA: 26B 58.22, CAUC 59.60 (24.51). MathQA: 45.89 -> 47.98 (24.20). MedMCQA: 65.48 -> 67.97 (20.77). PIQA: 89.61 -> 90.04 (20.00). SocialIQA: 76.44 -> 76.39 (20.43).
- CAUC beats the large model alone by about 0.5-2.5 points while cost is 20-24.5 vs 26. Most of the gain over the large model must come from fusion, since an early-stop cascade alone usually cannot exceed the large model; the paper's own CAUC and CAUC-RF are almost identical here. The difference from the strongest cascade baseline (Margin Sampling) is small (for example MMLU 80.57 vs 79.80; PIQA 90.04 vs 89.61; SocialIQA 76.39 vs 76.17; LogiQA 59.60 vs 58.68).
- COST = parameter count in billions (8, 26), not dollars or latency. The "~47% avoided calls" in the abstract is a call fraction; the savings in Table 1 are about 6-23% of the large model's parameter cost per benchmark (my arithmetic from the table, 20.0-24.5 vs 26).

## What it does NOT do
No query-specific routing (decision uses only the small model's calibrated confidence); no free-form generation; cost not in money or latency; calibration needs option-level logits (white-box); no finite-sample guarantee; calibration set size is the size of half of a benchmark validation set (small for some benchmarks; I did not check the exact sizes).

## Useful for us
- Simplest strong calibration baseline: temperature scaling per model, shared reliability threshold, no router training.
- The idea of using the LARGE model's accuracy as the stopping target tau0 is neat; compare with UCCI's explicit cost-accuracy optimization.
- Honest comparison to remember: gains over strong cascade baselines are small; reviewers may ask whether our gains exceed such differences.

## To verify
- ECE reported for the calibrated models (not seen in the portion I read), and fusion contribution ablation.
