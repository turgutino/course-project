# CP-Router: An Uncertainty-Aware Router Between LLM and LRM (arXiv 2505.19970v1, AAAI 2026 version exists)

Authors: Jiayuan Su, Fulin Lin, Zhaopeng Feng et al. (Zhejiang University and others)
Read status: READ sections 1-4.1 (intro, conformal prediction background, method, experimental setup; lines 1-650 of 1,962 of extracted text from the arXiv v1 PDF). NOT read: results tables in full, ablations, open-ended QA extension, appendices. The AAAI version may differ from v1.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2505.19970

## Problem
Large reasoning models (LRMs) "overthink" simple prompts (huge token use, sometimes lower accuracy). Route each prompt to a cheap LLM or an expensive LRM.

## Method
- Multiple-choice QA only (extension to open-ended QA is claimed in the abstract; not read).
- Take the LLM's softmax over the option letters (A/B/C/D); nonconformity S(x,y) = 1 - f(y). Conformal threshold q = ceil((n+1)(1-alpha))/n quantile on a calibration set. Prediction set C(x) = {y : S(x,y) <= q}.
- Routing rule: set size 1 -> keep the LLM answer; size > 1 -> send to the LRM.
- Problem they identify: the error rate alpha is arbitrary and a bad alpha gives a poor spread of set sizes. Their fix, FBE (Full and Binary Entropy): FBE = beta * H(full set-size distribution) + H(singleton vs non-singleton); choose alpha* = argmax FBE over a grid.
- IMPORTANT (my reading of Eq. 4-5 text): FBE is computed "on the test set" prediction sets to pick alpha. It is label-free, but it means alpha is selected using the test inputs, not a separate validation set. Check the appendix pseudocode before treating the pipeline as clean.

## Setup
LLM/LRM pairs: Llama-3.1-8B / R1-Distill-Llama-8B, Qwen2.5-14B / R1-Distill-Qwen-14B, DeepSeek-V3 / DeepSeek-R1. Benchmarks: MMLU-STEM (elementary, high school, college math), STEM-MCQA, GSM8K, GPQA, LogiQA, CN-Chemistry. Baselines: single model, random, top-1 probability, response entropy, Dynathink (majority-vote routing), Explicit (self-awareness routing). Metrics: Acc, TRR (token reduction ratio vs LRM, including routing tokens), U_token (accuracy gain per token usage ratio).
First table fragment seen (Llama-3.1-8B pair): LLM alone 41.6 / 31.9 / 31.2 (elementary / high school / college math) vs LRM 79.9 / 70.4 / 58.8; so on math the LRM is far better, and LLM is better on CN-Chemistry (0.821 vs 0.718 for the 14B pair, from Figure 4a).

## Key observation worth keeping
Fig. 4: average prediction set size correlates with which model is better: CN-Chemistry average set size 1.17 (LLM better), GPQA 3.26 (LRM better). Supports "set size = difficulty proxy".

## Results text (read lines 1196-1260, 2026-10-14)
Token utility U_token = (Acc - Acc_LLM) / (1 - TRR). Authors' summary of Table 1: CP-Router has the highest token utility on all 6 benchmarks with the Llama pairing and on 5 of 6 with the Qwen pairing; in the single Qwen case where the Explicit baseline is higher in utility, its accuracy is 19% lower than CP-Router's. Example: College Math (Llama pairing) CP-Router surpasses the LRM's accuracy by 1.2% while using fewer tokens. TRR varies by benchmark (Elementary Math with the Qwen pairing 22.8%; High School and College Math lower), which they read as adaptive routing from prediction uncertainty. Larger models (DeepSeek-V3 vs DeepSeek-R1) were tested only on GPQA for compute reasons (accuracy up while avoiding part of the R1 calls). I did not extract the Table 1 cell values.

## Limits (mine and from other sources)
- Needs option-level logits from the LLM (white-box); MCQA-centered.
- Marginal coverage only; the ACL SRW 2026 conformal-routing paper (read) states CP-Router is output-dependent (needs LLM logits) and gives marginal coverage, not a bound on failures among routed queries.
- It routes between exactly TWO models, and the cost is output tokens rather than money or latency.

## Useful for us
- A second concrete uncertainty-from-single-forward-pass baseline (cheaper than Conformal Cascade's 16 samples).
- FBE: a label-free way to pick alpha; compare with picking the threshold by cost-optimization (UCCI) or a fixed error budget (Conformal Cascade).
