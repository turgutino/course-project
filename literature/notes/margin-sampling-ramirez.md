# Optimising Calls to Large Language Models with Uncertainty-Based Two-Tier Selection (Margin Sampling) (arXiv 2405.02134v1, COLM 2024)

Authors: Guillem Ramirez, Alexandra Birch, Ivan Titov (Edinburgh, Amsterdam)
Read status: PARTIAL: lines 1-260 of ~15 pages (abstract, intro, related work, problem, strategies, dynamic threshold, setup beginning). NOT read: datasets, results tables, multi-task analysis, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2405.02134

## Method (verified)
- Cascade whose decision criterion is only the small LLM's MARGIN at the first generated token: margin = P(top-1 token) - P(top-2 token); if margin is below a threshold, call the large LLM. No auxiliary model, no labelled data, one small-model call. Focus on short-generation tasks (classification, multiple choice, short QA).
- Baselines: Random routing; Routing (meta-model predicts small-LLM performance; Sakota 2023, Lu 2023); HybridLLM (Ding 2024); FrugalGPT (auxiliary model scores the answer).
- Dynamic threshold: first 10 queries set an initial percentile-based threshold, then updated online from all past queries, to hit a target average cost.
- Models: three pairs: Mistral 7B -> Mixtral 8x7B; Llama-2 13B -> 70B; GPT-3 -> GPT-4; open models run locally on one A100 80GB with 4-bit quantisation. Nine tasks.
- Abstract claim: this simple policy outperforms existing methods in 25 of 27 experimental setups.

## Why it matters for us
- This is the strongest simple, training-free baseline for short outputs, and it is the same signal used in UCCI (top-1 minus top-2 margin) and by Margin Sampling in CAUC's baselines. We should include it, noting that RouterXBench found margin-type output signals near chance (AUROC about 0.50) on open-ended Alpaca/MMLU/Math: the usefulness of margin depends on short, constrained outputs.
- Online dynamic threshold (percentile of past scores) is a practical design for deployment when no validation set exists.
