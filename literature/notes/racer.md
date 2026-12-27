# RACER: Risk-Aware Calibrated Efficient Routing for Large Language Models (arXiv 2603.06616v1, 2026-02-20; preprint)

Authors: Sai Hao, Hao Zeng, Hongxin Wei, Bingyi Jing (SUSTech, CUHK-Shenzhen). Code: anonymous.4open.science/r/RACER-27A9
Read status: READ main body (abstract, sections 1-7 including Table 1, Fig. 2-3 captions; lines 1-830 of extracted PDF text). NOT read: appendices A-D (proofs, base-router details, extra experiments).
Date read: 2026-10-14
Link: https://arxiv.org/abs/2603.06616

## Idea
Take any base router (scores f(x, m) per model). Instead of argmax, output a SET of models guaranteed (distribution-free, finite-sample, exchangeability) to contain a correct model with probability >= 1-alpha, with minimal expected set size ("alpha-Valid Optimal Routing"). A virtual null model m0 allows abstention when no LLM is suitable. The selected models' answers are aggregated by majority vote or weighted vote.

## Method (verified)
- Augmented score for the null model: r(x, m0) = 1 - max_k f(x, k) (high when the router is ambiguous).
- Non-conformity scores tried: router score-gap (RACER-G) and inverse probability (RACER-P). Threshold lambda-hat from the finite-sample rule (n/(n+1)) * empirical risk + 1/(n+1) <= alpha.
- Theorem 4.3: risk <= alpha. Theorem 4.5: risk >= alpha - 2/(n+1) (so not overly conservative).
- Needs ground truth G(x) = set of models that answer x correctly, for every calibration query (i.e., per-model outcomes on every calibration query).

## Experiments
- Benchmarks GSM8K, MMLU, CMMLU, ARC-Challenge; pool of 7 open 7-8B models (Mistral-7B, MetaMath-Mistral-7B, Zephyr, Chinese-Mistral, Dolphin x2, Llama-3-8B); base routers RouterDC, MLPR, KNNR; 100 independent trials.
- Table 1 average accuracy: best single model 57.1; MLPR 57.0 -> 60.3 (RACER-G) / 60.6 (RACER-P); KNNR 59.8 -> 60.8 / 61.2; RouterDC 60.9 -> 61.9 / 62.1 (+5.0 over best single LLM, +3.6 max average gain over a base router). Individual cells vary: e.g. ARC-C RouterDC 56.7 vs RACER-P 56.8, C-MMLU RouterDC 51.0 vs RACER-P 50.6 (no gain or slightly lower).
- Up to 58.6% fewer model calls than full-ensemble aggregation, up to +4.49% accuracy over the ensemble.
- Fig. 2: empirical risk stays under target alpha=0.1 across routers and scores.

## Limits and caveats (mine)
- Gains come largely from AGGREGATING several model outputs (calls 2+ models per query on average); cost is counted as number of model calls, not money or latency. It does not directly compete with single-model cheap-first cascades.
- All candidate models are similar 7-8B models; no big/small cost gap, so "cost-saving vs a frontier model" is not tested.
- Preprint; appendices not read.

## Useful for us
- Shows how to wrap ANY router with a calibrated guarantee and abstention.
- Notation and risk/size metrics could be borrowed to evaluate a Decider-based router (does the model set contain a correct model?).
- Implemented as `racerrouter` in LLMRouter (name match only, not verified to be the same method).
