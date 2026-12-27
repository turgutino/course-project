# Unsolvability Ceiling in Multi-LLM Routing: An Empirical Study of Evaluation Artifacts (arXiv 2605.07395v1, 2026-05-08)

Authors: Saloni Garg (Independent Researcher), Amit Sagtani (San Francisco State University). Preprint.
Read status: READ lines 1-520 of ~12 pages (abstract, setup, oracle distribution, artifact analysis 5.1-5.3, Tables 1-9). NOT read: router training results (section 8), cross-family validation (section 7), recommendations (section 9), appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2605.07395

## What it argues
Claimed routing headroom ("queries no model can solve" and "queries only a big model can solve") is inflated by evaluation artifacts, and those artifacts also distort the labels routers are trained on.

## Setup (verified)
51,689 queries x 4 tiers = 206,756 query-model pairs. Sources: ShareGPT 16,318, Alpaca 15,000, MedQA 10,000, MMLU 9,951, MBPP 256, HumanEval 164. Tiers: Gemma 4 E2B, E4B, 26B-A4B (MoE, ~4B active), 31B on H100 with vLLM, greedy, thinking disabled. Primary judge: gemma-4-26b-a4b-it with a 0/1/2 rubric (SAME weights as one evaluated tier - flagged by the authors as a limitation). Exact-match checking of letters on MMLU and MedQA. Generation budgets: MMLU 256 tokens, MedQA/Alpaca/ShareGPT 512, code 1,024.

## Three artifacts (their decomposition)
1. Judge vs exact-match misalignment: MMLU judge scores are lower than exact-match by 10.9 pp (E2B) to 23.8 pp (31B); on MedQA the sign flips for large models (+5.9 pp and +5.5 pp: fluent medical prose scores 2 despite a wrong letter).
2. Truncation: budgets are binding - 65% of MMLU and 57% of MedQA responses truncated; truncated responses get low judge scores.
3. Format mismatch: parse failure 5.4% to 12.4% on MMLU (E2B worst), 0.6% to 5.2% on MedQA; inflates apparent unsolvability preferentially for small tiers.
Exact-match accuracies (Table 7): MMLU E2B 53.2, E4B 62.1, 26B-A4B 77.0, 31B 82.1; MedQA 42.9, 59.0, 78.4, 83.3. Judge-derived MMLU 31B was 58.3 vs exact-match 82.1.
Routing gain MMLU E2B->31B: judge 15.9 pp vs exact-match 28.9 pp. Combined distortion 10.3-13 pp, up to 13-17 pp with truncation (as claimed in abstract).

## Routing label collapse (claimed in abstract and Section 1; training section not read)
Oracle label = cheapest tier with judge score 2. Distribution: E2B 79.3% of solvable (50.3% of all queries), E4B 14.0%, 26B-A4B 13.1%, 31B 5.5%, none/unsolvable 17.0% (Table 5; the two percent columns in the paper use different bases). Unweighted routers (logistic regression on hand features, MLP, DistilBERT) reportedly collapse to predicting the majority tier; controls with random features and shuffled labels give the same behaviour, so the collapse is caused by the label marginal.
New metric: ceiling-normalized accuracy CNA = router score-2 rate / empirical ceiling (fraction solved by at least one tier).

## Why it matters for us
1. The supervisor's dataset defines what "correct" means. Questions to ask: how is correctness determined (exact match vs LLM judge), what generation budget/truncation, how are answer formats parsed?
2. If most queries are solvable by the cheapest model, routers trained on "cheapest correct tier" labels collapse to "always cheapest"; need class-weighted/cost-sensitive objectives, and a metric that is not fooled by a trivial majority policy (report the always-cheapest and always-strongest baselines).
3. Judge = tier weights is a conflict of interest; avoid LLM-judge labels that share weights with a candidate; prefer exact-match/verifiers where possible.
4. Single independent-researcher preprint; numbers not independently verified.
