# RouteLLM: Learning to Route LLMs with Preference Data (arXiv 2406.18665v4, ICLR 2025)

Authors: Isaac Ong*, Amjad Almahairi*, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph Gonzalez, Waleed Kadous, Ion Stoica (UC Berkeley, Anyscale, Canva)
Read status: READ lines 1-590 of ~16 pages (abstract, intro, related work, formulation, metrics, methods, experiments up to adaptability). NOT read: adaptability results (Table 4 onward), appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2406.18665

## Problem and method (verified)
Binary routing between a strong model (GPT-4-1106-preview) and a weak one (Mixtral-8x7B). Win-prediction model P(strong wins | q) from preference data; threshold alpha turns it into a decision: weak if P < alpha else strong. Single model call per query (no cascade).
Data: 80K Chatbot Arena battles, pruned to 65K pairs among 64 models; models clustered into 10 tiers (top two tiers = "strong", third tier = "weak") to reduce sparsity (less than 0.1% label overlap per model pair otherwise). Augmentation: D_gold (about 1,500 MMLU validation questions with correctness comparisons; under 2% of data) or D_judge (about 120K Nectar queries, weak answers by Mixtral, GPT-4-judge labels, about $700).
Routers: similarity-weighted Bradley-Terry ranking (no training), matrix factorization, BERT-base classifier, Llama-3-8B causal-LM classifier.

## Metrics (verified definitions)
PGR = (r(router) - r(weak)) / (r(strong) - r(weak)); APGR = average PGR over the call-percentage axis (approximated with 10 call levels); CPT(x%) = minimum fraction of strong-model calls needed to reach PGR x%.

## Results (verified tables)
- MT Bench: Arena-only: MF CPT(50%) 25.32%, APGR 0.580 (+16% vs random 0.500); BERT 0.391 (-21.8%, worse than random), causal LLM +14.6%, SW ranking +22.1%. With Arena + judge data: MF CPT(50%) 13.40%, APGR 0.802 (+60.4%); BERT 0.751 (+50.2%).
- MMLU (5-shot): Arena-only routers are at random level (BERT +0.5%, causal -0.2%, MF +4.9%, SW -5.4%) because MMLU is out-of-distribution; adding 1,500 golden-labeled MMLU validation samples gives APGR 0.572-0.603 (+14% to +21%).
- GSM8K (8-shot): Arena-only routers are WORSE than random (APGR 0.438-0.475, -4% to -12%); with judge-augmented data +6.9% (BERT), +25.3% (causal LLM), +13.8% (MF), +14.3% (SW).
- Headline claim: over 2x cost reduction at about 95% of GPT-4 quality on MT-Bench (CPT(50%) score 8.8 vs GPT-4 9.3; MMLU CPT(50%) score 75 = 92% of GPT-4's 81; GSM8K 75 = 87% of 86).
- Authors attribute poor high-capacity performance on small data to the low-data regime.

## Why it matters for us
- Shows how fragile routers are out of distribution: routers trained on general chat preference data are at or below random on MMLU/GSM8K until in-distribution labeled data is added. This is exactly why calibration/recalibration on target-domain data (the supervisor's dataset) is needed.
- Metric definitions (PGR, APGR, CPT) to report next to RouterXBench's AUROC/LPM/MPM/HCR.
- Routing between exactly two models using a single call; no uncertainty/calibration component.
- Preference labels (human or GPT-4-judge) differ from correctness labels; our setting (supervisor outcomes) is closer to D_gold.
