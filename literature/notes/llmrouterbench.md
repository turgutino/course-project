# LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing (arXiv 2601.07206v1, 2026-01-12)

Authors: Hao Li*, Yiqun Zhang*, Zhaoyan Guo*, Chenxu Wang* et al. (Shanghai AI Laboratory, NWPU). Code/data: github.com/ynulihao/LLMRouterBench
Read status: PARTIAL, lines 1-210 (abstract/intro), 465-545 (metrics), 640-710 and 805-1060 (key findings) of ~21 pages. NOT read: related work, benchmark construction details, appendix tables, latency analysis.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2601.07206

## What it is
400K+ instances, 21 datasets (code, math, knowledge incl. HLE, SimpleQA, MMLU-Pro, logical, affective, agentic, instruction following), 33 models (13 recent flagship, 5 proprietary, 20 lightweight), about $2.7K API cost and about 1K GPU hours. 10 routing baselines (RouterDC, ModelSAT, EmbedLLM, Avengers, Avengers-Pro, RouteLLM, GraphRouter, FrugalGPT, HybridLLM, OpenRouter). Two paradigms: performance-oriented and performance-cost.

## Metrics (verified)
Baselines: Random Router (R), Best Single (B: best average accuracy in hindsight), Oracle (O: for each instance, a correct model if any, cheapest among them).
Performance setting: AvgAcc; Gain@b = mean over datasets of (Acc(a)/Acc(b) - 1) for b in {R, B}; Gap@O = mean(1 - Acc(a)/Acc(O)).
Performance-cost: PerfGain = AvgAcc(theta*)/AvgAcc(B) - 1 at the max-accuracy configuration; CostSave = 1 - Cost(theta_dagger)/Cost(B) at the least-cost configuration with accuracy >= Best Single; Pareto frontier over all router configurations and single models; ParetoDist = distance to the frontier.

## Key findings (verified in text I read)
1. Models are complementary; no model wins every domain (math led by Intern-S1-mini / Qwen3-8B, code by Qwen-Coder / Fin-R1 etc.).
2. Leading routers (EmbedLLM, GraphRouter, ModelSAT, Avengers) perform about the same; Avengers does it via clustering with no neural network training. Authors: lightweight routers may suffice in practice.
3. Still far from the Oracle, mainly through "model-recall failure": when only one or a few models are right, routers miss them. On queries where at most 3 experts answer correctly (410 queries, 11.9% of the test set) Avengers and EmbedLLM reach only 24.6% and 23.2% accuracy.
4. Embedding backbone barely matters (swapping gte-qwen2-7B-instruct for all-MiniLM-L6-v2 or nli-bert-base changed little).
5. Diminishing returns with pool size; a well-chosen small subset (top-k by average accuracy) beats random subsets; careful pool curation can outweigh scaling the pool.
6. Performance-cost (Figure 7, relative to GPT-5 as Best Single): top routers reach up to +4.0% accuracy and up to 31.7% cost saving; several routers fail to beat Best Single; binary routers (HybridLLM, FrugalGPT) struggle to save cost while keeping accuracy; OpenRouter -24.7% accuracy vs GPT-5 (its pool is platform-defined and differs, per footnote). Avengers-Pro nearly dominates the Pareto frontier (ParetoDist about 0.001 vs 0.037-0.394 for others).

## Why it matters for us
- ALWAYS report Best Single, Random, Oracle and Gain@B / Gap@O alongside any router result: many published routers do not reliably beat Best Single.
- "Model-recall failures" (the few queries where only one model is right) are where calibrated uncertainty / Decider-like probes could help; we can report accuracy on the "only 1-3 models correct" slice.
- Pool curation matters: with the supervisor's dataset (probably a small pool), compute Oracle gain from each added model.
- Clustering-based Avengers is a strong cheap baseline to include.
- Dataset ties with LLMRouter: LLMRouterBench data is used by the prefill-activation paper; adapters exist for public routers.
