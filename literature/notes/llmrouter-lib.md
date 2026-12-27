# LLMRouter: open-source library for LLM routing (UIUC ulab; GitHub ulab-uiuc/LLMRouter; paper arXiv 2608.06867)

Read status: README read in the first ~330 lines and lines 330-420 and 547-750 (installation, API keys and endpoints, data pipeline, plugin system, custom tasks). NOT read: the arXiv paper itself, xRouteBench section, OpenClaw integration, ComfyUI, the code, the docs site.
Date read: 2026-10-14
License: MIT. Install: `pip install llmrouter-lib` (README says v0.3.1 in 2026-02). Python 3.10.

## What it provides (README claims)
- 16+ routers in 5 families: single-round (knn, svm, mlp, racerrouter, mf, elo, routerdc, automix, hybrid_llm, graphrouter, causallm_router, smallest_llm, largest_llm), multi-round (router_r1), multimodal (tsrouter), personalized (gmtrouter, personalizedrouter), agentic (knnmultiroundrouter, llmmultiroundrouter). `racerrouter` is described as "Robust adaptive cost-efficient routing" (name similar to RACER; I did NOT check whether it is the same method).
- Unified CLI: `llmrouter train --router <name> --config <yaml>`, `llmrouter infer ...`, `llmrouter list-routers`; Gradio chat UI; ComfyUI visual pipeline builder; OpenAI-compatible server ("OpenClaw Router").
- Data pipeline (3 steps): generate query JSONL from 11 benchmarks (Natural QA, Trivia QA, MMLU, GPQA, MBPP, HumanEval, GSM8K, CommonsenseQA, MATH, OpenbookQA, ARC-Challenge), embed LLM candidates, call LLM APIs and evaluate.
- Routing data record format (README example): {task_name, query, ground_truth, metric, model_name, response, performance (0-1), embedding_id, token_num}. I.e. one row per (query, model) with a performance score. This is exactly the per-model outcome format that routers (and calibration of "will this model be correct") need.
- LLM candidates JSON: per model {size, feature, input_price, output_price, model, service, api_endpoint}; supports local servers (Ollama, vLLM, SGLang) with empty API key for localhost; round-robin over multiple API keys per service; NVIDIA endpoints with free keys mentioned for testing.
- Plugin system: subclass MetaRouter, implement route_single(query_input) -> {"model_name": ...} and route_batch; discovered from ./custom_routers, ~/.llmrouter/plugins, or $LLMROUTER_PLUGINS. Example plugin routers included: RandomRouter, ThresholdRouter (trainable, difficulty estimation), RouteFMPluginRouter. Custom tasks and metrics via decorators @register_prompt and @evaluation_metric.
- Paper claims (README news): "learned routers outperform the strongest fixed-model baseline by 14.6% relatively"; introduces xRouteBench (HF: ulab-ai/xRouteBench). Not verified by me.

## From the arXiv paper (2608.06867v1, 2026-08-07; READ lines 1-750 of 34 pages: abstract, formulation, xRouteBench, library, setup, start of main results; NOT read: remaining results, appendices)
- Unified formulation: routing as a sequential decision process; objective pi* = argmax E[perf(y|q) - lambda * cost(trajectory)]. A router = five components: context encoder, model encoder, scoring function g, decision rule d, learning signal L. "Greedy argmax is optimal for the objective only when lambda = 0"; cost-aware decision rules threshold a quality gap or accept/escalate in cascades.
- Interface in code: subclass MetaRouter (route_single / route_batch) + optional BaseTrainer with loss_func (pointwise, pairwise or trajectory reward). YAML config sets candidate pool and objective weights. Evaluation module sweeps the trade-off weight to trace the performance-cost frontier; supports "performance-first, cost-sensitive, or hybrid operating points".
- xRouteBench: 4,767 test instances, five tracks (generic LLM tasks incl. MMLU, MMLU-Pro, ARC-C, OpenBookQA, GSM8K, MATH, MBPP, HumanEval ...; memory; vision; time series; personalized). 18 candidate open-weight models (7B to 671B) via Together API and NVIDIA NIM. Score = alpha*perf - beta*cost with five weight settings from (1.0, 0.0) to (0.2, 0.8).
- Table 2 (performance-only, average over tracks): Smallest-LLM 37.94, Largest-LLM 38.72, kNN 41.30, SVM 45.10, MLP 39.34, MF 38.69, Elo 44.68, Hybrid LLM 40.20, RouterDC 36.32, GraphRouter 45.46 (best average), CausalLM 38.22; multi-turn Router-R1 22.30, kNN-MultiRound 23.20, LLM-MultiRound 22.37 (they use Qwen2.5-3B-Instruct as base model). On Generic LLM Tasks RouterDC 80.56 and GraphRouter 80.54 vs Largest-LLM 70.29. Authors' reading: no single router dominates; learned routers beat the strongest fixed model (14.6% relative, claimed in abstract); multi-turn routing does not consistently beat single-turn.
- My reading of the numbers: several routers are close to or below Largest-LLM on average (MLP 39.34, MF 38.69, RouterDC 36.32), so the gain depends on router and track.

## Why it matters for us
1. It already IS the "industry-like routing framework". Building another from scratch would duplicate it; implementing OUR contribution (calibrated confidence + cost-aware threshold + Decider / GEPA routers) as a PLUGIN router on top of it is a way to look like a real framework with little code, plus gets baselines and CLI for free. To decide with the supervisor.
2. Its routing-data record format is a ready template for the dataset spec we can propose to the supervisor (query, model_name, response, performance, token_num).
3. Its router interface returns only a model name: a confidence or probability is not part of the interface, so calibrated confidence would be an extension (e.g. route_single could also return a score).

## Risks / unknowns
- Library maturity and how well it runs on Windows (our machine is Windows 11); not tested.
- The ThresholdRouter example and `racerrouter` could overlap with parts of our plan; read their READMEs before claiming novelty.
- Cost model in the library (input_price / output_price, token_num) is API-price based.
