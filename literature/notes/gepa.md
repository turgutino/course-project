# GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning (arXiv 2507.19457v2, ICLR 2026 Oral)

Authors: Agrawal, Tan, Soylu, Ziems, Khare, Opsahl-Ong, Singhvi, Shandilya, Ryan, Jiang, Potts, Sen, Dimakis, Stoica, Klein, Zaharia, Khattab
Read status: READ main body (abstract, sections 1-4, Tables 1-2, start of Observations; lines 1-760 of 6,745 of extracted text), plus grep of cost and future-work lines. NOT read: Observations 3-6 in detail, sections 5 (inference-time search for code, adversarial prompts), appendices (prompts, per-task setups).
Date read: 2026-10-14
Link: https://arxiv.org/abs/2507.19457 ; code github.com/gepa-ai/gepa ; DSPy: dspy.ai/api/optimizers/GEPA/overview/

## What it optimizes
Only the PROMPTS (instructions) of the modules in a compound AI system; model weights stay frozen. Needs: a system, a train set, a metric mu, and a FEEDBACK function mu_f that returns a score plus TEXT feedback (e.g. error messages, failed rubric items, even human explanations). Budget B counted in rollouts.

## Algorithm (Algorithm 1 and 2)
1. Split train into D_feedback (for reflection minibatches) and D_pareto (for candidate scoring).
2. Loop until budget is spent: pick a candidate from the Pareto set -> pick a module (round-robin) -> run on a minibatch with traces -> a reflection LLM reads (prompt, trajectory, score, feedback) and proposes a new prompt -> keep it only if minibatch score improves -> then score on D_pareto and add to the pool.
3. Pareto selection: for every validation instance keep the candidates that score best on it; drop dominated candidates; sample a parent with probability proportional to the number of instances it leads on. Avoids always refining one best prompt (local optimum).
4. Optional "System Aware Merge" (crossover of lineages). Returns the candidate with best average on D_pareto.

## Results (Tables 1-2)
- Six tasks: HotpotQA, IFBench, HoVer, PUPA (privacy-aware delegation), AIME-2025, LiveBench-Math. Models: Qwen3 8B and GPT-4.1 mini.
- Qwen3 8B aggregate: baseline 45.23, GRPO 48.91 (+3.68), MIPROv2 47.84 (+2.61), GEPA 54.85 (+9.62). GRPO used 24,000 rollouts; GEPA 1,839 to 7,051 rollouts depending on task. GRPO beats GEPA on AIME-2025 (38.00 vs 32.00).
- GPT-4.1 mini aggregate: baseline 53.03, MIPROv2 +5.64, TextGrad +6.11, Trace +3.27, GEPA +12.19, GEPA+Merge +13.33 (66.36).
- Prompts optimized on Qwen3 8B transfer to GPT-4.1 mini (+9.00).
- Most of GEPA's rollout budget is spent on VALIDATION scoring, not learning; authors suggest smaller or dynamic validation subsets.
- Cost: all Table 2 experiments under $500 with GPT-4.1 mini; GEPA total $86, GEPA+Merge $67, MIPROv2 $76, Trace and TextGrad $172 (Appendix E.3).
- GEPA+Merge is not uniformly better (IFBench 28.23 vs GEPA 38.61 on Qwen3 8B).

## What it does NOT cover
No routing, model selection, classification-style or cost-aware task; all six tasks are QA, instruction following, math, verification or delegation. No uncertainty or calibration objective. Multi-objective Pareto is across INSTANCES, not across cost vs quality (my reading).

## Observations 3-6 and section 5 (read lines 760-1000, 2026-10-14)
- Candidate selection matters (Table 3, Qwen3 8B, 4 tasks HotpotQA / IFBench / Hover / PUPA): SelectBestCandidate (greedy, as TextGrad) aggregate +6.05, BeamSearch (N=4, as APO) +5.11, GEPA Pareto-based sampling +12.44 (aggregate 61.28 vs baseline 48.84); greedy stalls after one iteration (Fig. 6).
- Instruction-only prompts from GEPA are up to 9.2x shorter than MIPROv2's few-shot-heavy prompts, and higher-performing optimizers tend to produce shorter prompts.
- System-aware Merge can add up to 5% (aggregate +2%) but hurt Qwen3 8B with hyperparameters tuned for GPT-4.1 mini: budget split between mutation and crossover needs study.
- Cross-model transfer: prompts optimized on Qwen3-8B and applied to GPT-4.1 mini gave +9.00% aggregate (up to +27.67% on HotpotQA), better than MIPROv2, TextGrad and Trace optimized directly on GPT-4.1 mini. (Useful if our target models change between optimization and deployment.)
- Section 5 (preliminary, author-flagged): GEPA as inference-time search for NPU/CUDA kernels (GPT-4o mean vector utilization 4.25% -> 30.52% on NPUEval with GEPA; CUDA fast1 from about 0% to above 20%) and as adversarial prompt search (inverted reward). Not relevant to routing except as evidence that textual feedback from the environment can be injected into the reflection step.

## GEPA adapter contract (READ from src/gepa/core/adapter.py, 2026-10-14, lines 1-200 of 256)
- Integration point: GEPAAdapter with evaluate(batch, candidate, capture_traces) -> EvaluationBatch(outputs, scores, trajectories, objective_scores optional, num_metric_calls) and make_reflective_dataset(candidate, eval_batch, components_to_update) -> {component: [records]} (records are small JSON-serializable dicts, e.g. Inputs / Generated Outputs / Feedback). Optional propose_new_texts and adapter-state persistence.
- candidate is dict[str, str]: named text components (for us: question template, option descriptions, instructions).
- SCORES ARE PER-EXAMPLE FLOATS, higher is better: GEPA SUMS them on minibatches for acceptance and AVERAGES them on the validation set for tracking and Pareto selection. Never raise for individual failures; return a fallback score (e.g. 0.0) and put the error in the trajectory.
- DESIGN CONSEQUENCE for a calibration-aware objective: ECE is NOT decomposable into per-example scores; a proper scoring rule IS. Use a per-example Brier-based score (e.g. 1 - (p_correct - y)^2) or log-score so that the mean over the validation set equals a Brier/log-loss objective, and report ECE/AUROC separately on a held-out set. Cost can enter via objective_scores (multi-objective) or a per-example penalty. Note Brier mixes discrimination and calibration; to optimize calibration alone one would calibrate post hoc (isotonic) and let GEPA optimize discrimination.

## Useful for us (hypotheses)
- GEPA is a natural way to optimize the prompt of an LLM-based router or of the question wording of Decider, using routing mistakes as text feedback ("this task was easy but you escalated", "cheap model failed here because ...").
- Requirement check: we must define mu (routed accuracy, later a cost-aware score) and a useful text feedback mu_f. Per-instance Pareto selection could keep prompts that are best on different task types.
- Budget is realistic: thousands of rollouts, tens of dollars, if the router prompt is cheap to run. A router prompt run involves one LLM call per example, plus running the downstream model once per candidate model to get correctness (those outcomes can be cached from the dataset).
- Risk: paper shows prompt optimization gains on generative tasks; unknown whether it helps a short-output decision prompt. Needs a pilot.
