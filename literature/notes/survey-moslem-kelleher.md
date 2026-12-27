# Dynamic Model Routing and Cascading for Efficient LLM Inference: A Survey (arXiv 2603.04445v3, TMLR 08/2026)

Authors: Yasmin Moslem, John D. Kelleher (ADAPT Centre, Trinity College Dublin)
Read status: READ in extracted PDF text: abstract and sections 1-11 in full (lines 1-1246, incl. end of section 7 on LLM-Blender/R2R/MT post-editing cascades and section 8 on multimodal routing: ReLope, MMR-Bench, VL-RouterBench). NOT read: section 12 (ethics) beyond its first lines, reference list.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2603.04445

## Taxonomy (their six paradigms)
1. Difficulty-aware (pre-generation, query-level, supervised): BEST-Route, vLLM Semantic Router, RouteLMT, EmbedLLM, RouterDC, ICL-Router, GraphRouter, IRT-Router, PORT, HAPS (routes LoRA weights too).
2. Human-preference-aligned: RouteLLM, Hybrid LLM, Arch-Router, P2L, Eagle, Zooter, Meta-Router, GMTRouter, Tsiourvas et al. 2025 (causal / observational data).
3. Clustering-based: UniRoute, Avengers, Avengers-Pro (Pareto via one hyperparameter), CRE-Router.
4. Reinforcement learning: Router-R1, R2-Reasoner, SCOPE, xRouter; bandits MetaLLM, MixLLM, PILOT, GreenServ, Dueling Feedback, TI-UCB, contextual queueing bandit (Bae et al. 2026).
5. Uncertainty-based (post-generation): CP-Router, probe-based UQ (Chuang 2025b, Mahaut 2024), semantic entropy router (Zhang 2025c), verbalized confidence.
6. Cascading (multi-stage): FrugalGPT, Cascade Routing (Dekoninck 2025), CRE-Router, AutoMix, Self-REF, SATER, code-test cascade (Chen 2025), LLM-Blender.
Three-dimension framework: WHEN (pre / post / multi-stage), WHAT signals (query, model meta, response, feedback), HOW computed (heuristic, supervised, bandit, RL).

## Directly relevant findings for our project
- Chuang et al. 2025b benchmarked 8 UQ methods for small->large routing: probe-based and perplexity-based beat verbalized (self-reported) confidence; verbalized confidence aligns poorly with correctness. (secondhand via survey; verify in original)
- AutoMix (few-shot self-verification + POMDP router) and Self-REF (confidence tokens by fine-tuning) work in cascades despite weak standalone verbalized confidence.
- CP-Router: conformal prediction set size over MCQ option logits as uncertainty; small set -> LLM, large set -> reasoning model.
- Section 9.2.1: Wu et al. 2026 argue curve metrics (AUC, AIQ) conflate router discrimination with threshold fit; a high AUC can reflect the large model's strength. They propose threshold-independent discrimination + separate low-cost / balanced / high-accuracy regimes + in/out-of-distribution pairs. => we should report discrimination (e.g. AUROC) AND calibration (ECE) AND cost-quality curve separately.
- Section 9.4 failure modes: distribution shift (rarely tested), router staleness, asymmetric cost of errors, ROUTING COLLAPSE (Lai & Ye 2026: scalar-score routers over-select the most expensive model as budget grows; RouterBench, MMR-Bench, EmbedLLM, GraphRouter, IRT-Router).
- Firewall Routing (Peng 2025): do not escalate queries no model can answer (escalation is pure waste). Related to "abstain".
- Benchmarks: RouterBench (405k outputs, 11 LLMs, 7 tasks), RouterEval (200M records, 8,500 LLMs), MixInstruct, LLMRouterBench, RouterArena, DSC benchmark (safety). Tables 2-4: methods share a dataset but NOT metric, model pool or cost basis => cross-paper numbers are not comparable.
- Adversarial: suffix attacks can push queries to the expensive model (Shafran 2025, Tang 2026); malicious pool member (Yang 2026).

## Gaps the survey itself names (section 10-11)
1. No method pairs response-level signals (uncertainty, cascades) with ONLINE adaptation; suggested: bandit-style escalation policies that refine thresholds from deployment feedback.
2. RL in the cascading paradigm is largely unexplored (learned escalation policies).
3. Few papers treat all metrics (quality, cost, latency) as first-class tunable objectives in one optimization.
4. Standardized evaluation missing. 5. Generalization to new models without retraining. 6. Multi-stage cascades underexplored vs one-stage routing. 7. Multimodality.

## Useful for us
- Positioning: our work = post-generation / multi-stage, response-level signals, supervised calibration. Use their WHEN/WHAT/HOW matrix to describe our system in the report.
- Gap 1 (online threshold adaptation with calibrated confidence) is a concrete extension if time allows.
- Evaluation protocol advice (discrimination vs threshold, regimes, OOD) is a cheap way to be more rigorous than most papers.

## Doubts
- Everything about other papers is secondhand; verify any claim before citing it.
