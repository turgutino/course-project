# From Sampled Outcomes to Capability Distributions: Rethinking Supervision for LLM Routing (DARS) (arXiv 2606.06924v2, 2026-09-04)

Authors: Guannan Lai, Haoran Hu, Long Chen, Zhenguo Li, Han-Jia Ye (Nanjing University and others; same group as "When Routing Collapses"). Code and data stated to be public.
Read status: PARTIAL: lines 1-300 of ~22 pages (abstract, intro, related work, preliminaries). NOT read: the DARS construction details, experiments, ablations, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2606.06924

## Claim (abstract and intro, verified)
Routing labels usually come from ONE sampled response per (query, model) pair. Because generation is stochastic and prompts can be rephrased, a single outcome is an unstable estimate of capability: repeated decoding and semantics-preserving rewrites can flip which model looks best, and routers trained on such labels learn generation noise. DARS builds supervision from repeated observations (rewrites + repeated decoding), summarizing expected quality, expected cost and performance variability into risk-aware labels, without changing the router architecture. Evaluated on six LLMs over multiple-choice science reasoning, math and reading comprehension. Reported: generally improved routing utility and cost-quality trade-offs vs single-shot supervision; benefits persist under moderate sampling budgets and different temperatures (numbers not read).

## Why it matters for us
- Same message as Hybrid LLM (soft labels from 10 samples) and Unsolvability Ceiling (label artifacts): label quality is a first-order factor. If the supervisor's dataset has one run per (query, model), ask whether repeated runs or paraphrases are available/affordable; otherwise treat the labels as noisy and report seed/bootstrap variability.
- Input-side uncertainty (paraphrase rewrites) connects to Decider's measured wording sensitivity: both say wording matters.
