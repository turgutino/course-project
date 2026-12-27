# FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance (arXiv 2305.05176v1, 2023-05-09)

Authors: Lingjiao Chen, Matei Zaharia, James Zou (Stanford)
Read status: PARTIAL: lines 1-330 of ~13 pages (abstract, intro, problem statement, three strategies, start of the cascade optimization). NOT read: experiments section (datasets HEADLINES etc., Table results), discussion.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2305.05176

## Content (verified)
- Problem: maximize expected reward E[r(a, a_hat(s,q))] s.t. expected cost <= budget b, where the strategy s covers prompts, which LLM APIs, and aggregation. API cost per call = c0 + c1*|prompt| + c2*|answer| (cost can differ by two orders of magnitude between APIs; example monthly GPT-4 support bill about $21.2K for 360K queries).
- Three strategies: (1) prompt adaptation (prompt selection, query concatenation), (2) LLM approximation (completion cache, fine-tuning a cheap model on an expensive one's outputs), (3) LLM cascade.
- LLM cascade = (i) generation scoring function g(q, answer) -> [0,1] (a small regression model that learns whether a generation is correct, from the query and answer; the survey says DistilBERT-based) and (ii) an LLM router that chooses an ordered list of m APIs; return the first answer with score above threshold tau_i. List L and thresholds tau are learned by constrained optimization (max expected reward s.t. expected cost <= budget).
- Headline claims in abstract: up to 98% cost reduction while matching the best single LLM (GPT-4) or +4% accuracy at the same cost (on tasks such as HEADLINES; I did not read the experimental details).

## Experiments (read lines 330-520, 2026-10-14)
- 12 commercial LLM APIs from 5 providers (OpenAI, AI21, Cohere, Textsynth, ForeFrontAI; prices of March 2023: e.g. 10M input tokens cost $0.2 for GPT-J vs $30 for GPT-4); datasets HEADLINES (finance news, 10,000 examples, 8-shot), OVERRULING (law, 2,400, 5-shot), COQA (7,982, 2-shot); cascade length 3; random train/test split; scoring function = DistilBERT regression (much cheaper than any LLM).
- HEADLINES case study with budget $6.5 (one fifth of GPT-4's $33.1): learned cascade GPT-J (accept if score > 0.96) -> J1-L (accept if score > 0.37) -> GPT-4. Result: accuracy 0.872 vs GPT-4 0.857, cost $6.5 vs $33.1 (80% cheaper, +1.5 points). The abstract's "up to 98% cost reduction" refers to a different operating point/dataset (Figure 5, not read).
- All tasks are classification or short-answer tasks with known labels; models are 2023-era APIs, so cost ratios and error patterns differ from today's pools.

## Notes
- This is the origin of "cascade with a learned reliability score and thresholds", the baseline repeated in UCCI ("FrugalGPT-style learned threshold"), RouteNLP, CAUC. Later papers (Dekoninck) show threshold cascades are optimal only under strong conditions.
- The 98% figure is dataset specific; independent evaluations (RouterBench-style, LLMRouterBench) find binary routers like FrugalGPT struggle to save cost without losing accuracy relative to Best Single (LLMRouterBench Figure 7).
