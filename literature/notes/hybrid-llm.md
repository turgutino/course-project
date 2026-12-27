# Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing (arXiv 2404.14618v1, ICLR 2024)

Authors: Dujian Ding, Ankur Mallick, Chi Wang, Robert Sim, Subhabrata Mukherjee, Victor Ruhle, Laks Lakshmanan, Ahmed Awadallah (UBC, Microsoft)
Read status: PARTIAL: lines 1-330 of ~23 pages (abstract, intro, problem setting, router designs 3.1-3.2). NOT read: data transformation (3.3), experiments, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2404.14618

## Method (verified)
- Single call per query (no cascade): a DeBERTa-style encoder router scores a query; threshold chosen at test time to set the fraction routed to the small model ("cost advantage" = fraction of queries to the small model; latency/FLOPs deliberately not used).
- Quality gap H(x) = q(S(x)) - q(L(x)) with q = BART score (cheap automatic metric; GPT-ranking rejected for cost). Easy query = small model comparable to large.
- Deterministic router: label y = 1[q(S) >= q(L)] from ONE sample per model, BCE loss. Probabilistic router: soft label Pr[H(x) >= 0] estimated from 10 samples per model, to account for LLM randomness. Third idea (section 3.3, not read): relax the label to Pr[H >= -t] when the small model is much weaker (data transformation).
- Data: MixInstruct (Jiang 2023); model pairs of different quality gaps (e.g., Llama-2-13B vs GPT-3.5-turbo).
- Abstract: up to 40% fewer calls to the large model with no drop in response quality; Figure 1c: 22% fewer calls to GPT-3.5-turbo with a 1% BART-score drop.

## Notes for us
- Soft correctness labels from multiple samples (10 per model) reduce label variance: a cheap trick when outcomes are stochastic; relevant if the supervisor dataset has repeated runs.
- Quality is BART score here, not correctness: results are not comparable with accuracy-based routing papers.
