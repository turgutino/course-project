# RouterBench: A Benchmark for Multi-LLM Routing System (arXiv 2403.12031, ICML 2024 workshop version seen in search)

Authors: Qitian Jason Hu et al. (Martian and collaborators). Code: github.com/withmartian/routerbench (MIT). Data: HF withmartian/routerbench (pickle files; license field empty).
Read status: PARTIAL: lines 425-448 (AIQ), 478-520 (datasets), 604-632 (oracle study), 825-880 (cascade router with judge errors, main predictive router results start) of ~16 pages. NOT read: appendices, model list details, rest of results.
Date read: 2026-10-14

## Verified facts
- AIQ (Average Improvement in Quality): the router's quality-vs-cost curve averaged over a shared cost range [c_min, c_max]: AIQ = (1/(c_max - c_min)) * integral of the router's quality curve over cost.
- Dataset: inference with 14 LLMs (3 specific to the RAG set), 8 datasets: Hellaswag, Winogrande, ARC-Challenge (commonsense), MMLU (knowledge), MT-Bench (conversation), GSM8K (math), MBPP (code), plus an RAG dataset of 800 real user queries from a Martian client with manually collected ground truths. Open models: Llama-70B-chat, Mixtral-8x7B-chat, Yi-34B-chat, Code Llama-34B, Mistral-7B-chat, WizardLM-13B; proprietary: GPT-4, GPT-3.5-turbo, Claude-instant-v1, Claude-v1, Claude-v2 (and others).
- Oracle router (best-performing LLM per query; cheapest among ties): near-optimal performance at low cost; WizardLM-13B and Mistral-7B (only about 50% accuracy overall) are chosen frequently by the oracle because they are cheap when right; GPT-4 is seldom chosen. => headroom exists, but see Routing Collapse (94.9% near-ties) and Unsolvability Ceiling (label artifacts).
- Predictive routers (KNN, MLP; trained on 70% and tested on 30%, MT-Bench excluded for size): reach the level of the best individual LLM at lower or similar cost, but "none of the routing algorithms significantly outperform the baseline Zero router", except on MMLU and Winogrande (the Zero router is the non-predictive baseline that interpolates between single-model points).
- Cascading router with a judge: scoring function g with threshold t; with a perfect judge it approximates the oracle; judge error epsilon flips g(o) with probability epsilon; performance degrades as epsilon rises (their figures not read; text says error rates up to 0.1 already matter).

## Notes for us
- Original source for the "oracle gap" and the "Zero router" baseline; RouterBench is the most used offline dataset for routing papers (conformal LLM routing paper, RouteLLM-style studies).
- Quality for MT-Bench-like tasks is judge-based, so binary correctness labels from RouterBench are mixed in provenance (the ACL SRW conformal paper binarized scores at 0.5).
