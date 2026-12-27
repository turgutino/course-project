# When is Routing Meaningful? Diversity and Robustness in Language Model Societies (arXiv 2607.09197, Jul 2026)
Authors: Huot, Kaisers, Lapata (Google DeepMind). Read status: READ abstract, introduction and related work (first 9,000 characters of the extracted text); NOT read: method details (HSE adaptation, perturbation taxonomy), experiments, appendices. Date read: 2026-10-24.

## Claims
- Routers are evaluated on accuracy and cost only. Two further properties decide whether routing is meaningful: (1) the actors must behave differently (if all respond identically, routing is vacuous); (2) the routing policy must be stable (surface-form variants of a query should reach the same actor).
- They adapt Hierarchic Social Entropy to language-model societies (behavioural diversity from outputs) and add a perturbation-based robustness metric (five-level perturbation taxonomy).
- On EmbedLLM and RouterBench: strong diminishing returns (fewer than ten agents give most of the diversity in EmbedLLM, four in RouterBench); kNN routers get their best accuracy on specialist societies but the worst robustness under perturbation; prompted routing stays stable. "Accuracy and meaningfulness can sharply diverge."

## Relevance for us (my reading)
1. Supports a robustness check we have not done: query-embedding routers (our X7/X8 embedding variant already overfits and hurts) are likely fragile to paraphrase; a dataset-level rule or a rule based on the cheap model's own probabilities (which depend on the actual answer) may be more stable. A perturbation test of the cascade signal would need to re-run the cheap model on paraphrased queries (GPU hours, new data), so it is a possible later extension, not something doable from the benchmark records.
2. Our pool is a two-model cascade; the 'diversity' notion applies to the pair: the cheap model's errors are largely a subset of the expensive model's strengths, but 17% of queries are wrong for both (unsolvable here), which limits any router.
3. Shallow reading only; do not cite details before reading the method and experiments.
