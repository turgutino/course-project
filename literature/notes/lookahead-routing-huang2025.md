# Lookahead Routing for Large Language Models (arXiv 2510.19506, NeurIPS 2025)
Authors: Huang, Shi, Zhu, Chen, Quan (Sun Yat-sen University). Read status: READ abstract, introduction and the start of related work (lines 1-170 of the extracted text); NOT read: method details, experiments, appendices. Date read: 2026-10-24.

## Claims
- Query-only routing overlooks information that emerges only during response generation. A preliminary study shows that a classifier router given the ACTUAL responses at training time scores much higher than one given only the query (Figure 1, left).
- Lookahead: instead of generating full responses, the router predicts latent representations of the responses each candidate model would produce (two variants: causal LM with a model-identifier token, masked LM with the response masked) and trains a dual objective (model-selection score + latent reconstruction).
- 7 public benchmarks (instruction following, math, code); average gain 7.7% over the state of the art (RouterDC and SMOOTHIE among baselines).
- Related work notes that cascades can be fragile under distribution shift or poor calibration; FrugalGPT uses a verifier to stop early.

## Relevance for us
1. Same insight as our direction (response-aware routing beats query-only) but a different mechanism: it predicts response features without running the models; we run the cheap model and use its real token probabilities (a cascade), which costs the cheap run but uses actual evidence.
2. A possible comparison or extension: predict the cheap model's output features from the query (pre-answer) versus observe them (post-answer); our X7/X8 already show that query features alone with a cost-aware ranking go far at loose tolerances.
3. Caveat: reading is shallow; their benchmarks (AlpacaEval, Arena-Hard, GSM8K, MATH, HumanEval, MBPP) differ from ours.
