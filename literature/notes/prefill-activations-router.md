# LLM Router: Rethinking Routing with Prefill Activations (arXiv 2603.20895v3, COLM 2026)

Authors: Tanay Varshney*, Annie Surla* et al. (NVIDIA)
Read status: PARTIAL, lines 1-260 of ~30 pages of extracted text (abstract, intro, related work, methodology, semantic baselines, correctness labels, dataset statistics). NOT read: results tables, geometric analysis (Fisher separability), appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2603.20895

## Idea
Predict the probability that each candidate LLM answers correctly from the internal activations (residual stream at prefill) of a small OPEN "Encoder" LLM, even when the "Target" model is closed-source (Encoder-Target Decoupling). A joint multi-output MLP (SharedTrunkNet) outputs P(correct) for all K targets at once.

## Method (verified)
- Features: hidden states from the upper half of the encoder's layers, last token vs mean pooling, PCA to 50-300 dims; layer chosen by grid search with 5-fold CV and L2 logistic regression; concatenated across K targets.
- SharedTrunkNet: 10 seeds, BCE loss, Adam, 85/15 split, keep top 5 seeds by validation loss and average.
- Routing score: s_k = lambda * p_hat_k - (1 - lambda) * normalized_cost_k; pick argmax; sweep lambda for the frontier. Cost estimated from input tokens and each model's median training output length; reported costs use actual tokens.
- Overhead: encoder prefill adds 0.76% to routed dollar cost and 0.79% to end-to-end latency on the frontier pool (Appendix I, not read).
- Semantic baselines: dense embeddings, kNN statistics (FAISS), handcrafted complexity features, GPT-2 signals; many architectures (LR, XGBoost, MLP, multi-task NN, LoRA-finetuned DeBERTa-v3-base); post-hoc calibration suite from Li et al. 2025a: Platt scaling, isotonic regression, percentile mapping, z-score normalization; over 1,300 configurations swept. IRT/MIRT-2PL, GNN routers, LLM-as-judge soft labels, disagreement-weighted training and two-stage tiered routing "yielded no improvements distinguishable from noise".

## Data and labels
Their own harness over MMLU-Pro, Humanity's Last Exam, LiveCodeBench plus LLMRouterBench data. Labels: exact match (MMLU-Pro), GPT-4o judge (HLE), sandboxed pass@1 (LCB) -> binary correctness per (model, question).
Consensus regimes (Table 1): frontier pool all correct 24.26% / all fail 14.22% / disagreement 61.52% (oracle 89.31%); small pool 5.83% / 8.21% / 85.95% (oracle 91.97%); mixed pool 52.50% / 12.81% / 34.69% (oracle 89.35%). Authors: model disagreement is the main routing opportunity.

## Headline results (abstract; tables not read)
Best case closes 45.58% of the gap between the strongest standalone model and the oracle with 74.31% cost savings relative to the most expensive model. Open-weight encoders sometimes beat the target's own hidden states.

## Why it matters for us
- Same family of idea as Decider (small model reads the query, pointer/MLP head outputs probabilities) but with explicit correctness-prediction targets per candidate model: this is a direct competitor/baseline for "Decider as a router".
- Provides a recipe for a stronger, trainable baseline: embeddings/hidden states + calibrated logistic regression/MLP, with post-hoc calibration suite (Platt, isotonic).
- Reporting consensus regimes (all correct / all fail / disagreement) is cheap and tells how much routing can help; adopt it.
- Uses lambda sweep on s = lambda*p - (1-lambda)*cost: equivalent to q - lambda*c in Dekoninck; consistent across several papers.
- Caveat: the paper says labels come from an LLM judge for HLE; label noise risk (see Unsolvability Ceiling).
