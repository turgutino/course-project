# Towards Fair and Comprehensive Evaluation of Routers in Collaborative LLM Systems (RouterXBench) (arXiv 2602.11877v1, 2026-02-12)

Authors: Wanxing Wu*, He Zhu*, Yixia Li* et al. (SUSTech and others). Code: github.com/zhuchichi56/RouterXBench. This IS the "Wu et al. 2026" that the survey cites (identified by matching the described argument; the survey's reference list was not checked).
Read status: READ lines 1-1055 of ~14 pages (abstract, related work, evaluation framework, method, setup, Tables 1-2, start of ablation). NOT read: agentic experiments, appendices, remaining ablations.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2602.11877

## Argument (verified)
Cost-accuracy curve metrics (AUC, AIQ, APGR) and static threshold metrics entangle router ability (is the decision correct relative to the small model's capacity) with scenario alignment (how much the large model's strength contributes). High scores can reflect the large model's strength, not router skill. Also rankings flip with the chosen threshold (their Figure 1).

## Framework (verified definitions)
Setup: two models (small local, large cloud). Router score s(q), route to large if s(q) >= theta. Curve Phi: call rate -> performance.
1. Router ability = AUROC of the router score against the ground truth "small model answered correctly" (threshold-independent).
2. Scenario alignment on the call-rate curve: LPM (mean performance over call rate 0..d1, budget-critical), MPM (mean performance between d1 and d2, balanced), HCR (high-band call rate: for a target relative-performance band [rho1, rho2] between small-only and large-only performance, 1 - average call rate over the feasible region; higher means the router reaches high accuracy with fewer large-model calls). Their experiments: LPM at 25-30% call rate, HCR at 85-95% relative performance.
3. Cross-domain robustness: AUROC on in-distribution vs out-of-distribution pairs.

## Method they propose
ProbeDirichlet: linear probe on the SMALL model's hidden states (mean-pooled per layer, input dim 4096 for Llama-3.1-8B), layers aggregated with Dirichlet-sampled weights during training (layer-dropout-like), deterministic expected weights at inference. Train on 12K examples (4K each of MMLU, Big-Math, Alpaca), 50 epochs, lr 1e-4, one fixed seed. Small = Llama-3.1-8B-Instruct, large = GPT-5.

## Results I verified (Table 1, AUROC %, in-domain avg over Alpaca/Big Math/MMLU; OOD avg over Magpie/MATH/MMLU-Pro subsets)
- SelfAsk 49.99 / 50.49; SemanticEntropy 57.25 / 54.82; ConfidenceMargin 52.04 / 49.73; Entropy 48.97 / 51.29; MaxLogits 49.72 / 49.33; EmbeddingMLP 59.46 / 55.22; ProbeDirichlet 68.70 / 65.46.
- => Output-probability signals (entropy, margin, max logits) are about chance (49-53) for predicting whether Llama-3.1-8B is correct on these open-ended/mixed tasks; even the best method reaches only about 0.65-0.69 AUROC. This is much weaker than the strong results reported on narrow structured tasks (UCCI NER) and on multiple-choice with option logits (CP-Router, Conformal Cascade). Task type decides how informative token confidence is.
- Scenario metrics (Table 2): LPM and MPM differ little among methods; the real separation is in HCR (accuracy-critical regime): ProbeDirichlet 18.50 / 15.40 (ID/OOD avg) vs best baseline SemanticEntropy 15.17 / 13.35. Authors: in cost-sensitive and balanced regimes most signals suffice because only obviously difficult queries are escalated.
- Authors' claim: 16.68% relative AUROC improvement and 18.86% relative HCR improvement over best baselines (from abstract).
- Ablation (partial): last-layer-only probe has AUROC about 62.0 (Alpaca), 50.3 (BigMath), 49.5 (MMLU), i.e., weak; the Dirichlet-weighted layer mix is best.

## Analysis results (read lines 1055-1330, 2026-10-14)
- Input representation (identical linear models): LLM HIDDEN STATES significantly outperform Longformer embeddings and LLM input-layer embeddings, especially on math; LLM embeddings only slightly beat Longformer. Authors: quality prediction should use internal hierarchical representations rather than input-layer features or external encoders.
- Probe architecture: a linear probe is as good as or better than one-hidden-layer MLPs; MLPs add overfitting (wider train-validation loss gaps).
- Data scale: 1K samples per dataset are insufficient; 4K -> 8K gives minimal gains (probes saturate); mixed-corpus probe matches single-dataset probes at high scale.
- Data diversity is additive (Table 6, validation AUROC %): adding BigMath to Alpaca keeps Alpaca (71.85 -> 71.96) while BigMath goes 49.19 -> 66.18; mixed training gives MMLU 49.35 -> 67.88. Authors: hidden states encode a shared notion of difficulty that simple models generalize across tasks.
- (My caution) These are AUROC values for predicting Llama-3.1-8B correctness where the label is the small model's own success; single seed; comparisons are on their three training datasets plus three OOD ones.

## Why it matters for us
- Gives the exact evaluation recipe we wanted: AUROC (ability) + LPM/MPM/HCR (scenario) + ID/OOD robustness, computed from per-query small-model correctness. Directly implementable on the supervisor's dataset.
- Sets realistic expectations: AUROC around 0.6-0.7 is state of the art for open-ended correctness prediction from the small model's own signals; claims far above need scrutiny.
- Supports comparing Decider (a trained head on a 2B model's hidden state) with probes on the small model's own hidden states: both are "hidden-state probes", differing in which model reads the query.
- Caveat: single seed, one model pair (Llama-3.1-8B vs GPT-5), 12K training examples.
