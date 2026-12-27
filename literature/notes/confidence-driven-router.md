# Leveraging Uncertainty Estimation for Efficient LLM Routing (Confidence-Driven LLM Router) (arXiv 2502.11021v1, 2025-02-16)

Authors: Tuo Zhang*, Asal Mehradfar*, Dimitrios Dimitriadis, Salman Avestimehr (USC, Amazon AI)
Read status: PARTIAL: lines 1-330 of ~8 pages (abstract, intro, method, setup, start of Table 1). NOT read: result numbers beyond Random baseline rows, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2502.11021

## Idea (verified)
Instead of human-preference or accuracy labels (RouteLLM), build the router's training labels from SEMANTIC ENTROPY: for each prompt, sample answers from the strong (GPT-4) and weak (Mixtral-8x7B) model, cluster by bidirectional entailment (DeBERTa-large), compute SE; delta_SE = |SE_strong - SE_weak| / SE_strong; winner = lower-SE model if delta > tau else tie. Train routers (SW ranking, matrix factorization, MLP, kNN) on these preference triples with embeddings.
Training data: Natural QA, Trivia QA, PopQA, MAWPS, 12,247 samples (matched to RouteLLM's Arena size). Evaluation: MMLU, MT-Bench, GSM8K; metric CPT(50%/80%) plus LLM-as-judge response quality (they use "GPT-o1" as judge).
Motivation claim: Arena preference data does not follow a scaling law (more data can worsen routing), human judgments are noisy.

## Notes for us
- Another confidence-from-the-models-themselves approach, but the router learns from sampled-uncertainty labels offline; at inference the router is a cheap embedding model.
- Costly to produce labels (multiple samples per model per prompt plus an entailment model).
- Results not read; do not cite numbers.
