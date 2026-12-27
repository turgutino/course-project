# Confident or Seek Stronger: Exploring Uncertainty-Based On-device LLM Routing From Benchmarking to Generalization (arXiv 2502.04428v1, 2025-02-06)

Authors: Yu-Neng Chuang, Leisheng Yu et al. (Rice University and others)
Read status: READ sections 1-3.2 (intro, UQ taxonomy, benchmark setup, observations 1-4 start; lines 1-700 of 1,965). NOT read: observations 5+, calibration-data construction pipeline details, results tables, appendix.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2502.04428

## What it is
A benchmark of 8 uncertainty quantification (UQ) methods for routing from small models (SLMs, 1-8B) to a stronger LLM (Llama-3.1-70B-Instruct or GPT-4o mini). 8 SLMs, 14 datasets (math: AQuA, GSM8K, MultiArith, SVAMP; commonsense: CommonsenseQA, HellaSwag, OpenBookQA, PIQA, TruthfulQA, WinoGrande, BoolQ, Social IQa; CoQA; MMLU), "1500+ settings".

## UQ methods compared
Average token prob, p(True), perplexity (white-box, no training); Jaccard degree (black-box, 5 samples); verbalization-1s and -2s (black-box); trained probe (4-layer MLP on hidden states, in-domain data); OOD probe (trained on the other datasets).

## Findings (the ones I read)
1. Alignment between confidence and correctness (measured by ROC AUC) varies by method, SLM and dataset. Example: p(True) aligned for Phi-3.5-mini on MultiArith but fails on CommonsenseQA.
2. Trained probe, OOD probe and perplexity are consistently the top three for routing; verbalized confidence (1s, 2s) is consistently weak.
3. Routing quality depends strongly on alignment. Calibration ("probabilities match frequencies") does not imply alignment: a model can be perfectly calibrated and still be confidently wrong (their remark).
4. SLM accuracy approaches LLM accuracy on the SLM's most confident queries (Fig. 3).
5. Second claim in abstract: uncertainty distributions depend more on the specific SLM and UQ method than on the downstream data; they build a calibration data pipeline and release a hold-out set so routing thresholds can be set without new downstream data (details not read).

## Why it matters for us
- Their alignment metric is ROC AUC (discrimination), NOT ECE (calibration). It supports reporting both separately, as the survey suggests.
- Confirms the survey's claim that verbalized confidence is weak. Decider is a trained head on a 2B model, so it is closer to the "trained probe" family than to verbalization (my interpretation; to be tested).
- Needs correctness labels for the SLM per query, like our supervisor's dataset presumably will have.

## Doubts
- Free-form correctness judged by GPT-4o mini (could add noise).
- Conclusions about "calibration data generalization" not read.
