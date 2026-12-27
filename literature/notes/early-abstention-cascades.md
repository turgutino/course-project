# Cost-Saving LLM Cascades with Early Abstention (arXiv 2502.09054v2, 2025-03-29)

Authors: Michael J. Zellinger, Rex Liu, Matt Thomson (Caltech). Preprint (under review at the time of the arXiv version).
Read status: PARTIAL: lines 1-420 of ~13 pages (abstract, intro, background, method, first results, precision-recall of abstention prediction). NOT read: Tables 1-2 loss numbers, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2502.09054

## Idea (verified)
In risk-sensitive domains a cascade should be able to ABSTAIN. Since error patterns of small and large models are correlated, earlier (small) models can abstain early, anticipating the large model's abstention, saving cost.
Formalism: each model M_i has a deferral threshold phi_i and an abstention threshold xi_i < phi_i on its confidence; output M_i(x) if confidence > phi_i, defer if xi_i <= conf <= phi_i, abstain if conf < xi_i. Cascade loss = P(error and not abstained) + lambda_c * E[cost] + lambda_a * P(abstention), averaged over a grid of user preferences (lambda_c, lambda_a); thresholds optimized with a probabilistic model of confidence scores (mixture-of-beta marginals with copula conditionals) from Zellinger & Thomson 2025, extended here to abstention.
Confidence: raw token probability (max prob over answer tokens for multiple choice; probability of "Y" in a follow-up verification query for free-form), calibrated by LOGISTIC REGRESSION. Low-data regime: about 300 training examples, about 1,000 test; zero-shot prompts. Six benchmarks (GSM8K, MedMCQA, MMLU, TriviaQA, TruthfulQA, XSum); cascades such as Llama3 1B -> 3B -> 8B -> 70B -> 405B, GPT-4o mini -> GPT-4o, Qwen2.5 32B Coder -> 72B.
Results claimed: early abstention lowers overall test loss by 2.2% on average (range -2% to +7.3%), trading +4.1% abstention rate for 13.0% lower cost and 5.0% lower error rate. At 80% precision and 20% recall of predicting the large model's abstentions from small models' confidences, estimated 6.75% total cost saving in their worked example.

## Notes for us
- Shows a three-way trade-off (error, cost, abstention) and the idea that confidence of earlier models predicts later models' behaviour (cross-model correlation).
- Logistic regression as calibrator; low-data (300 examples) regime is realistic for a course dataset.
