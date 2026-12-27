# Conformal LLM Routing with Distribution-Free Safety Guarantees (ACL 2026 Student Research Workshop, pages 791-799)

Authors: Iqtedar Uddin and Andre Bauer (Illinois Institute of Technology). Code: github.com/IqtedarU/conformal-llm-routing (supplementary). This is the "ACL SRW 2026 paper" I had earlier seen only as a snippet.
Read status: READ lines 1-560 of ~9 pages (abstract, intro, related work, method, setup, baselines, results, gate ROC analysis, start of feasibility). NOT read: Table 3 feasibility across 10 RouterBench models, discussion/limitations.
Date read: 2026-10-14
Link: https://aclanthology.org/2026.acl-srw.70/

## Idea (verified)
PRE-generation (input-only) routing with a formal bound on the failure rate AMONG ROUTED queries. Gate: logistic regression on BAAI/bge-base-en-v1.5 embeddings predicting a safety label Y(x) = 1 - 1[cheap wrong] * 1[expensive correct] (Y = 0 only when the cheap model is wrong AND the expensive one is right; if both fail, routing cheap costs nothing extra). Gate score s(x) = P(Y=1|x). Routing: send to the cheap model if s(x) >= t.
Conformal calibration: on a held-out calibration set choose the lowest threshold t* such that the exact Clopper-Pearson upper confidence bound on the violation rate among queries with s >= t is at most alpha. Guarantee: Pr( Pr(Y=0 | s(X) >= t*) > alpha ) <= delta, "regardless of the gate's calibration quality", requiring only exchangeability. Monotonicity of V(t) checked empirically (99.3% of steps on GSM8K, 99.8% MMLU). If no valid t exists nothing is routed.
Feasibility diagnostic: safe routing with positive coverage exists iff some threshold has TPR(t)/FPR(t) >= C(pi, alpha) = (1-pi)(1-alpha)/(pi*alpha), pi = base safe rate. When most queries are safe (pi high) weak gates suffice; computable from data before training a gate.

## Experiments (verified)
RouterBench (Hu et al. 2024); Mixtral-8x7B-Instruct (cheap, mean $0.0013/query) vs GPT-4-1106-preview ($0.0319/query), 24.5x cost difference; GSM8K (7,450 queries) and MMLU (14,042). Correctness binarized at score >= 0.5. Split 55/15/15/15 (gate training / calibration / validation / test), stratified on Y; delta = 0.10; alpha = 0.30 (GSM8K), 0.20 (MMLU). Single split (no repeats).
Results (Table 2, test): GSM8K alpha 0.30: Conformal coverage 0.367, violation 0.280 (ok), saving 35%; Val-tuned coverage 0.596, violation 0.317 (VIOLATES), saving 58%; Naive (t=0.5) coverage 1.00, violation 0.354 (violates), saving 97%; Oracle coverage 0.646 saving 63%. MMLU alpha 0.20: Conformal coverage 0.903, violation 0.191 (ok), saving 87%; Val-tuned 0.926 / 0.196 (ok) / 90%; Naive 0.993 / 0.215 (violates); Oracle 0.784 / 76%.
Gate quality: AUC 0.678 on MMLU (pi = 0.784), AUC 0.578 on GSM8K (pi = 0.646). On GSM8K the global AUC is below their sufficient bound (0.608) yet routing still works because feasibility depends on the local ROC slope.

## Feasibility table (read lines 560-700)
Table 3: critical ratio C(pi, alpha) for the 10 RouterBench cheap models vs GPT-4 (GSM8K alpha = 0.30 / MMLU alpha = 0.20): claude-v2 pi .932, C 0.17 (GSM8K) / pi .716, C 1.59 (MMLU); gpt-3.5 .736, 0.84 / .752, 1.32; mixtral-8x7b .646, 1.28 / .784, 1.10; llama-2-70b .547, 1.93 / .606, 2.60; mistral-7b .487, 2.46 / .657, 2.09; code-llama-34b: C = 2.75 on GSM8K but 10.92 on MMLU (it answers only 26.8% of MMLU correctly, "safe routing essentially impossible"). Their rule of thumb: C > 2 is typically infeasible with a logistic gate; when the cheap model is almost always right (claude-v2 on GSM8K) any gate suffices but savings are minimal. Conclusion: routability depends jointly on cheap model and task; compute C before building a gate. Authors: "The guarantee is the contribution"; conformal routing gives lower coverage than the validation-tuned threshold on GSM8K (0.37 vs 0.60), which is expected.

## Why it matters for us
- Gives a rigorous alternative to "calibrate then threshold": choose the threshold with a Clopper-Pearson bound; it does not need calibrated probabilities. We could compare (a) isotonic/Platt-calibrated thresholds, (b) conformal Clopper-Pearson thresholds, (c) Decider's own confidence bands, on the same gate scores.
- Again shows how weak input-only gates are for open-ended or hard tasks (AUC 0.58-0.68): same pattern as RouterXBench (0.5-0.69), so honest reporting of AUROC is essential.
- Useful safety-label definition (Y = 0 only when routing cheap loses accuracy relative to the expensive model); our "performance first" objective maps onto it directly.
- Caveats: ACL student workshop paper, single split, only two benchmarks and one model pair, correctness labels from RouterBench (some tasks scored by LLM judge).
