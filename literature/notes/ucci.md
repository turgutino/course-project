# UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing (arXiv 2605.18796v1, preprint 2026-05-11)

Author: Varun Kotte (listed as Independent Researcher; single author). Code: github.com/varunkotte6/ucci (production data not released)
Read status: READ in full text (main body + appendices A-B.5, all 9 pages, PDF downloaded directly). Replaces the earlier summary-tool note.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2605.18796

## Method (exact)
- Two models: small 4B, large 12B (instruction-tuned, same prompt, greedy, vLLM, H100).
- u(x) = 1 - mean over tokens of (top-1 prob - top-2 prob) of the small model's greedy output.
- Calibration map g by isotonic regression: g(u) ~ P(small model is wrong), where "wrong" = JSON output not an exact match on all entity fields (binary event used only to fit g; evaluation uses micro-F1).
- Policy: use small model if p_hat(x) <= theta, else large. theta chosen on a validation set (both models run) by minimizing cost subject to accuracy >= target tau.
- Theorem 1: threshold policies on calibrated p_hat are cost-optimal under (i) c_l > c_s, (ii) large-model accuracy invariant to which queries are escalated, (iii) access to true calibrated probability. Proposition 2: isotonic ECE rate O(n^-1/3). Both are proof sketches with short appendix proofs.

## Data and protocol
One production NER task (photo-search queries to JSON with 6 entity types), 75,000 labeled queries: calibration 22,500 (30%), validation 15,000 (20%), test 37,500 (50%). Mean query length 6.2 words. Cost = measured H100 latency (47.2 ms small, 142.3 ms large, measured on only 100 cold-cache queries) giving c_l/c_s = 3.02. End-to-end routing on actual outputs (not simulated).

## Results
- Small F1 0.847 / Large 0.932. At F1 = 0.91: UCCI cost 2.08 (31% below large-only, bootstrap CI 27-35%); conformal baseline 2.18; FrugalGPT-style 2.24; entropy 2.31. At matched cost 2.00: UCCI F1 +0.01 over target, entropy -0.02.
- Calibration: ECE 0.12 (raw margin) -> 0.03 (isotonic); temperature scaling 0.08 (Appendix B.4).
- Uncertainty signal ablation: token margin beat predictive entropy and max probability.
- Cost-ratio sensitivity (hypothetical, not measured): 37% at 5x, 42% at 10x.

## IMPORTANT things I verified in the text (my own checks)
1. The ECE numbers (0.12 -> 0.03, and 0.08 for temperature scaling) are reported ON THE CALIBRATION SET (Figure 1 caption "Reliability diagram on the calibration set"; Section 6.2 and Appendix B.4 say the same). Isotonic regression is fit on that same set, so 0.03 is an IN-SAMPLE ECE and is optimistic. The paper does not report ECE on the held-out test set. => Do not cite "ECE 0.03" as generalization performance; for our own work, report ECE on a held-out split and use a different split to fit the calibrator.
2. The "conformal" baseline is split conformal on the binary event "small model is correct" using raw margin as nonconformity, which is a different and weaker conformal usage than set-based conformal routing (CP-Router / Conformal Cascade).
3. RouteLLM and Hybrid LLM were NOT run as baselines (no preference labels).
4. Only one workload, one model pair, short structured outputs; the author proposes CoNLL-2003 and another model family as future work.
5. Theorem 1 assumption (ii) is checked only approximately: large-model F1 on escalated queries 0.928 vs 0.932 overall.
6. Falsification regime (heavy-tailed margins) discussed but not measured.

## Stated limitations
Single domain; static calibration (no drift handling); cost = H100 latency only; theory depends on assumption (ii).

## Repository and public replication (README of github.com/varunkotte6/ucci and benchmarks/conll2003/README.md, read 2026-10-14)
- Code: MIT, `pip install ucci-router` (numpy only; imports as `ucci`), CLI `ucci fit | route | evaluate | report`, integrations for OpenAI-compatible APIs, vLLM, Hugging Face transformers and llama.cpp, a Cascade runner, traffic logger, bootstrap CIs, baselines (entropy, split conformal, FrugalGPT-style) and ablations under the same 30/20/50 protocol, plus a Rust crate. `ucci report --split test` produces ECE and a reliability table on a chosen split, so TEST-split calibration can be reported. Zenodo DOI 10.5281/zenodo.22957160.
- The author's own public replication (not independent) on CoNLL-2003 (validation + test pooled, 6,703 sentences; Qwen2.5-1.5B-Instruct small, Qwen2.5-7B-Instruct large; greedy; cost ratio c_l/c_s = 2.50 measured on an Apple M5 Max; seed-0 30/20/50 split by SHA-256 of ids): test micro-F1 small-only 0.371 (cost 1.00), large-only 0.617 (2.50), UCCI at F1 target 0.552: F1 0.564, cost 1.78, 52% escalated = 29% cheaper than always-large. Test ECE 0.698 -> 0.015 after isotonic calibration (the raw margin signal is not a probability, so the raw ECE is huge). This addresses my earlier concern that ECE was only shown in-sample: here ECE is reported on the held-out test split. The README states these numbers come from logs in runs/*/results.md (not reproduced by me).
- Listed independent re-implementations of the calibration step: SourceShift/mini-ork, shizukutanaka/Pasture, AnOversizedMooseWithSocks/leCore (code citing the paper; not evaluated by me).
- Useful for us: this is ready-made baseline infrastructure (signal extraction, isotonic calibration, cost-constrained threshold, bootstrap evaluation) we can reuse instead of re-implementing.

## Useful for us
- Clean recipe: calibrate first, threshold second; cost-constrained threshold choice on a validation set. Direct baseline for any confidence source (we can plug Decider's score instead of token margin and compare).
- Reminder to keep calibration, threshold-selection and test sets disjoint (their calibration/validation/test = 30/20/50).
