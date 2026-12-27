# Project plan v2 (2026-10-15)

Title: Research on Cost-Aware & Uncertainty-Calibrated LLM Router. Supervisor: Prof. Ruirui Li.
Priority (confirmed by supervisor): final task accuracy of the routed system first, cost later.
Supersedes the stage list in PLAN.md. Language rule: all work in English.

## Working thesis (a hypothesis, not a claim)
A well-calibrated confidence signal, evaluated honestly, is the most reliable route to better routing. We combine existing components, measure each alone, and show whether the combination helps. GEPA-tuned question wording is an experiment, not the foundation (one study found GEPA best for no model in small-model query routing, arXiv 2607.24801, snippet only).

## Phases and tasks

### P0. Server setup (needs user's SSH, user has authorization)
- Conda env on /root/autodl-tmp (system disk has 9.5 GB free). Redirect pip/HF caches to the data disk.
- HF_ENDPOINT=https://hf-mirror.com (huggingface.co unreachable).
- Check GPU is free before each run (shared machine). Do not touch other people's folders.
- Read the model card of the cached StartLux-Decision-2B. Is it what the supervisor meant by "startlux"? (inferred from the cache name only).
- Smoke test: strands-decider and StartLux on 5 tasks. Check Python 3.10 compatibility.

### P1. Read gate (before building anything big)
Read in full: 2608.23023 (routing gap is task type), 2608.08265 (selection-valid diagnostics), 2607.24801 (GEPA for small-model query routing). Output: keep or change the plan.

### P2. E0: how reliable is the Decider confidence?
- 231 public JevBench tasks. Standard ECE(p_max), Brier, reliability diagram, AUROC of correctness vs confidence.
- Option-order shuffle, parse/format failures counted separately, easy/standard/hard breakdown.
- Same for StartLux-Decision-2B if available. Result decides whether the signal is usable.

### P3. Public routing testbed (does not wait for the supervisor dataset)
- Pick a public set with per-query, per-model outcomes (RouterBench, LLMRouterBench, RouterArena: check license and format first).
- Use it to build and debug everything; swap in the supervisor dataset around 2026-10-28.

### P4. Framework skeleton
- Data format: per (query, model) record with correctness, cost, tokens (LLMRouter-compatible).
- Splits: calibration / validation / test, cluster-aware, never reuse a split for two jobs.
- Metrics: routed accuracy, Gain@B, Gap@O, AUROC, ECE (held-out), Brier, cost-quality curve, hard slice.
- Baselines: Best Single, Random, Oracle, task-type, kNN, LogReg, token margin.

### P5. Signals and calibration
- Signals: Decider/StartLux probabilities, token margin, entropy, kNN features.
- Calibrators: isotonic, temperature, Platt (via ucci-router where possible).
- Decision rules: cost-constrained threshold; conformal set size (CP-Router style); risk-bounded gate.

### P6. Combination and ablations
Each component alone vs combined, same splits and seeds, bootstrap CIs. Report discrimination, calibration and routed accuracy separately. Also report negative results.

### P7. GEPA pilot
Per-example Brier-based score, validation scores averaged. Compare against: hand-written prompt, few-shot, ConfidenceAdapter. Kill criterion: if no gain over few-shot on held-out data, report as negative result.

### P8. Supervisor dataset integration (~2026-10-28)
Convert to the P4 format, rerun P5 and P6, check what changes.

### P9. Cost stage and writeup
Router cost counted in the objective, final tables, English report.

## Order and gates
P0 and P1 first (parallel). Then P2 (gate: is the confidence signal usable?). P3 and P4 next. Then P5, P6, P7. P8 when data arrives. P9 last.

## Run protocol (no wasted runs)
Every experiment gets a short card in experiments/CARDS.md BEFORE it runs:
1. Question and hypothesis, in one sentence each.
2. Decision it changes: "if result A, we do X; if result B, we do Y". No decision, no run.
3. Metric, split and baseline fixed in advance (no choosing after seeing results).
4. Cheapest valid version first: pilot on ~5-20 items, check the pipeline and cost, then the full run.
5. Cache every model output (jsonl, resumable) so nothing is ever recomputed; save config, seed, git/commit-less version stamp, and date.
6. Negative results are logged in LOG.md like positive ones.

| Step | Decision it changes |
|---|---|
| P1 read gate | keep or change the plan (GEPA role, evaluation design) |
| P2 / E0 | usable signal: continue with Decider confidence; unusable: switch to token margin / probes / kNN as main signal |
| P3 testbed | pipeline and baselines debugged before the supervisor data arrives; no value if no public set has per-model outcomes: then skip and build synthetic checks only |
| P7 GEPA | keep GEPA in the method or report it as a negative result |

## Open questions for the user (not the supervisor)
Course deadline and deliverable form; team size; whether the supervisor dataset has per-model outcomes or only queries and gold answers; which models will be in the pool.
