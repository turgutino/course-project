# routerkit

Cost-aware cascade routing core: a cheap model answers first, a calibrated score decides whether to escalate to an expensive model. The package is the packaged, tested form of the experiment scripts in `experiments/`. It is a research prototype, not a product.

## What is in it
| module | purpose |
|---|---|
| `signals.py` | per-task normalisation of the cheap model's token-probability features (statistics from the fit part only) |
| `data.py` | `PairData` and the LLMRouterBench adapter (`load_lrb_pair`); a new dataset needs one new adapter returning `PairData` |
| `estimators.py` | cross-fitted logistic estimator (out-of-fold scores) |
| `ranking.py` | escalation rankings A (P(cheap wrong)), B (A / predicted cost), C (A x P(expensive right given cheap wrong) / predicted cost) |
| `calibrate.py` | honest threshold choice on training data (cheapest threshold within a tolerance of always-expensive accuracy) |
| `guarantee_fs2.py` | fixed-sequence selection with a pluggable bound (superseded by guarantee_fs3.py, which also permutes the losses) |
| `guarantee_fs.py` | formally valid selection of the guaranteed threshold (fixed-sequence testing, or a union bound); use this one for the guarantee statement (X20) |
| `bounds_tib.py`, `ranking2.py` | transfer-informed bound (variance warm start; no gain in X23c) and rankings with a separate normalisation set (needed for an unseen task type: `rank_scores` leaves its features at zero) |
| `bounds_plugin.py`, `guarantee_fs3.py` | plug-in betting bound (one predictable bet) and fixed-sequence selection with a fixed random permutation of the losses: tighter than the 8-bet bound (X22b: 36.4% / 29.8% saving at 5 points with 1,900 / 400 queries, 0% violations); the order must be exchangeable for efficiency (X22) |
| `guarantee.py`, `bounds.py` | threshold choice with a finite-sample guarantee (empirical Bernstein or betting bound, delta 0.1) |
| `policy.py` | decision rule (0 keep cheap, 1 escalate, 2 expensive only) |
| `direct.py`, `embeddings.py`, `evaluate_direct.py` | direct pre-answer router (query features + embedding PCA), embedding loader, CLI |
| `executor.py` | cascade runner with pluggable backends (no network code; real backends are not written) |
| `adapter_generic.py` | generic dataset format `routerkit-pair-v1` (export and load); a new dataset needs one conversion script |
| `guard.py` | warns or refuses when a task type has too few calibration queries (25 rough, 400 for a guarantee) |
| `config.py` | TOML run configuration (see `configs/lrb_gpt5.toml`); unknown keys are rejected |
| `evaluate.py`, `evaluate_ranked.py`, `evaluate_guaranteed.py` | command-line honest evaluations (refuse to overwrite their output) |

## Verified against the original scripts (Qwen3-8B -> gpt-5, 2,435 queries)
| check | command | reproduces | result file |
|---|---|---|---|
| P(wrong) cascade | `python -m routerkit.evaluate` | Q1: saving 9.4 / 18.5 / 35.0% at 1 / 2 / 5 points | `runs_lrb/eval_20261030_183558.md` |
| rankings A / B / C | `python -m routerkit.evaluate_ranked` | Q8: C saves 16.8 / 25.6 / 47.8% | `runs_lrb/evalranked_20261030_193419.md` |
| guaranteed thresholds | `python -m routerkit.evaluate_guaranteed --seeds 0,1` | X17 full rows: betting bound 6.3 / 14.8 / 34.8% saving with 0% violations | `runs_lrb/evalguar_20261030_193907.md` |
| valid selection rules | `experiments/lrb_x20.py` | X20: fixed-sequence = X17 numbers (6.3 / 14.8 / 34.8%); union bound 4.4 / 12.0 / 30.5%; simulated violation rate 0.0-0.7% at delta 0.1 (X21b) | `runs_lrb/x20_20261030_210425.md`, `runs_lrb/x21b_20261030_211016.md` |
| direct router | `python -m routerkit.evaluate_direct --emb ...` | X7: 10.2 / 18.5 / 42.1% saving | `runs_lrb/evaldirect_20261030_202012.md` |
| executor | `tests_routerkit/run_all3.py` | replay of recorded outcomes equals the vectorised cost and accuracy | console |

All commands are run from the course-project folder (the config paths are relative); on the server use the `envs/decider` environment. Tests: `python tests_routerkit/run_all3.py` (works without pytest; 44 tests).

## Limits (read before relying on it)
- The savings are for one benchmark and one cheap/expensive pair; a large share comes from the task type (a task-only router reaches about the same, see `REPORT_E2.md`). Thresholds do not transfer across task types: calibrate per task type, about 25 labelled queries are a rough minimum, 400-800 for a guarantee.
- The savings depend on the price ratio (they fall when the cheap model is not much cheaper).
- The guarantee technique (betting test with threshold selection) is known from the literature (BARGAIN and others, see literature/notes); the guarantee is for i.i.d. calibration losses and does not cover the mild dependence of cross-fitted scores.
- Only the LLMRouterBench adapter exists; no real model backends; no serving layer.
- Token-probability features are recomputed by teacher forcing from recorded outputs, not taken from sampling time.
