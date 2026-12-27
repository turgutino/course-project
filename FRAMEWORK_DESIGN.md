# Framework design proposal (draft, 2026-10-24; nothing here is built yet)

Goal (supervisor's wish, interpreted): the routing research should end up as a clean, reusable, industry-looking framework, not a pile of scripts. This document turns the current experiments into components, so that the thesis code can be organised that way later. It is a proposal for discussion.

## 1. What the experiments imply for the design
- The signals that worked are cheap to compute after a first attempt (token probabilities), but the largest part of the saving came from task-type and cost awareness. The framework must therefore treat three things as first-class: (a) a task-type or domain tag, (b) a per-query cost estimate, (c) optional first-attempt evidence.
- Thresholds do not transfer across task types: calibration data per task type is a required input, with a safety margin, and the framework should report when it lacks it.
- Two designs compete and both must be supported: a cascade (cheap model first, escalate) and a direct router (choose one model before answering). The price ratio decides which is better (X5).

## 2. Components (each a small module with one interface)
1. SignalProvider: query-side (task tag, prompt length, optional embedding) and answer-side (token-probability features from the cheap model's output, optional hidden-state probe). Returns a feature dict per query.
2. Estimators: P(cheap wrong), P(expensive right | cheap wrong), expected expensive cost; fit/predict with cross-fitting helpers; calibration check (ECE, reliability) built in.
3. Ranking policy: score = P(wrong) x P(expensive right) / predicted cost (cost-aware), with the P(wrong)-only and random rankings as baselines.
4. Threshold calibrator: chooses the threshold on a labelled calibration sample with a stated accuracy tolerance and a safety margin; refuses or warns if the sample is smaller than a configured minimum.
5. Executor: cascade runner and direct router behind one interface; model backends as plugins (OpenAI-compatible endpoints, local transformers, vLLM); logs cost, tokens, latency per call.
6. Evaluation harness: loads routing datasets (LLMRouterBench adapter first), cross-fitted evaluation, leave-one-task-out and few-shot recalibration protocols, bootstrap intervals, accuracy-cost curves, report generation (the scripts experiments/lrb_*.py are the prototypes).
7. Serving layer (optional): an OpenAI-compatible HTTP endpoint that applies the policy per request, plus metrics (escalation rate, cost saved against an always-expensive reference, drift of the calibration).

## 3. Configuration
One YAML file per deployment: model pool with prices, task tags and their calibration files, tolerance and margin, which signals are enabled, backends, logging. Example keys: pool.cheap, pool.expensive, tolerance_points, safety_margin_points, min_calibration_queries, ranking (A|B|C), mode (cascade|direct).

## 4. Fit with existing frameworks
LLMRouter (MIT, plugin interface for custom routers) and vLLM Semantic Router (signals, decisions, plugins in YAML) are the natural hosts; the design above maps to a custom router plugin plus a signal plugin. A first integration step is a LLMRouter-compatible data adapter for per-(query, model) records, which the evaluation harness already needs for LLMRouterBench.

## 5. Quality bar (what makes it look and be industrial)
Typed interfaces, unit tests on the estimators and the threshold calibrator (including the winner's-curse margin), a reproducible run script per experiment with fixed seeds and recorded configuration, no overwriting of results, documentation of every metric (the evaluation notes in literature/notes are the source), continuous checks that the evaluation protocols stay honest (training-chosen thresholds, held-out reporting).

## 6. Open decisions for the user and the supervisor
Whether the deliverable is mainly the thesis or also an installable package; which serving stack to target; how much effort to spend on the serving layer versus more experiments; whether the supervisor's dataset will provide per-model outcomes (needed for calibration).


## 7. Built versus missing (updated 2026-10-30 20:10)
Built and verified against the experiment scripts (see routerkit/README.md for the result files): signals (per-task normalisation), cross-fitted estimator, rankings A/B/C, honest threshold calibration, guaranteed calibration (empirical Bernstein and betting bounds), decision rule, cascade executor with pluggable backends, TOML config, LLMRouterBench adapter, three evaluation CLIs; 21 unit tests (tests_routerkit/run_all2.py).
Missing: real model backends (API, local transformers; need keys or model calls), a second dataset adapter (the supervisor dataset, status unknown), the direct pre-answer router as a package module (X7 is still a script), per-task calibration store and the warning when a task has too few calibration queries (config key min_calibration_queries exists but is not enforced), serving layer, LLMRouter plugin wrapper.

Update 2026-10-30 20:25: also built since the list above: generic dataset format (adapter_generic.py), calibration-size guard (guard.py), 30 tests (run_all3.py). The X4 three-tier cascade gave no gain, so no middle tier is planned.
