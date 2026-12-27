# A Unified Approach to Routing and Cascading for LLMs (arXiv 2410.10347v4, ICML 2025)

Authors: Jasper Dekoninck, Maximilian Baader, Martin Vechev (ETH Zurich). Code: github.com/eth-sri/cascade-routing
Read status: READ sections 1-3 (abstract, intro, optimal routing, cascading as sequential routing; lines 1-560 of 2,700 of extracted text). NOT read: section 4 (cascade routing), section 5 experiments, appendices with proofs.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2410.10347

## Main ideas
- Routing = choose one model per query; cascading = run models in sequence and stop when satisfied. Both are formalized as linear optimization: maximize expected quality s.t. expected cost <= budget B.
- Optimal routing (Thm 1): pick the model maximizing q_hat_i(x) - lambda * c_hat_i(x); ties broken by a mix gamma of cheapest/most expensive tied model (so the optimal strategy can be PROBABILISTIC; prior deterministic routers cannot express it exactly). lambda and gamma are fitted on a validation set to meet budget B.
- Cascading reinterpreted as a sequence of routing problems over "supermodels" M_{1:j} (run models 1..j, take the best). Quality of a supermodel = E[max(q_1..q_i)], which needs uncertainty of each quality estimate (variance estimated on validation data). Optimal cascade (Thm 2) uses per-step lambda_j.
- Cascade routing (section 4, claimed): generalizes both; after each model's output it may jump to ANY remaining model (skip, reorder), not only the next one. Claimed gains: up to 8% on RouterBench and 14% on SWE-Bench over routing/cascading; new cascading strategy beats existing cascades by over 10% in some scenarios (abstract/intro claims, tables not read).
- Prior threshold cascades are optimal only under strong conditions (Corollary 1: cost independent of x, etc.).
- Counter to common belief: cascading does not need models of very different size (they say they show this; evidence not read).

## Experiments (READ lines 560-1080, 2026-10-14) - important caveats
- RouterBench experiments (Table 1) use SIMULATED quality estimates: true quality plus zero-centered Gaussian noise (sigma_ante before generation, sigma_post after), modelled as linear functions, as in the RouterBench paper; they are NOT real predictors. AUC (%) with 3/5/11 models at low/med/high noise: Linear interpolation 69.62 / 69.22 / 70.51; Routing 79.73-71.81 (3 models), 81.24-71.33 (5), 83.25-72.67 (11); Cascade baseline 80.86-72.48, 82.33-69.53, 84.48-69.79; Cascade (their optimal) 81.09-72.67, 83.06-70.18, 84.47-70.26; Cascade routing 82.36-73.22, 84.33-72.75, 87.24-74.40. Gains of cascade routing over baselines are "between 1% to 4%" (absolute AUC points; they express them as 13-80% relative to the linear-interpolation baseline); the gap narrows as noise rises. Up to 8% over cascading and 12% over routing only at particular noise settings (Fig. 2).
- Real-world benchmarks (Table 2, AUC): with accurate estimators by construction: SWE-Bench (post-hoc quality from running ground-truth tests; cost = latency) cascade routing 54.12 and 51.09 (10 / 5 models) vs routing 40.47 / 39.40 and baseline cascade 38.52 / 45.89 (routing no better than trivial baseline there; the baseline threshold cascade fails with binary feedback); Qwen Math+Coder with the origin benchmark as a feature (accurate ex-ante): cascade routing 48.55 vs routing 47.46. With POOR estimators (classification ARC-Challenge, MMLU-Pro, MixEval; open-form MMLU-Pro and GSM8K; quality estimator from log-probability features following Gupta et al. 2024): cascade routing 75.52 / 64.84 (classification, Llama / Gemma) and 79.88 / 59.66 (open-form) vs linear interpolation 74.28 / 61.68 and 79.11 / 54.10; margins "up to 1.2%" over baselines; the gains are as small as in the high-noise simulations.
- Takeaway: the large reported gains depend on having accurate quality estimators (tests, or task origin as a feature); with realistic log-prob estimators gains are about 1 point of AUC. This again says the QUALITY ESTIMATOR (calibrated, discriminative) is the bottleneck, which is our topic.

## Most important statement for us
"Cascading approaches are only advantageous when the post-hoc quality estimate provides significantly better information than the ex-ante estimate. If this improvement is minimal, it would be more effective to directly route queries to the most suitable model, bypassing the cascading process." => Quality estimation (ex-ante for routing, post-hoc for cascading) is THE critical factor. This directly motivates measuring and calibrating confidence, and also asks us to test whether a post-generation confidence actually beats a pre-generation one on our data.

## Useful for us
- A principled cost-aware objective: q - lambda*c with a single trade-off parameter, instead of ad-hoc thresholds. Gives us a clean way to trace the cost-quality curve by sweeping lambda.
- Baseline: their routing/cascading/cascade-routing code on RouterBench-style data.
- Requires quality estimators q_hat and variance estimates; calibration of q_hat matters (our topic).

## Doubts / not checked
- Experiments, proofs, and the claimed numbers (8%, 14%, 10%).
