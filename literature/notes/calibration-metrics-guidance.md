# Calibration measurement guidance (methodology note, from web search snippets only)

Status: SNIPPET-level. Sources seen in search results, NOT opened: Roelofs, Cain, Shlens, Mozer, "Mitigating Bias in Calibration Error Estimation" (arXiv 2012.08668); Kumar et al. 2019 debiased estimator; Blasiok and Nakkiran, "Smooth ECE: Principled Reliability Diagrams via Kernel Smoothing" (ICLR 2024, arXiv 2309.12236); "How Flawed is ECE? An Analysis via Logit Smoothing" (arXiv 2402.10046); T-Cal (arXiv 2203.01850). Date: 2026-10-14.

## What the search summaries say (unverified details)
- Binned ECE can be biased in either direction depending on bin count, sample size and the kind of miscalibration; it is more strongly biased for well-calibrated models because binned estimates are non-negative, so histogram noise looks like miscalibration. Binned estimates use equal-width bins by default; equal-MASS (equal-count) bins have lower bias.
- Recommended fixes: debiased binned estimator with equal-mass bins (variant of Kumar et al. 2019), or ECE_sweep (largest number of bins that preserves monotonicity of the calibration function); Smooth ECE (kernel smoothing, hyperparameter-free in practice) for bin-insensitive reliability diagrams and a consistent measure.
- With small n the estimator is both biased and variable: report a confidence interval (bootstrap) with any ECE number.
- The comparison Smooth ECE vs debiased ECE at small n was not found in the sources: unresolved.

## How this changes what we do (proposal)
- Report ECE with equal-mass bins and bootstrap CIs; also report Brier score (proper scoring rule) and reliability diagrams; consider Smooth ECE.
- Evidence from papers we actually read that ECE is easy to game or mislead: UCCI reports ECE on the calibration set (in-sample); the confidence-routing audit shows isotonic reduces ECE 0.278 -> 0.008 while AUROC stays 0.44-0.54; Decider's own docs show NLL-fitted temperature improving likelihood but worsening ECE, and ECE moving with GPU numerics on 231 tasks.
- Therefore: fit calibrators on one split, measure ECE/Brier/AUROC on a disjoint split, cross-fit if data are small, report CIs.
- To verify later: open the Roelofs paper and the Smooth ECE paper and check the exact estimators before implementing.
