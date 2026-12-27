# When Models Know When They Do Not Know: Calibration, Cascading, and Cleaning (arXiv 2601.07965v2, 2026-06-28)

Authors: Chenjie Hao, Weyl Lu, Yuko Ishiwaka, Zengyi Li, Weier Wan, Yubei Chen (UC Davis, Aizip, SoftBank). Preprint.
Read status: PARTIAL: lines 1-330 of ~19 pages (abstract, intro, method, start of experiments). NOT read: cascading results tables, data cleaning results, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2601.07965

## Method (verified)
- Unified calibration formulation for vision and language models: confidence c_M(X, Y) vs verifier score v(X, Y); calibration = making the binned mean confidence equal the binned mean verifier score. Uses SAMPLE-BASED (equal-count) binning, not equal-width.
- Calibrators: temperature scaling (vision / multi-class), Platt scaling (language / code; sigmoid(a * mean_logit + b), fit with NLL on a held-out validation set, binary verifier such as code execution).
- Two empirical observations used as foundations: (1) higher confidence corresponds to higher accuracy within a model, even uncalibrated; (2) calibration fit on a validation split stays calibrated on a held-out test split (reliability diagrams Fig. 1, ECE Tab. 1; they split the validation set in half, one for calibration, one for testing).
- Calibrated advantage routing for cascades: for the bins of the small model's calibrated confidence (histogram-equalized), compute a_i = mean calibrated confidence of the large model - mean calibrated confidence of the small model in bin i; accept the small model's answer when its confidence falls in the K bins where the large model's advantage is smallest, else call the large model. K trades accuracy for efficiency. Also large-large cascades (two models of comparable scale) claimed to exceed either model alone, including ImageNet-1K.
- Tasks: ImageNet-1K, MBPP, BigCodeBench, ARC-Challenge, GSM8K, MMLU. Training-free apart from the calibrators.

## Notes for us
- Another confirmation that held-out calibration transfers within a distribution (consistent with Decider's own statement), and a concrete, cheap routing rule based on calibrated confidence DIFFERENCE between models (needs both models' calibrated confidences).
- Equal-count binning for ECE/reliability is a good default with small data (our supervisor dataset may be small).
