# GEPA ConfidenceAdapter (gepa-ai/gepa, src/gepa/adapters/confidence_adapter/)

Source read: the actual Python source (confidence_adapter.py first 140 lines of 618; scoring.py first 200 of 206) downloaded from GitHub raw on 2026-10-14 and the GEPA README. NOT read: the rest of confidence_adapter.py (evaluate, make_reflective_dataset, feedback builder), the online guide (gepa-ai.github.io/gepa/guides/confidence-adapter/), the external library llm-structured-confidence.
Date read: 2026-10-14

## What it is (verified in source)
A GEPA adapter for STRUCTURED-OUTPUT CLASSIFICATION where the model must choose an enum value. It uses token-level logprobs (via the library llm-structured-confidence; needs a model/API that returns logprobs) to detect "lucky guesses" and feeds confidence diagnostics into the reflection LLM. Install: pip install "gepa[confidence]". Data instance: {input: text to classify, additional_context: dict, answer: expected label}. Per-example trajectory includes the parsed value, joint logprob of the target field, top alternative tokens with probabilities, correctness, blended score, and a human-readable feedback string (the top 3 alternatives appear in feedback).
Scoring strategies map (is_correct, logprob) to a score in [0, 1] (higher better), degrading to plain accuracy when logprobs are unavailable:
- LinearBlendScoring (recommended default): incorrect -> 0.0; correct with probability exp(logprob) >= threshold (default 0.5) -> 1.0; correct but uncertain -> linear between min_score_on_correct (default 0.3) and 1.0.
- ThresholdScoring: 1.0 only if correct AND probability >= threshold (default 0.7).
- SigmoidScoring: sigmoid(steepness * (p - midpoint)) when correct (defaults midpoint 0.5, steepness 10).
Typical joint logprob values: about -0.1 (very confident) to -5.0 (very uncertain); below -10 near-random guessing.

## Feedback text design (verified in _build_feedback)
The reflection LLM receives, per example: "Correct." (confident), "Correct but uncertain (p%) ... nearly split with alternatives ... cannot reliably distinguish" (low confidence), and for errors a message scaled by the model's certainty: confident wrong ("WRONG - model has p% certainty on X but the correct answer is Y ... the prompt is actively misleading it ... add explicit rules to disambiguate X vs Y"), medium, or uncertain wrong. Defaults: top 3 alternatives shown; high_confidence_threshold should be set high (about 0.99) because enum-constrained structured outputs usually give probabilities above 95%. So over-confidence IS surfaced to the reflector as text, even though the numeric score does not penalize it beyond 0.

## Why this matters for us
- It is the existing GEPA component closest to our problem: GEPA optimizing a classification prompt where the objective rewards CONFIDENT correctness, not just accuracy. A router prompt that outputs an enum (cheap / medium / strong, or "cheap model suffices": yes / no) fits its input contract.
- BUT its scores reward high confidence on correct answers; they are NOT calibration objectives (a confident wrong answer simply scores 0; nothing penalizes over-confidence directly, and the blend uses fixed thresholds). Using it as-is optimizes for sharpness/accuracy; for a calibrated router we may need a custom metric (e.g., a proper scoring rule such as Brier or log loss on the router's probability vs. the observed cheap-model correctness) plus text feedback describing over/under-confidence. This custom metric/adapter would be our own contribution, built on the same interface.
- Requires logprobs: usable with open models served by vLLM/Ollama (or APIs that return logprobs). Decider itself outputs probabilities through its own server, not via this adapter; integrating Decider would require our own GEPAAdapter (implement evaluate and make_reflective_dataset per the README).
- Also exposes the general optimize_anything API (evaluator returns a float and can log Actionable Side Information) and dspy.GEPA; max_metric_calls is the budget knob (README quick start: 150 calls; paper: hundreds to thousands).
