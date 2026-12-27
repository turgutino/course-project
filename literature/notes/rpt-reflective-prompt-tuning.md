# Reflective Prompt Tuning through Language Model Function-Calling (RPT) (arXiv 2605.21781v1, 2026-05-20)

Authors: Farima Fatahi Bayat, Moin Aminnaseri, Pouya Pezeshkpour, Estevam Hruschka (Megagon Labs). Code: github.com/megagonlabs/RPT. Preprint.
Read status: PARTIAL: abstract, intro, Table 2 area, Section 4.2 and limitations (about lines 1-170, 590-800, 1125-1135, 1920-1935 of 17 pages of extracted text). NOT read: method details (diagnostic function, memory, ClusterFusion), Table 1 numbers, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2605.21781

## What it is
An LLM "optimizer" calls a diagnostic function that evaluates the TARGET model on the whole optimization set, summarizes recurring failure modes and returns a structured report; the optimizer revises the prompt using the report and an accumulated memory of prior reports. Calibration signals are used in the diagnostic feedback AND in final prompt selection (reward = task score minus a Brier-type penalty). Tasks: HotPotQA, LiveBench-Math, Formula; target model GPT-4.1; optimizers GPT-5, GPT-5-mini, Gemini-3.1-Pro/Flash-Lite. Baselines: GEPA, MIPROv2, ACE. Claims: up to 12.9 points over initial prompts, competitive with state of the art, and better calibration. Calibration is measured as Brier score of the model's VERBALIZED confidence (Xiong et al. 2024).

## Protocol details worth copying (read lines 170-330)
Three splits: optimization set D_train (failure diagnosis), development set D_dev (final prompt selection) and held-out D_test. The final prompt is chosen by a scalar selection function Phi over D_dev metrics that rewards task performance and penalizes miscalibration (example: a negative Brier-score term). The target model returns (reasoning r, answer y_hat, confidence c). The diagnostic function critiques failures (1-3 failures sampled per iteration), clusters recurring failure modes (ClusterFusion) and returns a structured report; reports accumulate in memory. They also note prompts often grow during optimization without better dev performance, hence dev-set selection.

## Evidence relevant to GEPA + calibration (Table 2, verified in text)
- GEPA-C (GEPA with confidence/calibration diagnostics supplied as auxiliary side information to the reflection prompt; selection still driven mainly by task performance), GPT-5 as optimizer: HotPotQA task 57.6 -> 66.8 with Brier .410 -> .296; LiveBench-Math 40.1 -> 42.2 with Brier .543 -> .519; Formula 73.5 -> 75.5 with Brier .262 -> .246. RPT with GPT-5: HotPotQA 55.5 -> 68.4 (Brier values for RPT in the extracted text are partly cut).
- Authors' reading: calibration feedback helps GEPA on HotPotQA across optimizer LLMs, gains are more limited on LiveBench-Math and Formula; with GPT-5-mini as optimizer, confidence feedback gave no gain on LiveBench-Math and slightly hurt Formula, "suggesting that it may distract a less capable optimizer". ACE and MIPRO do not directly expose calibration diagnostics without substantial modification; GEPA can take them as auxiliary side information.
- Limitation they state: prompt optimization has no access to internal uncertainty or logits; the confidence is verbalized, "only a black-box proxy"; self-reported confidence may stay prompt-sensitive and should be validated before high-stakes use.

## Why it matters for us
- Precedent that GEPA-style prompt optimization with calibration feedback can improve Brier of a model's stated confidence, so "GEPA improves calibration" is not by itself novel; what is untested: (a) optimizing the prompt/descriptions of a trained decision model (Decider) whose probabilities come from a pointer head, (b) the routing target (cheap-model correctness), (c) combining with post-hoc recalibration. Cite as the closest GEPA+calibration prior work.
- Practical: the optimizer's strength matters (a weaker reflector can be distracted by calibration feedback); use a strong reflection LLM.
