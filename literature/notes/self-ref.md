# Learning to Route LLMs with Confidence Tokens (Self-REF) (arXiv 2410.13284v3, ICML 2025)

Authors: Yu-Neng Chuang, Prathusha K. Sarma, Parikshit Gopalan, John Boccio, Sara Bolouki, Xia Hu, Helen Zhou (Rice, Apple)
Read status: READ sections 1-4.1 (abstract, intro, related work, method, datasets/baselines list; lines 1-420 of 2,052). NOT read: results, ablations, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2410.13284

## Method
- Fine-tune a LOCAL small LLM (LoRA) so that after its own answer it emits a confidence token: <CN> if the answer was correct on the training set, <UN> if wrong. Training data built from the base model's own predictions on the training set; gradients from incorrect answers are masked, so the model does not learn wrong answers.
- Confidence score = P(<CN>) / (P(<CN>) + P(<UN>)). Unconfident samples can be subsampled with proportion alpha.
- Uses: (1) routing: if score < t, send to a bigger model (they use Llama-3-70B); (2) rejection: abstain ("none of the above").
- Datasets: MMLU, OpenBookQA, GSM8K, MedQA. Baselines: verbalized uncertainty (Tian 2023), zero-shot logits, verbalizing yes/no token, fine-tuned logits, random routing to 70B.
- They claim (abstract) confidence tokens beat verbalization and token probabilities for routing and rejection. Numbers not read.

## Notes
- The confidence here is aligned to CORRECTNESS, not to answer consistency; it is a trained head on the same model, conceptually the same kind of object as Decider's calibrated confidence, but Self-REF needs fine-tuning each small model on correctness labels.
- They say their focus goes beyond calibration to downstream utility.

## Useful for us
- A learned post-hoc confidence baseline for white-box open models, if our dataset has correctness labels per task for the small model.
- Shows the recipe "label by correctness of the cheap model, train a confidence head" which is also how a router/Decider recalibration would be trained.

## Calibration vs routing utility (Section 5.3 and Table 2, READ lines 805-830 and 1044-1070, 2026-10-14)
They measure ECE, Brier score and cross-entropy of the confidence scores and the minimal routing rate needed to match Llama3-70B-Instruct performance (Llama3-8B and Mistral-7B as local models; MMLU, OpenbookQA, GSM8K, MedQA). Result in their words: "although Self-REF often achieves the best or second-best calibration scores, better-calibrated methods do not guarantee optimal results for routing"; Self-REF has the best routing rate everywhere but not always the best calibration. They cite Huang et al. 2023 that well-calibrated confidence need not correlate strongly with correctness. => Calibration (ECE/Brier) is not the same as discrimination (what routing needs); we must report both and not claim routing gains from calibration alone.
