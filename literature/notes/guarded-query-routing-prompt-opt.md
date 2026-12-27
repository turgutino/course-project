# Influence of Prompt Engineering on Small Language Models for Guarded Query Routing (arXiv 2607.24801, July 2026)
Authors: Sleher, Brach, Kostal, Galke (Slovak Univ. of Technology, Univ. of Southern Denmark). Read status: READ in full text (all 15 pages, tables included); reference details not checked. Date read: 2026-10-22.

## What it is (and is not)
Task = "guarded query routing" (GQR): classify a text into 3 domains (law, finance, healthcare) or reject it as out-of-distribution. It is NOT choosing among models by cost; it is a domain classifier with a reject option, run by a small LLM that must emit exactly one label. Benchmark GQR-Bench, score = harmonic mean of ID and OOD accuracy.

## Results
- 22 open models evaluated (270M to 70B) with a fixed prompt: GQR 8.3 to 96.0. Gemma 3 27B 96.01, Llama 3.3 70B 95.65, Gemma 3 12B 95.57: saturation once the model is capable enough. Below about 2B parameters models collapse.
- Typical failure of mid-size models is not knowledge but FORMAT/commitment: they reject almost everything (OOD accuracy above 99%) but do not commit to a valid label (ID accuracy: Granite 4 Tiny 37%, Llama 3.2 3B 18%, Mistral 7B 70%).
- 7 models re-run with DSPy: bare signature, BootstrapFewShotWithRandomSearch (6 demos, 4 candidates, 30 training samples) and GEPA (teacher gpt-5.4, light preset, 100 train / 30 validation samples, initialised from the few-shot prompt). Few-shot best for 4 of 7 models, DSPy baseline best for 1, standard prompt best for 2 (Qwen3.5 4B and 2B). GEPA best for NONE, though better than the standard prompt for Qwen3.5 9B (94.55 to 95.58) and Granite 4 Tiny (54.29 to 81.58) and worse for Qwen3.5 0.8B (60.35 to 48.92) and Mistral 7B (few-shot 90.87 to GEPA 82.94).
- Gains come from repairing ID commitment (Granite 37% to 95% ID with few-shot) while OOD accuracy drops (99.75% to 67.18%).
- Latency: optimised prompts are longer, 2x to 6x slower (0.05 to 0.28 s per query). Non-LLM fastText/WideMLP baselines are 2-3 orders of magnitude faster; WideMLP with a confidence threshold scores 87.74.

## Limits stated or visible
Single run, no variance; GEPA used a very small budget (light preset, 30 validation items) and a strong external teacher; tied to one schema (3 domains + one catch-all); no LoRA/QLoRA tried.

## Consequences for us (my reading)
1. My earlier claim "GEPA is not best for any model, so the GEPA hypothesis weakens" must be softened: the evidence is indirect (different task, a generative router that must follow an output format, tiny GEPA budget, single run). Decider/StartLux read option probabilities through a pointer head or option-letter logits, so the format-following failure that prompt optimisation repairs there does not exist for them.
2. What does transfer: exemplars can lower accuracy (Qwen3.5 2B 90.6 to 70.4); always keep the standard prompt and a few-shot prompt as baselines; report variance.
3. A plain WideMLP/fastText-style classifier is a strong, cheap baseline, in line with kNN results elsewhere.
