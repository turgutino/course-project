# When Does LLM Orchestration Pay Off? A Controlled Evaluation of Accuracy, Cost, and Task Difficulty (arXiv 2608.00685v1, 2026-08-01)

Authors: Nicolas Leins, Nico Pelleriti, Jana Gonnermann-Mueller, Sebastian Pokutta (Zuse Institute Berlin, TU Berlin). Preprint.
Read status: PARTIAL: lines 1-260 of ~23 pages (abstract, intro, related work, experimental design, GEPA protocol 3.4). NOT read: results, statistics, appendices.
Date read: 2026-10-14
Link: https://arxiv.org/abs/2608.00685

## Why in our index
Independent, practical use of GEPA as a STANDARD prompt optimizer for fair comparisons; gives realistic GEPA budgets and observed gains. Not a routing paper.

## Study (verified)
Self-Refine, Best-of-N (3 samples), Debate (5 calls) vs task-only and CoT single-call baselines; 5 open-weight backbones (DeepSeek V4 Flash, Gemma 4, GLM 4.7 Flash, Qwen 3.6, GPT-OSS Puzzle 88B); 3 domains from Easy2Hard-Bench (Lichess chess puzzles, Codeforces, AMC math) with item-level difficulty; fixed 200-item evaluation subsets. Claims: orchestration gains moderate and benchmark-dependent (largest +4.6 pp over optimized CoT, +4.5 over task-only) at roughly 2-4x tokens; difficulty predicts lower accuracy but does NOT predict larger orchestration benefit; strong method-by-backbone interactions (so decisions should be model-specific).

## GEPA protocol they used (verified, Section 3.4)
- Each method's prompt components optimized by GEPA under a common budget: a 100-item subset of the training split per benchmark, split 50 train / 50 validation; max 750 metric calls (15 per training example); plus a weighted-token cap equal to a full CoT GEPA run (40M tokens Codeforces, 75M Lichess; weighted tokens = input + 4 x (output + reasoning)).
- One GEPA run per method-benchmark; DeepSeek V4 Flash as task, profile and reflection model; best-validation candidate chosen.
- Example gain: Codeforces CoT prompt validation accuracy .20 (seed) -> .82 (selected).
- Failure case: on AMC, GEPA did not improve the near-saturated seed, so a hand-crafted prompt was used instead (an exception to the automated protocol).

## Relevance for our GEPA experiments
- A 50/50 train/validation split of only 100 items was enough for GEPA to find large gains when the seed prompt was weak (CoT on Codeforces); no gain when the seed was already near saturation (AMC).
- Budget planning: 750 metric calls per run; with reasoning models token costs can be tens of millions. A router prompt run is short (one short decision per example), so cost should be far lower, but this needs a pilot measure.
- Prompt optimization effort should be controlled when comparing methods (their main methodological point): when comparing a GEPA-optimized router with baselines, give baselines comparable tuning effort.
