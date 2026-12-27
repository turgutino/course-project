# Most of the LLM Routing Gap Is Task Type (arXiv 2608.23023v2, 25 Aug 2026)
Author: Janghoon Lee (Redrob; single author, pilot study, preprint). Read status: READ abstract, introduction, setup, execution noise floor, gap decomposition and the scoring-rule section (about 60% of the text, lines 1-1170 of the extracted file); NOT read: sections 6-7 (adopted policy details, limitations in full) and appendices. Date read: 2026-10-22.

## Design
14 models (OpenAI, Anthropic, Google, xAI, DeepSeek, Moonshot, Alibaba, mostly frontier-tier through one gateway), 294 queries = 7 task types (knowledge/MMLU-ProX, math/MGSM, instruction/IFEval, extraction, tool call/BFCL, abstention, coding/LiveCodeBench) x 3 languages (Korean, English, Hindi) x 14 items per cell. Every model answers every query; the whole matrix is run twice at temperature 0, seed 42.

## Findings
- Execution noise: 221 of 4,116 model-query cells (5.37%) change correctness between two identical runs; billed cost moves -3.81%. Temperature 0 is not deterministic on this stack. They treat accuracy differences below about 3.06% of items (and 5.37% of cells) as unresolved.
- Oracle minus best single (both-run rule): 274 vs 245 of 294 = 9.86 points (7.3 to 10.5 across seven scoring variants).
- A static lookup "best model per task type" recovers 21 of the 29 items (72.4%); adding language recovers 2 more; 6 of 294 items (2.04%) remain, smaller than the noise floor. The adopted static table answers 262/294 at $3.33 vs the best single model's 245 at $7.69 (in-sample).
- Which model is "best single" depends on the scoring rule: five different models top ten defensible rules, top-two margins at most 2.7 points.
- All numbers are fitted and scored on the same 294 questions with no holdout (in-sample); the author says so.

## Limits
Pilot, one gateway, 14 items per cell, in-sample, a single author, no learned router actually trained; coding is the main within-type residual. The paper does not claim routers are useless.

## Consequences for us (my reading)
1. Always include a task-type (or dataset-id) lookup baseline: a learned router must beat it on a held-out split. In LLMRouterBench the dataset id is a free feature.
2. Our measured gains are small (about +3.3 points for cheap-first vs gpt-5): the same order as run-to-run flips (3-5%). We need bootstrap CIs and, where possible, repeated runs; the benchmark provides one run per model, so we cannot measure its noise floor.
3. "Best single" is not a fixed point: report it under the scoring rule used and check sensitivity.
4. Complements the routing-plateau paper: the gap that remains after task type is small, so a router that mostly identifies task type will look good without doing anything subtler.
