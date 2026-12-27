# Prior-art check per pipeline step (web search, 2026-10-14)

Read status: SNIPPET only. These are search-engine summaries of pages; I did NOT open the papers. Verify before citing. Not yet in INDEX.md.

## Step 1. Decider-style option-letter probabilities as a confidence signal
- 2606.29490 "Reported Confidence in LLMs Tracks Commitment More Than Correctness": letter-only outputs can be very confident even when wrong (pairwise judging setting). Risk for us.
- wavect.io blog "anyjev calibration option order bias": option order/prior bias in Jev-style models; fix with or without labels. Practitioner source. Check: shuffle option order in E0.
- Strands Decider criticism (blogs, not peer reviewed): AWS ranks 3rd of 33 in the 2B class on JevBench public set, 1st only if three slightly larger models are excluded; numbers are AWS's own and not independently reproduced; a GoPenAI analysis claims Mapika decider-2b v11 beats it on accuracy and Brier; one report: easy 1.000, standard 0.875, hard 0.505. HN thread: news.ycombinator.com/item?id=49987076 (comments not read). eesel.ai/blog/strands-decider is a hands-on review (findings not seen).

## Step 2. Calibration (isotonic / temperature) for routing
- 2410.13284 Confidence Tokens (ICML 2025): better calibration does NOT guarantee better routing; check calibration against the routing outcome (accuracy at cost).
- UCCI (read): isotonic beats temperature scaling there (ECE 0.03 vs 0.08, in-sample).
- Letter-parse failures (5.4-12.4% on MMLU in one eval, more for small models) inflate apparent unsolvability: count parse failures separately.

## Step 3. GEPA on a short decision prompt
- 2607.24801 "Influence of Prompt Engineering on Small Language Models for Guarded Query Routing": DSPy baseline vs few-shot vs GEPA on 7 small models; GEPA was best for NO model, few-shot best for 4 of 7. Direct warning for our H-GEPA-wording hypothesis. Must read.
- 2605.21781 RPT (GEPA + Brier feedback improves Brier on HotPotQA; weaker on LiveBench-Math). 2605.06937: GEPA metric as calibration-time utility in evidence synthesis; higher calibration cost than simple approaches.
- No source found combining GEPA + DSPy + cost-aware model selection.

## Step 4. Routers vs simple baselines
- 2505.12601: simple kNN matches or beats complex learned routers.
- LLMRouterBench (2601.07206): many routers fail to beat the best single model; gap to oracle = model-recall failures.
- 2608.23023 "Most of the LLM Routing Gap Is Task Type": title suggests a task-type baseline explains most of the gap. Must read.
- 2608.08265 "Opportunity Is Not Realizability: Selection-Valid Diagnostics for Multi-LLM Routing": diagnostics for evaluation validity. Must read.
- Routing collapse (2602.03478, read earlier).
- Reported methodology flaw in one preprint: router fit and scored on the same 294 questions.

## Consequences for our plan
1. Always include kNN, task-type and Best Single baselines.
2. Evaluate calibration AND routing outcome, never ECE alone.
3. Treat GEPA as unproven for short decisions; plan a few-shot baseline against it.
4. In E0 shuffle option order and count parse failures; do not trust AWS's ranking without our own run.
