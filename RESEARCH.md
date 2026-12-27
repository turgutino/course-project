# Literature / landscape check (2026-10-14)

Source: web search summaries only. No paper was opened and read in full. Numbers are the papers' own claims, not verified. Many items are recent preprints.

## 1. Cost-aware routing (well covered)
- FrugalGPT: cascade, cheap model first, escalate if a quality score is below a threshold.
- RouteLLM (ICLR 2025): binary router strong vs weak model, trained on human preference data.
- RouterBench: evaluation dataset (405k+ inference outcomes).
- Surveys: arXiv 2603.04445 (Dynamic Model Routing and Cascading).

## 2. Uncertainty-calibrated routing (CLOSE to our title, check novelty)
- UCCI (arXiv 2605.18796): isotonic calibration of token-margin uncertainty, cost-optimal threshold. One task (NER), one workload.
- RouteNLP (arXiv 2604.23577): conformal cascade + distillation loop.
- CAUC (arXiv 2609.11446): calibration-aware uncertainty cascades.
- Conformal Cascade (arXiv 2607.25018): accuracy guarantees for multi-tier cascades (only reference list seen).
- CP-Router, C3PO: related, seen only as citations.

## 3. Evaluation infrastructure (reusable)
- RouterArena (ICLR 2026): open platform + leaderboard. Critics say model pools differ across routers.
- LLMRouterBench (arXiv 2601.07206): 400k+ instances, 21 datasets, 33 models.
- TwinRouterBench, "Unsolvability Ceiling" paper (evaluation artifacts).

## 4. Existing frameworks
- LLMRouter (UIUC, GitHub ulab-uiuc/LLMRouter, arXiv 2608.06867): 16+ routers, OpenAI-compatible server.
- vLLM Semantic Router, LiteLLM, Portkey, Kong AI Gateway (gateways / rule-based or embedding-based).
- Not Diamond, Martian, OpenRouter: NOT covered by the search, still unknown.

## 5. GEPA and Strands Decider
- GEPA: prompt optimizer (arXiv 2507.19457). Search found NO work using it for model routing. Possible gap.
- Strands Decider 2B (2026-10-01): closed-option decision model with confidence. CORRECTION (2026-10-14): AWS does report calibration (Brier 0.280, ECE 0.072 on JevBench for qwen3.5-v1-2610; per-primitive temperature fitted on held-out short classification). Remaining possible gap: calibration for routing targets ("will the cheap LLM be correct?"). See literature/notes/decider.md.

## 6. Close reading of the 3 nearest papers (2026-10-14)
UCCI (2605.18796) - read via HTML: two-model cascade (4B -> 12B), one NER task, 75k queries. Token-margin uncertainty -> isotonic regression -> cost-minimizing threshold. ECE 0.12 -> 0.03, 31% cost cut at F1 0.91. Not done: multi-task, >2 tiers, learned router, prompt optimization, dollar cost. Authors say: single domain, static calibration, no drift handling. Did not run RouteLLM (needs preference labels).
CAUC (2609.11446) - read via HTML: post-hoc temperature scaling per model, shared threshold, fusion of small+large outputs after deferral. 6 multiple-choice benchmarks + vision. Baselines include RouteLLM, GraphRouter, FrugalGPT. Cost = parameter count / GFLOPs (not dollars). Not done: learned query-specific routing, open-ended generation, real API price or latency.
RouteNLP (2604.23577) - read via local PDF text extraction: DistilBERT multi-task router + conformal cascade + distillation loop. Six tasks (finance, support, legal), 8-week shadow pilot (customer service only). Own limitations: conformal coverage degrades under shift (8.1% violations vs 5% target), English only, BERTScore proxy for quality. No ECE reported (grep found none), no prompt optimization.
Common gaps seen in all three: none uses GEPA or any prompt optimizer; none tests Strands Decider; each uses ONE fixed uncertainty source (token probabilities); none compares calibration quality across several confidence sources on the same data.

## Conclusions
- A general "cost-aware router" is NOT new. Calibrated cascade routing is an active area with several 2026 preprints.
- A framework with many routers already exists (LLMRouter), so "build a framework" alone is not a contribution.
- Possible differentiators (hypotheses, unverified): (a) test whether Decider 2B confidence is calibrated and fix it; (b) GEPA-optimized router prompts, evaluated on the cost-quality frontier; (c) compare against UCCI / conformal baselines on the supervisor's dataset.
