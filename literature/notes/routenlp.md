# RouteNLP: Closed-Loop LLM Routing with Conformal Cascading and Distillation Co-Optimization (arXiv 2604.23577v1, 2026-04-26)

Authors: Dongxin Guo, Jikun Wu, Siu Ming Yiu (HKU; Stellaris AI Limited). Code: github.com/bettyguo/RouteNLP
Read status: READ main body in full (abstract through conclusion, lines 1-894 of extracted text, PDF downloaded directly). NOT read: appendices A-K (calibration details, adaptation protocol for baselines in App. E, queueing simulation in App. J, deployment discussion in App. K).
Date read: 2026-10-14
Link: https://arxiv.org/abs/2604.23577

## Method (verified in text)
- Four tiers: T1 DistilBERT fine-tuned per task ($0.01/1K), T2 Mistral-7B + LoRA ($0.10/1K), T3 Mixtral-8x7B AWQ ($0.80/1K), T4 GPT-4-Turbo ($8/1K). ~800x cost range.
- Difficulty-aware router: DistilBERT multi-task head predicting the cheapest tier whose output is above a per-task quality threshold tau_t; labels come from running ALL queries on ALL models; loss = route CE + lambda_c cost + lambda_q hinge (lambda_c=0.3, lambda_q=0.5). Task embedding (64-d). The router sees only the query text (not document context).
- Cascade: token-level uncertainty u = mean(1 - p(token)); escalate if u > delta(k, task); delta set per task and tier by conformal risk control on 500 calibration examples, alpha=0.05 (marginal guarantee; they report 4.2% violation with Wilson CI [2.5, 6.6]).
- Co-optimization loop: cluster escalation failures (PCA 128-d, k-means k=10), distill T4 outputs for hard clusters into cheaper tiers (SeqKD), retrain router, recalibrate; 2-3 iterations.

## Benchmark and baselines
Six tasks: Financial NER and Summarization (SEC EDGAR, expert annotations), Customer-service Intent (BANKING77 + 3,000 enterprise intents) and Response Generation, Legal Clause Extraction and Risk Assessment (CUAD re-annotated). 40,200 train / 8,800 test. Baselines: Always-T4, Always-T2, Random, Rule-Based, FrugalGPT, Hybrid LLM, RouteLLM, AutoMix; the 2-model methods (Hybrid LLM, RouteLLM) were EXTENDED BY THE AUTHORS to 4 tiers with 4-class heads trained on identical data; faithful binary variants cost 2.1-3.4x more (Appendix E). 5 seeds, paired bootstrap.

## Results (Table 2, volume-weighted over six tasks)
- Quality ratio / cost ratio vs Always-T4: RouteNLP .971 / .159; Hybrid LLM .972 / .312; RouteLLM .969 / .246; FrugalGPT .967 / .284; AutoMix .958 / .231; Always-T2 .891 / .013; Rule-Based .943 / .198.
- p99 latency 387 ms vs 841 (RouteLLM) from an M/M/c queueing SIMULATION; SLA violations 2.3% vs 17.2% (RouteLLM).
- Ablations: no cascade quality -1.9 pts; no co-optimization cost +28%; no task conditioning cost +18%; targeted distillation 21.7% cost reduction vs random distillation 9.4%.
- Per-task: structured tasks 78-85% cost reduction with <1% quality loss; generation tasks 40-47% with 2.7 pt BERTScore (CS response) and 1.8 pt ROUGE-L (summarization) drops.
- Human eval (200 samples x 2 generation tasks, 3 annotators): 74.5% match or exceed T4; 8-9% of all generation queries substantially worse; router-human agreement 84-87%.
- Pilot (shadow deployment, ~5K queries/day, 8 weeks, customer service only): cost reduction 58% (simulation 62%), T4 share 9.7%, coverage violation 4.8%; audit of 500 responses 91% acceptable, 2.6% unacceptable vs 1.8% baseline. Not an A/B test.
- Break-even cost ratio about 25x (58% savings at 200x, 41% at 100x). Router overhead 4.2 ms (p99 8.1 ms).
- Failure patterns: multi-step reasoning 42%, domain knowledge 31%, ambiguous difficulty 27%.

## Own stated limitations (verified)
Pilot only customer service; benchmark adapts public data with enterprise annotations; loop ran on benchmark data not production logs; shadow deployment; conformal coverage degrades under shift (up to 8.1% vs 5% target); English only; BERTScore proxy agreement with humans 84-87% unverified under shift; loop costs about $2,400 one-time (about 120 GPU-hours).

## My observations (not claims from the paper)
- The T1 tier is a fine-tuned specialist (DistilBERT), which makes the 78-85% savings on structured tasks easy to get; savings depend heavily on having such cheap specialists.
- Baselines were adapted by the authors, so baseline strength depends on that adaptation (Appendix E not read).
- Calibration is reported as conformal coverage violation rate, not ECE or reliability curves of the router/cascade confidence (no ECE found by text search).
- The router's strength is multi-task conditioning (task ID known); in our setting task identity may or may not be available.

## Useful for us
- Evidence for an industry-style multi-tier system and the break-even analysis (cost ratio ~25x) to include in our discussion.
- Failure-driven retraining idea (cluster escalations) as a possible later extension.
- Pilot-style reporting: simulated vs live gap (62% vs 58%).
