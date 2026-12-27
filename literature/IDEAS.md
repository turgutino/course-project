# Ideas and combinations

Every idea: where it came from, status (raw / promising / dropped), and why. Updated 2026-10-14 after reading 10+ papers.

## Working research question (raw)
Is the confidence of a small trained decision model (Strands Decider) calibrated and discriminative for the routing target "will the cheaper LLM answer this task correctly?", how does it compare with other confidence sources (token margin/perplexity, verbalized, probes) under one protocol, and does GEPA-optimized prompting of the decision/router step improve routed accuracy (performance first) and later the cost-quality tradeoff?

## What the literature gives us (verified in full text unless noted)
- Calibrate-then-threshold recipe: isotonic (UCCI) or temperature scaling (CAUC); threshold by cost-constrained validation or by the large model's accuracy (CAUC).
- Set-based conformal deferral: Conformal Cascade (sampling frequency, 16 samples/tier), CP-Router (option logits), RACER (model sets + abstention).
- Quality estimation is THE critical factor (Dekoninck): cascades help only if post-hoc estimates are much better than ex-ante ones.
- Confidence source ranking (Chuang 2025b): probe/perplexity > verbalized; measured by ROC AUC (discrimination), not ECE.
- Existing framework: LLMRouter (MetaRouter plugin interface, per-(query, model) performance records, lambda sweep for performance-cost frontier).
- Decider: trained pointer head, one forward pass, reports confidence; includes model routing as a stated use case; calibrated on classification-type tasks; weaker on long documents.

## Candidate contributions (hypotheses, none validated)
1. Decider calibration-transfer test. Measure held-out ECE, reliability, AUROC of Decider's confidence for "cheap model correct?" on the supervisor dataset; compare with raw token-margin, perplexity, verbalized confidence; recalibrate (isotonic, temperature) using separate splits. [promising: cheap, falsifiable, directly in the title (uncertainty-calibrated)]
2. GEPA on the routing step: optimize the router prompt (LLM-based router) or the question/option wording for Decider, with text feedback built from routing mistakes. Metric first = routed accuracy (supervisor said performance first). [promising but unvalidated: GEPA only shown on generative/QA tasks; needs a pilot]
3. Evaluation done properly: discrimination (AUROC), calibration (ECE on held-out data, never on the fitting set; UCCI reports ECE on its calibration set), and performance-cost frontier by sweeping lambda in q - lambda*c; low-cost / balanced / high-accuracy regimes; OOD split. [low effort, raises rigor]
4. Framework as an LLMRouter plugin: implement our routers (Decider router, GEPA router, calibrated cascade) as MetaRouter subclasses; reuse its data engine format and CLI. [promising for the "industry framework" request; to confirm with supervisor]
5. Online threshold adaptation with calibrated confidence (survey gap 1). [stretch goal]

## Evaluation protocol checklist (collected from the papers; apply to every experiment)
1. Baselines always: Random, Best Single (hindsight), Oracle, always-cheapest, always-strongest; report Gain@B and Gap@O (LLMRouterBench). Many published routers do not beat Best Single.
2. Report separately: discrimination (AUROC of confidence for "cheap model correct"), calibration (ECE and reliability curves on HELD-OUT data; fit calibrator on a different split; UCCI's in-sample ECE is the cautionary example), and the accuracy-cost frontier (sweep lambda in q - lambda*c).
3. Report consensus regimes of the dataset (all correct / all fail / disagreement) and a HARD slice defined as n_correct <= max(3, floor(0.3 K)) models solving the query (Routing Plateau); hard queries carry 53-81% of the oracle-router gap. Original item: report consensus regimes of the dataset (all models correct / all fail / disagreement) and accuracy on the "only 1-3 models correct" slice (model-recall failures).
4. Empirical difficulty bands from the number of models that solve each query (RouterArena), and accuracy per band; per input-length bucket (Decider calibration/latency depend on length).
5. Robustness: decision consistency under paraphrase/typos (RouterArena; Decider reports paraphrase consistency 0.861 on JevBench).
6. Router overhead: latency and cost of the router itself (RouterArena, prefill paper: 0.76% cost overhead for a small encoder; Decider about 115 ms on RTX 3090).
7. Label hygiene (Unsolvability Ceiling): exact-match or verifier labels preferred; avoid an LLM judge that shares weights with a candidate; control truncation and answer-format parsing; check class imbalance of the "cheapest correct model" label and use class-weighted/cost-sensitive objectives.
8. Splits: calibration set, threshold-selection (validation) set, test set disjoint (UCCI 30/20/50); test sizes large enough that differences exceed noise (Decider repo: under about 10 of 231 tasks is noise).
9. Uncertainty in results: multiple seeds and bootstrap CIs.

## Motivation sentence for the report/introduction (verified quote in substance)
Routing Plateau (2606.07587): query-only routers plateau 10-30 pp below the oracle regardless of method, data (10x), encoder size or fine-tuning (+1.24 pp); the authors conclude that progress may require "evidence from model execution, such as partial output trajectories or confidence estimates derived from an initial attempt" - i.e., calibrated post-generation confidence, our topic.

## Evidence about the ceiling of query-only routing (Routing Plateau, LLMRouterBench, conformal-routing gates)
Query-only routers across many designs land within about 1 pp of each other, 10-30 pp below the oracle; gates for predicting cheap-model correctness reach AUROC only 0.58-0.69 (conformal routing paper, RouterXBench). So any claim that Decider or GEPA "improves routing" must be measured as: AUROC/ECE of the correctness prediction, accuracy on the slice where models DISAGREE, and gain over Best Single and kNN. Post-generation signals (cascade) are the natural way beyond the plateau and match the project title (uncertainty-calibrated cascade).

## Experiment 0 (cheap, local, no supervisor data needed): audit Decider's own calibration claims
Install strands-decider (WSL2 or CPU), serve Qwen3.5-2B v1-2610, run the 231 JevBench public tasks, then compute standard ECE of p_max (equal-mass bins), Brier, and reliability on raw per-option probabilities, and compare with the repo's ECE definition (normalized confidence (N*p_max-1)/(N-1), equal-width bins, temperature fit by ECE grid search). Hypothesis from code reading (not tested): for N>2 the repo's INTERNAL ECE can mislabel a calibrated model as under-confident and the fitted T<1 may over-sharpen probabilities. Partial counter-evidence already found: the third-party JevBench harness uses standard top-label ECE on max(probs) and reports 0.052-0.072, so any distortion is probably small on JevBench. Outcome either way is reportable (confirm or refute) and gives us a first calibration pipeline; also note JevBench Brier is a multi-class SUM (2x the binary squared error), not comparable to ordinary Brier.

## Independent evidence on Decider-as-router (AWS Builder Center blog, 107 held-out requests; see notes/aws-builder-decider-routing-benchmark.md)
Decider recognizes request TYPE almost perfectly (AUC 1.00 for a family-defined multi-step label) but as a per-request router on CPU it cost more than it saved and lost to "always Llama 4 Scout"; tier-option descriptions written by hand mattered (one wrong description hurt). Implication for novelty: the interesting open question is not "can Decider tell task types" (yes) but "does Decider/GEPA predict per-query correctness of a cheaper model better than simple baselines, once calibrated" (unknown). Always include Best Single and per-family oracle baselines.

## Prior art on GEPA + calibration (so we do not over-claim novelty)
RPT paper (Megagon Labs, 2026-05): feeding calibration diagnostics to GEPA (GEPA-C) lowered the Brier score of GPT-4.1's VERBALIZED confidence (HotPotQA .410 -> .296 with a GPT-5 optimizer); gains smaller on math/formula; weaker optimizers can be distracted. Not tested: trained decision models, routing targets, interaction with post-hoc recalibration. (notes/rpt-reflective-prompt-tuning.md)

## Strongest new hypothesis (from Decider's own measurements, 2026-10-14)
H-GEPA-wording: Decider's authors measured that answer sensitivity to question wording is inversely proportional to task competence (spread 0.006 on a strong task, 0.149 on a weak one) and advise trying several phrasings. Predicting another model's correctness is a weak-competence task, so wording should matter most there. GEPA automatically searches and refines wording (instructions) from error feedback. => Test: take the supervisor's correctness labels, define a fixed set of Decider question templates, evaluate AUROC/ECE per template, then let GEPA optimize the template (and option descriptions) on a train split; compare with hand-written and with frozen-LLM option-logit baselines. This combines Decider + GEPA + calibration in one falsifiable experiment.
Concrete text parameters for GEPA to optimize (Decider's input format has a `criteria` dict of per-option descriptions plus an `instructions` string): the tier descriptions ("what kind of request belongs to tier 1 / 2 / 3") and the instruction wording. GEPA candidate = {"instructions": ..., "tier_1_desc": ..., "tier_2_desc": ..., "tier_3_desc": ...}; per-example score = Brier-style on the router's probability of the chosen/correct tier; text feedback built from mistakes (e.g. "cheap model failed on a multi-step arithmetic request that you labeled tier 1"). Two framings to compare: (A) category routing as in JevBench `routing` tasks (task type -> specialist model) and (B) difficulty routing (predict which tier suffices).
Baselines to include: (1) frozen instruct LLM read through option-letter logits (SemIf-style; 0.810 on JevBench from a frozen Qwen3.5-4B, close to or above trained 2B Deciders), (2) token-margin / perplexity of the cheap model, (3) hidden-state probe on the cheap model (RouterXBench, 0.69 AUROC at best), (4) embedding + logistic regression with Platt/isotonic, (5) GCM-style fine-tuned correctness model if compute allows.

## Additional candidate (from Decider docs)
6. Use Decider's `choice` primitive (best calibrated by the repo's own ECE definition, 0.040; generalizes best to unseen tasks) rather than `noul` (ECE 0.162) for routing questions; compare against a probe on hidden states (prefill-activations paper) and a calibrated logistic regression on embeddings. [promising, testable once data arrives]

## Framework design pattern to copy (from vLLM Semantic Router and LLMRouter)
signals (confidence sources) -> calibration layer (our addition) -> decision rules (threshold / conformal / lambda-sweep) -> model selection + cost accounting -> logging; everything driven by declarative YAML config; provider abstraction; plugin discovery. Option: implement as an LLMRouter plugin (MetaRouter subclass) or as a small standalone package with the same separation.

## Methodology templates collected (2026-10-14)
- Cluster-aware splits and repeated 50/50 out-of-fold recalibration (Platt and isotonic) with bootstrap CIs, from the independent Jev audit (notes/jev-crash-narratives-audit.md). Report calibration slope and intercept separately; use equal-mass or grid-exact ECE with CIs.
- Conformal Clopper-Pearson threshold on a gate score gives a high-probability bound on the failure rate among routed queries without needing calibration (notes/conformal-llm-routing-acl-srw.md); compare against calibrate-then-threshold.

## Hard constraints discovered (2026-10-14)
- Hardware: RTX 3060 Laptop 6 GB VRAM, 15.7 GB RAM, Windows 11 with WSL2 Ubuntu, Python 3.13. Decider 2B inference only (Qwen3.5 base, about 4.5 GB download); larger Deciders and fine-tuning not feasible locally (see notes/practical-feasibility.md).
- GEPA needs per-example scores (summed on minibatches, averaged on validation): use a per-example proper scoring rule (Brier/log-loss) as the metric, not ECE (notes/gepa.md, adapter contract).
- Data: precomputed per-model outcomes are essential (we cannot afford to re-run many LLMs); ask the supervisor to confirm the dataset contains them.

## Open questions for the supervisor / dataset
- Tasks and labels? Per-model outcomes per task (needed for training/calibrating routers; RACER and RouteNLP-style methods need them)?
- Which models: open weights (token probabilities available) or API-only? Which cost basis?
- Is "performance" = final task accuracy of the routed system (confirmed 2026-10-14)? Does the dataset allow the cascade (post-generation) setting, or only pre-generation routing?
- What does "startlux" mean (Strands?)?

## Risks
- Many near-neighbors in 2026 (UCCI, CAUC, Conformal Cascade, CP-Router, RACER, RouteNLP); our claim must be narrow and measured, not "first calibrated cascade".
- Headline numbers in these papers are self-reported on different protocols; UCCI's ECE is in-sample; CC's gains are at oracle-tuned operating points; CAUC's gains over strong cascade baselines are small.
- Decider is one week old; several checkpoints (v19, v21, qwen3.5-v1-2610, gemma4 sizes). Pin the exact name.
- GEPA gains may not transfer to short decision prompts.

## Dropped ideas
- "Decider calibration was never measured" (wrong: AWS reports Brier/ECE on JevBench; open question is transfer to routing targets).
- "Build a new routing framework from scratch" (LLMRouter already exists; better to extend it unless the supervisor insists otherwise).
