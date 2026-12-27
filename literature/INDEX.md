# Literature index

Rule: every paper we touch gets one row here. Status says exactly how much was read. Never upgrade a status without actually reading.

Status values:
- SNIPPET = seen only in search results, citation lists, or described by another paper
- SUMMARY = read through an automated summary tool (may miss details)
- PARTIAL = full text downloaded and read by me, but only some sections (listed in the note)
- READ = main body read by me in full text (appendices may be unread; the note says which)

Priority: A = must read closely, B = skim, C = background
Last updated: 2026-11-18 (row added: startlux-decision). Papers are downloaded as PDFs to the session scratchpad (temporary); re-download from arxiv.org/pdf/<id> if needed.

| ID | Paper | Year | Status | Pri | Note file | One-line relevance |
|---|---|---|---|---|---|---|
| ucci | UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing (2605.18796) + repo README and CoNLL replication README | 2026 | READ (incl. appendices; repo READMEs read) | A | notes/ucci.md | Isotonic calibration + cost-optimal threshold; ECE reported in-sample |
| cauc | Calibration-Aware Uncertainty Cascades (2609.11446) | 2026 | PARTIAL (method, theory, Table 1; experiments rest unread) | A | notes/cauc.md | Temperature scaling, shared threshold, fusion; cost = parameter count |
| routenlp | RouteNLP (2604.23577) | 2026 | READ (main body; appendices unread) | A | notes/routenlp.md | Multi-task router, conformal cascade, distillation loop, shadow pilot |
| conformal-cascade | Conformal Cascade (2607.25018) | 2026 | READ (main body; appendices unread) | A | notes/conformal-cascade.md | Conformal set size as deferral; MCQ only; 16 samples per tier |
| cp-router | CP-Router (2505.19970) | 2025 | PARTIAL (sections 1-4.1) | A | notes/cp-router.md | Conformal set size routes LLM vs LRM; alpha via FBE on test inputs |
| racer | RACER (2603.06616) | 2026 | READ (main body; appendices unread) | A | notes/racer.md | Conformal model-SET routing with abstention |
| gepa | GEPA (2507.19457, ICLR 2026 Oral) | 2025 | PARTIAL (abstract, sections 1-5, tables 1-3, costs; appendices unread) | A | notes/gepa.md | Reflective prompt optimizer; no routing use found |
| survey-routing | Moslem & Kelleher survey (2603.04445, TMLR 08/2026) | 2026 | READ (sections 1-11; ethics + references unread) | A | notes/survey-moslem-kelleher.md | Field map, named gaps, evaluation advice |
| cascade-routing | Dekoninck et al., Unified Approach to Routing and Cascading (2410.10347, ICML 2025) | 2025 | PARTIAL (sections 1-5, lines 1-1080; appendices unread) | A | notes/cascade-routing-dekoninck.md | q - lambda*c objective; quality estimation is critical |
| chuang-uq | Chuang et al., Confident or Seek Stronger (2502.04428) | 2025 | PARTIAL (sections 1-3.2) | A | notes/chuang-2025b-uq-routing.md | 8 UQ methods; probe/perplexity best, verbalized weak (ROC AUC) |
| self-ref | Self-REF, Learning to Route LLMs with Confidence Tokens (2410.13284, ICML 2025) | 2025 | PARTIAL (sections 1-4.1 and 5.3) | B | notes/self-ref.md | Fine-tuned confidence tokens for routing/rejection |
| decider | Strands Decider (GitHub strands-labs/strands-decider; HF StrandsAgents) | 2026 | PARTIAL (GitHub README full + HF card summary; docs/ evaluation/ not read) | A | notes/decider.md | Candidate router component; calibration on routing target untested |
| llmrouter-lib | LLMRouter (2608.06867, GitHub ulab-uiuc/LLMRouter) | 2026 | PARTIAL (README + paper up to main results) | A | notes/llmrouter-lib.md | Existing routing framework; plugin interface; routing data format |
| unsolvability | Unsolvability Ceiling in Multi-LLM Routing (2605.07395) | 2026 | PARTIAL (lines 1-520) | A | notes/unsolvability-ceiling.md | Evaluation/label artifacts; routers collapse to majority class |
| routing-collapse | When Routing Collapses (2602.03478) | 2026 | PARTIAL (lines 1-460) | A | notes/routing-collapse.md | Scalar-score routers over-select strongest model; RouterBench is 94.9% near-ties |
| routerarena | RouterArena (2510.00202, ICLR 2026) | 2025 | PARTIAL (dataset, metrics, results on optimality/robustness) | A | notes/routerarena.md | Metrics: optimality ratios, robustness, latency; empirical difficulty bands |
| llmrouterbench | LLMRouterBench (2601.07206) | 2026 | PARTIAL (metrics, key findings) | A | notes/llmrouterbench.md | Routers ~equal; many fail to beat Best Single; model-recall failures |
| prefill-router | LLM Router: Rethinking Routing with Prefill Activations (2603.20895, COLM 2026) | 2026 | PARTIAL (lines 1-260) | A | notes/prefill-activations-router.md | Hidden-state probe predicting per-model correctness; calibration suite |
| routerxbench | RouterXBench, Wu et al. 2026 (2602.11877) | 2026 | PARTIAL (lines 1-1055) | A | notes/routerxbench-wu2026.md | AUROC + LPM/MPM/HCR; output-prob signals near chance on open tasks |
| routellm-read | RouteLLM (2406.18665) | 2024 | PARTIAL (lines 1-590) | A | notes/routellm.md | Preference-trained router; fragile OOD; PGR/APGR/CPT |
| frugalgpt-read | FrugalGPT (2305.05176) | 2023 | PARTIAL (lines 1-330) | A | notes/frugalgpt.md | Cascade with learned scorer and thresholds |
| hybrid-llm-read | Hybrid LLM (2404.14618) | 2024 | PARTIAL (lines 1-330) | B | notes/hybrid-llm.md | Quality-gap router; soft labels from 10 samples |
| automix-read | AutoMix (2310.12963) | 2024 | PARTIAL (lines 1-330) | B | notes/automix.md | Self-verification + POMDP router |
| early-abstention | Zellinger et al., Cost-Saving Cascades with Early Abstention (2502.09054) | 2025 | PARTIAL (lines 1-420) | B | notes/early-abstention-cascades.md | Abstention thresholds; logistic-regression calibration; 300 examples |
| conf-driven-router | Leveraging Uncertainty Estimation for Efficient LLM Routing (2502.11021) | 2025 | PARTIAL (lines 1-330) | B | notes/confidence-driven-router.md | Semantic-entropy preference labels |
| gcm | Generalized Correctness Models (2509.24988, ICML 2026) | 2026 | PARTIAL (lines 1-400) | A | notes/generalized-correctness-models.md | Small model predicts other models' correctness; calibrated; cross-model |
| cal-casc-clean | When Models Know When They Do Not Know (2601.07965) | 2026 | PARTIAL (lines 1-330) | B | notes/calibration-cascading-cleaning.md | Platt/temperature calibration; calibrated-advantage cascade |
| conf-routing-audit | What Confidence Routing Is Actually Doing (2609.27822) | 2026 | PARTIAL (lines 1-330) | B | notes/confidence-routing-audit.md | Isotonic fixes ECE (0.278->0.008) but not AUROC (0.44-0.54) |
| orchestration-gepa | When Does LLM Orchestration Pay Off? (2608.00685) | 2026 | PARTIAL (lines 1-260) | B | notes/orchestration-gepa-controlled.md | Practical GEPA budgets and gains |
| cal-first-class | Calibration as a First-Class Criterion in LLM Evaluation (2609.26489) | 2026 | SNIPPET (search only; downloaded, unread) | C | - | Position paper: model releases rarely report calibration |
| relope | ReLope: KL-Regularized LoRA Probes for Multimodal LLM Routing (2603.24787) | 2026 | SNIPPET | C | - | Probe routing degrades with visual inputs |
| datallmlab-decision | datallmlab.com blog: Decision Model LLMs: Jev, pplx-decider and Clef (WebFetch digest) | 2026 | SUMMARY | C | - | Vendor-reported figures only; other decision models exist (Perplexity pplx-decider-v1-27b Apache-2.0, Cloudflare Clef); author states no decision model was measured on a decision task and calibration was not tested |
| nadir-blog | getnadir.com "Confidently Wrong" LLM router calibration (practitioner blog) | 2026 | SNIPPET | C | - | Practitioner view on router calibration; unverified |
| conformal-llm-routing | Conformal LLM Routing with Distribution-Free Safety Guarantees (ACL SRW 2026, 2026.acl-srw.70) | 2026 | PARTIAL (lines 1-560) | A | notes/conformal-llm-routing-acl-srw.md | Input-only gate + Clopper-Pearson threshold; gate AUC 0.58-0.68 |
| dars | DARS: Rethinking Supervision for LLM Routing (2606.06924) | 2026 | PARTIAL (lines 1-300) | B | notes/dars-supervision.md | Single-shot labels are unstable; repeated observations |
| margin-sampling | Margin Sampling cascade (2405.02134, COLM 2024) | 2024 | PARTIAL (lines 1-260) | A | notes/margin-sampling-ramirez.md | Training-free first-token margin cascade; beats trained routers on short tasks |
| consroute | ConsRoute (2603.21237) | 2026 | PARTIAL (abstract + intro start only) | C | - | Reranker-based semantic-consistency soft labels; prefill hidden states as query representation; clustered Bayesian-optimized thresholds; claims >=95% of cloud quality at about 40% lower latency/cost (abstract, unverified) |
| jev-audit | Calibrated Decisions at Scale: Crash Narratives with Jev (2609.24052) | 2026 | PARTIAL (abstract, intro, key results) | A | notes/jev-crash-narratives-audit.md | Independent audit of Jev: ranks well, over-states probabilities, recalibration fixes (ECE x3.3 better); output grid |
| vllm-sr | vLLM Semantic Router (2603.04444) | 2026 | PARTIAL (lines 1-260 of 61 pages) | A | notes/vllm-semantic-router.md | Industry routing framework: signals, Boolean decisions, plugin chains, YAML/K8s config |
| aws-decider-routing | AWS Builder Center: Benchmarking Strands Decider, LLM classifiers and Bedrock routing (blog, 2026-10-09) | 2026 | SUMMARY (WebFetch digest, repo not opened) | A | notes/aws-builder-decider-routing-benchmark.md | Independent routing benchmark: Decider AUC 1.00 on task-family label, but router overhead and Best-Single baseline beat it |
| brooker-encoders | Marc Brooker, encoder vs decoder decision models (brooker.co.za 2026-10-04) | 2026 | SUMMARY (WebFetch digest) | C | - | v19 median 65 ms vs encoder-only about 35 ms; encoder e1a beats v19 on 7 of 9 internal sets but 153 vs 168 on JevBench; author calls it confounded |
| aws-decider-serving | AWS Builder Center: Serving Strands Decider on AgentCore (CPU int8) | 2026 | SUMMARY (WebFetch digest) | B | notes/practical-feasibility.md | int8 CPU serving recipe, memory 4.24 GB, latency 7.6 s/94 tokens on 2 vCPU |
| routing-plateau | The Routing Plateau (2606.07587) | 2026 | PARTIAL (lines 1-420) | A | notes/routing-plateau.md | 21 routers within about 1 pp; kNN top-2; 10-30 pp below oracle; need inputs beyond the query |
| rpt | Reflective Prompt Tuning (2605.21781) - GEPA with calibration feedback comparison | 2026 | PARTIAL (abstract, Table 2, Section 4.2, limits) | A | notes/rpt-reflective-prompt-tuning.md | GEPA-C lowers Brier of verbalized confidence (HotPotQA .410->.296); weak reflector can be distracted |
| jev-hackernoon | HackerNoon: Inside Jev (explainer; WebFetch digest of first 100K chars) | 2026 | SUMMARY | C | notes/decider.md | Vendor/third-party claims: Jev ECE 0.074 on Decision Index vs 0.014-0.018 for 27B decision models; closed weights; limitations |
| gepa-conf-adapter | GEPA ConfidenceAdapter (source code, gepa-ai/gepa) | 2026 | PARTIAL (source lines 1-330 of adapter, scoring.py) | A | notes/gepa-confidence-adapter.md | Logprob-aware classification optimization; confident-wrong feedback |
| calib-metrics | ECE estimation guidance: Roelofs et al. (2012.08668), Smooth ECE (2309.12236), How Flawed is ECE (2402.10046) | 2020-24 | SNIPPET | B | notes/calibration-metrics-guidance.md | Equal-mass bins, debiased ECE, CIs |

| firewall | Firewall Routing (Peng et al., EMNLP 2025 main.331; arXiv id not confirmed) | 2025 | SNIPPET (search + survey) | B | - | Block long-tail hard queries from the strong model; Hard/Soft Blocking; up to 5.29% APGR |

| cre-router | CRE-Router (Moslem et al. 2026) | 2026 | SNIPPET (via survey) | B | - | Cluster routing + quality-estimation cascade, latency cost |
| routerbench | RouterBench (2403.12031) | 2024 | PARTIAL (AIQ, datasets, oracle, cascade judge) | A | notes/routerbench.md | 405k outcomes; oracle picks cheap models; predictive routers rarely beat Zero router |
| four-routers | Four open-source routers, four benchmarks (2608.14641) | 2026 | SNIPPET | B | - | Common-interface comparison |
| twinrouterbench | TwinRouterBench (2605.18859) | 2026 | SNIPPET | C | - | Agentic routing evaluation |
| drift-routing | Drift-Aware LLM Routing with Sparse Contexts and Shared Budgets (2609.00662) | 2026 | SNIPPET | B | - | Budget + drift |
| planner-router | Planner-as-Router (2609.32917) | 2026 | SNIPPET | C | - | Multi-agent routing |
| r2-router | R2-Router (2602.02823) | 2026 | SNIPPET | C | - | Router that reasons |
| dueling | LLM Routing with Dueling Feedback (2510.00841) | 2025 | SNIPPET | C | - | Online feedback routing |
| c3po | C3PO (Valkanas et al. 2025) | 2025 | SNIPPET (described in Conformal Cascade) | B | - | Conformal bound on probability that cost exceeds a budget |
| jev | TypeSafe Jev docs: docs.typesafe.ai/confidence (WebFetch digest) + third-party explainers | 2026 | SUMMARY | B | notes/decider.md | Confidence for choice = (p_max - 1/n)/(1 - 1/n) (same as Decider); page makes NO calibration claims; 0.5/0.9 thresholds illustrative |
| awesome | github.com/MilkThink-Lab/Awesome-Routing-LLMs | - | SNIPPET | B | - | Curated list; use to find more papers |
| 2607.24801 | Influence of Prompt Engineering on SLMs for Guarded Query Routing | 2026 | READ | A | notes/guarded-query-routing-prompt-opt.md | GEPA/few-shot on a domain-routing classifier; GEPA best for none; indirect for us |
| 2608.23023 | Most of the LLM Routing Gap Is Task Type | 2026 | PARTIAL | A | notes/task-type-routing-gap.md | Task-type lookup recovers 72% of oracle gap; run-to-run noise 5.37%; in-sample pilot |
| 2608.08265 | Opportunity Is Not Realizability | 2026 | PARTIAL | A | notes/opportunity-not-realizability.md | Oracle vs pre-answer signal vs learned gain; selection-valid CIs; routers recover 7.5-14.4% of gap |
| 2510.19506 | Lookahead Routing for LLMs | 2025 | SNIPPET | A | notes/novelty-sweep-2026-10-24.md | Input-only routing misses output information |
| 2501.09345 | Rational Tuning of LLM Cascades via Probabilistic Modeling | 2025 | SNIPPET | B | notes/novelty-sweep-2026-10-24.md | Decision-theoretic cascade thresholds |
| CascadeDebate | CascadeDebate (ACL 2026 industry) | 2026 | SNIPPET | C | notes/novelty-sweep-2026-10-24.md | Deliberation at escalation boundaries |
| 2609.07395 | UQ for LLM Agents: taxonomy and evaluation protocol | 2026 | SNIPPET | C | notes/novelty-sweep-2026-10-24.md | Background |
| 2606.07587 | The Routing Plateau (Lu et al., re-read in detail) | 2026 | PARTIAL | A | notes/routing-plateau-lu2026.md | 21 routers on a plateau; suggests partial-output / initial-attempt confidence |
| 2510.19506 | Lookahead Routing (NeurIPS 2025), upgraded from SNIPPET | 2025 | PARTIAL | A | notes/lookahead-routing-huang2025.md | Response-aware routing; predicts latent response features |
| 2607.09197 | When is Routing Meaningful? Diversity and Robustness in LM Societies | 2026 | PARTIAL | B | notes/routing-meaningful-huot2026.md | Behavioural diversity and perturbation robustness of routers; kNN routers fragile |
| 2605.07112 | Switchcraft: AI Model Router for Agentic Tool Calling | 2026 | PARTIAL | B | notes/switchcraft-agarwal2026.md | Query-only DistilBERT router for tool calling; 84% cost cut; cheap models can cost more |
| 2605.06350 | Is Escalation Worth It? On the Depth of LLM Cascades (Bouchard; v1 titled A Decision-Theoretic Characterization of LLM Cascades) | 2026 | PARTIAL (Sections 1-5 and appendices A-C.6 mostly verbatim via a fetch agent; C.8 and table tail unseen) | A | notes/bouchard-escalation-depth-2026.md | Threshold cascades, depth rarely helps (supports X4); benefit-trained scores U_H - U_L precede our numerator; no division by cost, no guarantees, no router comparison |
| 2509.02896 | Cut Costs, Not Accuracy: LLM-Powered Data Processing with Guarantees (BARGAIN, SIGMOD'26) | 2025 | PARTIAL (Sections 3-6.3 and Appendix B mostly verbatim via a fetch agent; proofs, Appendix D, Section 6.4 unread) | A | notes/bargain-zeighami2025.md | Betting-test (WSR) guarantee for cascade thresholds, adaptive sampling: prior art for our X16 / X17; assumes a negligible proxy cost |
| 2604.14251 | Calibrate-Then-Delegate | 2026 | SNIPPET | B | notes/novelty-sweep-2026-10-30.md | Learn-then-Test threshold, bound on delegation rate |
| 2512.20012 | Reliable LLM edge-cloud-expert cascades for telecom | 2025 | SNIPPET | C | notes/novelty-sweep-2026-10-30.md | Multiple-testing thresholds with finite-sample bounds |
| 2603.08907 | Cross-Domain UQ for Selective Prediction: Bound Ablation with Transfer-Informed Betting (Basu) | 2026 | PARTIAL (abstract + about 39k of 88k characters verbatim; rest summary-only) | A | notes/betting-ablation-basu2026.md | WSR betting + LTT is the tightest non-transfer bound; TIB warm start from a source domain: candidate for our cross-task transfer problem |
| 2504.07113 | DSC benchmark (category-driven routers) | 2025 | SNIPPET | B | notes/novelty-sweep-2026-10-30.md | Routers send whole categories to the strongest model |
| 2609.20824 | Can Small Language Models Know What They Don't Know? Semantic Entropy as a Confidence Signal for Sub-3B Models (Mudgal) | 2026 | PARTIAL (text via fetch agent; figures unseen) | B | notes/small-lm-semantic-entropy-mudgal2026.md | Token entropy ~0 on 2-5 token answers of sub-3B models; semantic entropy routing gains without cost saving; small samples, no reasoning models |
| startlux-decision | StartLux-Decision: AutoThink Decision Models with RL for Calibrated Deliberative Decisions (2610.17309) | 2026 | READ (full text via arXiv HTML; appendices skimmed) | A | notes/startlux-decision.md | The model family behind our E0 audit and the likely referent of the supervisor's "startlux"; introduces policy-induced miscalibration and policy-aware calibration (most relevant to our threshold guarantee) |

Not covered yet: Not Diamond, Martian, OpenRouter (commercial routers); JevBench itself; Decider docs/evaluation files.
