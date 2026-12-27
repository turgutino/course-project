# Work log (newest first)

## 2026-12-27 (Phase 2c graph-free `DM-Learned` CostBench evaluation — 630 episodes, $0 extra API cost)
Closed the main limitation of M2 (reliance on Dijkstra over CostBench's explicit typed tool graph):
implemented `extract_graph_free_tool_features` (10 strictly local, scale-invariant features: cost and
cost-per-span ratios, composite/target flags, step span, admissible count, Bayesian `rel_lcb`, local
rank percentile) and `GraphFreeToolRegretModel` (`HistGradientBoostingClassifier`) in
`routerkit/agent/decision_model.py`, trained strictly offline on 300 disjoint `CostBench`
`train_queries` (`n_samples=7,538`, `train_acc=96.5%`), with **ZERO Dijkstra / lookahead calls at
test time**. Unit suite updated to **54/54 PASS** (`recovery-tests.cmd`).

Re-ran `experiments/agent_costbench_real.py --per-task 5 --max-cloud-calls 80`
(`runs_agent/costbench_edge_cloud_20261227_151301.md`, 30 held-out test queries x 3 regimes x 7
policies = 630 episodes; `0 / 80` live cloud calls used via SHA-256 disk cache + `5` live local RTX
3060 calls):
- **`DM-Learned-Escalate` (100% graph-free, 0 Dijkstra at test time)** matched the Dijkstra upper
  bound `DM-Joint-Escalate` across all 3 regimes:
  - `static`: **96.7%** success, **96.7%** exact-opt (`1.00x`), **+11.9%** Saved/Solved, **TC-ECE `0.034`**.
  - `cost_change`: **100.0%** success, **100.0%** exact-opt (`1.00x`), **+11.8%** Saved/Solved, **TC-ECE `0.053`**.
  - `ban_tool`: **96.7%** success, **96.7%** exact-opt (`1.00x`), **+16.3%** Saved/Solved, **TC-ECE `0.027`**.
- **`DM-Learned-Reroute` (100% graph-free, 0 Dijkstra, 0% Cloud calls):**
  - `static`: **100.0%** success, **100.0%** exact-opt (`1.00x`), **+21.3%** Saved/Solved (exact match to graph upper bound).
  - `cost_change`: **100.0%** success, **93.3%** exact-opt (`1.04x`), **+15.9%** Saved/Solved (vs `+18.9%` graph upper bound).
  - `ban_tool`: **100.0%** success, **96.7%** exact-opt (`1.02x`), **+25.9%** Saved/Solved (vs `+27.3%` graph upper bound).
- Caveat: `GraphFreeToolRegretModel` was trained on CostBench travel-domain instances (disjoint
  `train_queries`); transfer to completely unseen unstructured tool ecosystems (e.g., live
  `tau2-bench`) remains future work.

## 2026-12-26 (Phase 2b real Edge-to-Cloud CostBench evaluation — N=30 x 3 regimes = 450 live episodes)
Ran `experiments/agent_costbench_real.py` (`runs_agent/costbench_edge_cloud_20261226_183107.md`) with
local RTX 3060 `qwen25-1.5b` (Ollama, `$0`, `0.57s/call`, `logprobs=True`) as Edge Tier 0 and
`deepseek-flash` (Cloud API, `logprobs=True`, `deepseek-v4-pro` permanently blocked) as Tier 1 across
`N=30` balanced CostBench test queries (5/task x 6 tasks) x 3 regimes (`static`, `cost_change`,
`ban_tool`) = 450 live episodes:
- **Key discovery ("Silent Suboptimal Tool Trap"):** Standard logprob/validity routing (`DM-Cascade`)
  achieved `100%` task success and cut Cloud LLM cost by ~50%, **yet degraded total Cost/Solved by
  `-19.1%` (`static`), `-93.5%` (`cost_change`), and `-13.4%` (`ban_tool`)** because the Edge model
  proposed syntactically valid, high-logprob (`>0.85`), economically suboptimal tools (`1.42x–2.30x`
  tool cost, `20%–30%` exact-opt).
- **`DM-Joint-Escalate` (general High-Level Decision Model adding observable tool-regret + Bayesian
  reliability gate, zero future leakage):**
  - `static`: **96.7%** success (vs `AlwaysCloud` 80.0%), **96.7%** exact-opt (`1.00x`), **+11.9%**
    Saved/Solved (`$0.00558` vs `$0.00633`), **-46%** Cloud LLM cost, **TC-ECE `0.034`** (vs `0.107`).
  - `cost_change`: **100.0%** success (vs 96.7%), **100.0%** exact-opt (`1.00x`), **+11.8%**
    Saved/Solved (`$0.00542` vs `$0.00615`), **-58%** Cloud LLM cost (`$0.00045` vs `$0.00108`).
  - `ban_tool`: **96.7%** success (vs 80.0%), **96.7%** exact-opt (`1.00x`), **+16.3%**
    Saved/Solved (`$0.00575` vs `$0.00686`), **-46%** Cloud LLM cost, **TC-ECE `0.027`** (vs `0.072`).
- **`DM-Joint-Reroute` (structured-graph variant, `0%` Cloud calls):** `100.0%` success, `100.0%`
  exact-opt, **+21.3% / +18.9% / +27.3%** Saved/Solved across `static` / `cost_change` / `ban_tool`.
  Caveat: `DM-Joint-Reroute` requires typed tool preconditions/costs; `DM-Joint-Escalate` is the
  general-purpose decision model.

## 2026-12-26 (Phase 2 real 5-model LLMRouterBench evaluation — $0 API cost)
Ran `experiments/agent_multimodel_lrb.py` (`runs_agent/multimodel_lrb_20261226_171043.md`) on 100% real
outcomes & billed USD costs from `data/llmrouterbench_compact.jsonl` across a 5-model pool
(`deepseek-v3-0324`, `qwen3-235b-a22b-2507`, `deepseek-r1-0528`, `gpt-5`, `gemini-2.5-pro`), 5 seeds x
5-fold stratified CV (train-only predictors, calibrators, and lambdas):
- **ALL_14_DATASETS (`N=13,596`, ref `gemini-2.5-pro` 59.56%, `$0.06519`, Oracle 78.39%):**
  - `DM-Direct (betting guar)`: **+69.9%** saving at 1 pt (-0.66 pp loss, 4% viol), **+73.5%** at 2 pts
    (+0.01 pp loss, 4% viol), **+84.7%** at 5 pts (+3.22 pp, 4% viol).
  - `DM-Cascade (betting guar)`: **+68.9%** at 1 pt (-0.53 pp, 8% viol), **+73.3%** at 2 pts (+0.32 pp,
    **0% viol**), **+86.3%** at 5 pts (+3.26 pp, 8% viol). Plain `SkillOrchestra` violated **52%** at 5 pts.
  - Policy-aware calibration improved selected-route ECE (`0.0246 -> 0.0237`).
- **AGENTIC_HARD_SUBSET (`tau2` 278 + `swe-bench` 500 + `hle` 2,158 = `N=2,936`, ref `gpt-5` 28.68%, `$0.07614`, Oracle 48.84%):**
  - `DM-Cascade (plain)` beat `SkillOrchestra` at every tolerance: 1 pt (+28.0% vs +24.9%), 2 pts
    (**+36.6%** vs +30.5%), 5 pts (**+45.0%** vs +30.5%).
  - `DM-Cascade (betting guar)` achieved **+39.7%** saving at 5 pts (4% viol), still beating
    `SkillOrchestra` (+30.5%) with a formal episode-level guarantee; `DM-Direct (betting guar)` saved
    **+13.6%** at 1 pt while beating `gpt-5` by +1.19 pp (-1.19 pp loss, 8% viol).
  - Honest calibration nuance: on the smaller `N=2,936` subset, per-route isotonic slightly overfit
    (`0.0386 -> 0.0452`), showing per-route calibration requires sufficient per-route sample volume.
- **Zero-retraining dynamic adaptation (2.5x `gpt-5` price spike):** `DM-Direct` adapted immediately
  to **+59.0%** (`ALL_14`) / **+59.8%** (`AGENTIC`) saving vs stale `SkillOrchestra` (+30.5% / +34.7%),
  with an explicit accuracy-cost trade-off reported in `runs_agent/multimodel_lrb_20261226_171043.md`.

## 2026-12-23 (deep literature sweep: agent scheduling, joint model+tool routing, UQ & risk control)
Triggered by Prof. Ruirui Li's 2026-12-23 feedback pivoting final-project scope toward a cost-aware,
uncertainty-calibrated **High-Level Decision Model (`高级决策模型`)** for **multi-model + multi-tool
agent scheduling (`智能体调度`)**. Completed 8-round web-search synthesis (~65 papers, 2025–Dec 2026;
status: **web-search synthesis only, not full-text PDF reads** — verify exact numbers from primary
PDFs before thesis citation). Full map saved in shared vault
`D:/Super Intelligence/Project-Vaults/Course-Project/Research/Agent-Decision-Model-Pivot-2026-12-23.md`.
Key anchors & methodological constraints:
- **Closest competitors (no novelty overclaims):** NVIDIA `ToolOrchestra` (`arXiv:2511.21689`, GRPO
  RL over models+tools, brittle to dynamic cost/tool shifts, no UQ/guarantee); `SkillOrchestra`
  (`arXiv:2602.19672`, Skill Handbook from <50 traces, `Competence - lambda*Cost`, beats RL up to
  +22.5% without routing collapse); `AgentRouter` (`arXiv:2609.22951`); `BAAR/BoPO`
  (`arXiv:2602.21227`); `Utility-Guided Agent Orchestration` (Mar 2026, single LLM); `CAM-DF`
  (Jul 2026); `BATS` (`arXiv:2511.17006`); `LEASH` (`arXiv:2610.22280`); `SeqRoute` (May 2026,
  Hindsight Budget Relabeling).
- **Critical theoretical rules:** (1) `arXiv:2603.14324` (*Consistent L2D with Expert-Conditional
  Advice*) + *Model-Adaptive Tool Necessity* (May 2026) prove joint `(model, tool)` scoring is
  necessary (separate routers fail Bayes-consistency); (2) *Conformity Breaks Conformal Prediction*
  (Sep 2026) + `arXiv:2609.07395` (**TC-ECE**) prove interactive steps break exchangeability — apply
  finite-sample risk guarantees strictly at the **episode/task level**, and audit step-level
  calibration via TC-ECE + policy-aware calibration (`arXiv:2610.17309`); (3) `arXiv:2604.22985`
  shows function-call logprob UQ must restrict to semantic tool/argument tokens (not JSON boilerplate);
  (4) account for KV-cache model-switch penalty (*ShadowPrefill*), tool-schema prompt bloat
  (`arXiv:2605.26165`), rolling Error Token Density (*TFAS*), Bayesian Beta-Binomial tool reliability
  (`Bayesian-Agent`, `arXiv:2606.07846`), and deployment SLA audit bias (*MARC* `arXiv:2611.20417`,
  *False Floors* `arXiv:2610.01535`).
- **Candidate Phase 2 testbeds:** `JiayuJeff/CostBench` (local simulator, atomic/composite tool
  costs + 4 dynamic failure/cost-shift events; note 6 core travel templates) paired with
  `sierra-research/tau2-bench` (deterministic DB-state enterprise domains via LiteLLM).

## 2026-11-18 (source added: StartLux-Decision paper)
Found and read the paper behind the model family used in E0 and the likely referent of the supervisor's
"startlux": arXiv 2610.17309, "StartLux-Decision: AutoThink Decision Models with Reinforcement Learning
for Calibrated Deliberative Decisions" (Zhuang, Su, Pan, Wong, Chen, Kuo; StartLux / HKU / SUSTech;
v1, 12 Oct 2026). READ via the arXiv HTML (full text), appendices skimmed. Note:
literature/notes/startlux-decision.md; INDEX row added (77 -> 78 sources).
Key facts: 0.8B-27B decision models; option-letter probability readout; Instant = bidirectional attention
in full-attention layers; AutoThink = confidence gate g=0.9 then up to 4,096 reasoning tokens, default
answer (1-alpha)p0 + alpha p1 with alpha=0.75; three-stage training; RLCD2 rewards the proper-score
improvement of the decision distribution minus a soft length penalty (termination +48 pp, traces -65% at
9B, accuracy preserved); DI 0.3 public: Instant beats comparable open-weight decision models by 7.4-16.9
points, 27B AutoThink 73.4; DecisionPivot: 27B AutoThink 86.9% pair accuracy, hosted Jev 31.0%.
MOST RELEVANT TO US: Section 5.4 "policy-induced miscalibration" - a 9B verifier's responses assigned
80-90% confidence are 92% correct individually but 78% after best-of-32 selection; thresholds certified on
individual predictions lost their error bound in 44 of 67 pairs at a 5% target; Section 5.5 "policy-aware
calibration" (quantile-stratified isotonic per route) shrinks signed confidence-accuracy gaps from
[-11.7, +20.5] to [-2.7, +2.1] pp over 184 settings. Consequence for us: our X17/X20/X22 guarantee is
already policy-level (realised loss of the chosen policy), but our individual-level ECE (0.026) is exposed
to the same selection effect and must not be presented as covering the routing decision. This belongs in
Chapter 3/5 and in the proposal defence answers.

## 2026-11-01 22:25
Window 3 closed (timer deleted). X28 did not run (GPU never free for three consecutive minutes after 19:36). Handover note HANDOVER_2026-11-01.md written.

## 2026-11-01 18:45
X31: across 10 pairs with a price gap the guaranteed threshold never violated the target (30 cells), the plain threshold did in 15 of 30 (at least one of two seeds); the guarantee costs about 8 points of saving on average at every target (5-11 at 5 points).

## 2026-11-01 17:45
X30: free-signal AUROC for 5 cheap models (Qwen3-8B 0.793, R1-0528-Qwen3-8B 0.746, Nemotron 0.786, Intern-S1-mini 0.949, R1-Distill-7B 0.885): the baseline for the second cheap model's probability features (X28). GPU still held by another user.

## 2026-11-01 17:00
thesis/README.md written (reading guide and list of what is missing). GPU still held by another user.

## 2026-11-01 16:55
W7: thesis/references.bib generated (32 arXiv entries, metadata from the arXiv API). X28 pipeline still waiting for a free GPU.

## 2026-11-01 16:35
X29: free-signal cascade (task + lengths) over 20 pairs. The cascade beats a dataset-only direct router only when the cheap model costs about 1% of the expensive one (gemini-2.5-pro: up to +32 points at 1 point); at 3-7% (gpt-5) it does not. For Qwen3-8B -> gpt-5 the probability features add +6.8 / +3.2 / -0.8 points over the free-signal cascade at 1 / 2 / 5 points. Health: GPU still held by another user, X28 pipeline waiting.

## 2026-11-01 15:00
X27: across 20 cheap / expensive pairs of LLMRouterBench (same five datasets; the light and flagship pools overlap only there) the dataset-only cost-aware router saves 40-75% at 5 points when a strong cheap model has a real price gap (gpt-5, gemini-2.5-pro as expensive), 24-27% with weak cheap models, and 0-17% when the expensive model is not much more expensive; median 20.3%. The task-type effect generalises across pairs, not across datasets.

## 2026-11-01 14:50
User gave blanket permission (careful server use). Downloaded leaderboard_score.zip (84 MB, logged). X26: on RouterEval's leaderboard correctness matrices (common models, 38 sub-benchmarks) the task-type lookup closes only 4-14% of the gap between the best single model and the oracle; the 72% of the published study is not reproduced here, and our cost-aware task-type result concerns a different setting (one cheap vs one expensive model).

## 2026-11-01 14:50
X25 step 2a: RouterEval router_dataset.zip has a different candidate-model list for every task (no model in common), so the task-type lookup versus learned router comparison cannot be done with it; leaderboard_score.zip (84 MB) might allow it but needs a separate approval from the user.

## 2026-11-01 14:40
User approved the RouterEval download (explicit question first). router_dataset.zip (267,235,441 bytes, sha256 recorded) downloaded to a new server folder, zip test passed, 12 pickles; pickles are opened only through a restricted unpickler (inspect_pickle.py). Structure of ifeval seen; cost and probabilities absent as expected.

## 2026-11-01 14:35
W6: REPORT_E2.md summary numbers aligned with the thesis (5-seed values) and a 2026-11-01 paragraph added (W2, X24, X23c).

## 2026-11-01 14:25
BARGAIN read further: the AT algorithm walks 20 percentile thresholds in descending order with an anytime-valid betting test and without-replacement adaptive sampling; the paper's headline 86% could not be derived from its Table 5a; no numeric violation rate for BARGAIN in the text read; proxy assumed negligible in cost. Our guarantee remains an application of prior art.

## 2026-11-01 14:05
X24: the benefit-regression baseline (precedent of the numerator of ranking C) without cost division saves no more than ranking by P(wrong) (32.4% vs 34.0% at 5 points); with the cost division it reaches 47.1% against 47.8% for ranking C. So the cost division is the main ingredient and the decomposition adds a modest gain at tight tolerances (+2.8 points at 1 point, +1.5 at 2, +0.7 at 5).

## 2026-11-01 13:55
W5: Bouchard read much further (Sections 4-5, appendices): depth rarely helps (supports X4), no direct-router comparison, no guarantees; its benefit-trained scores (U_H - U_L) are a precedent for the numerator of our ranking C, without cost division. Chapters 2-3 and the claims-to-avoid list updated; X24 (benefit-regression baseline) proposed.

## 2026-11-01 13:40
W4: thesis abstract written (thesis/ch00_abstract.md).

## 2026-11-01 13:30
W3: thesis/references.md generated (77 entries with read status); formal bibliography with authors and venues still to do.

## 2026-11-01 13:30
W2: reproducibility re-run of the four packaged commands gave tables identical line by line (0 differences); health check clean (no stray processes, disk 502 GB free, 44 tests pass).

## 2026-11-01 13:15
Window 3 started on the user's instruction (10-minute timer, health check each tick). W1: every result file and figure named in the thesis chapters exists.

## 2026-11-01 13:50
Thesis editing pass finished (chapters 1-5): restructured Chapter 4.9, aligned the transfer wording, corrected an overclaim in Chapter 1 (the package reproduces the main results, not every number).

## 2026-11-01 13:30
Thesis editing pass started on the user's go: Chapter 4 restructured (summary, split guarantee section, corrected Q10 wording). Context: 2026-11-01, no supervisor dataset, the user will not write to the supervisor.

## 2026-10-30 22:55
Handover note written (HANDOVER_2026-10-30.md).

## 2026-10-30 22:50
R9: tests for the transfer-informed bound and for rank_scores2; 44 tests pass.

## 2026-10-30 22:45
X23 / X23b were void because of my own bug (features of an unseen task were zeroed, so scores were constant); fixed with rank_scores2 (normalisation with the new task's own unlabelled features); X23c: transfer-informed betting gives no benefit over the plain plug-in bound in this pilot; the guarantee on a new task type needs 400+ labelled queries and saves 13-21% at 5 points.

## 2026-10-30 22:20
Thesis Chapters 2 and 5 updated with the Basu 2026 bound ablation and the transfer-informed betting idea.

## 2026-10-30 22:20
Read 2603.08907 (Basu) partially via a fetch agent: WSR betting + Learn-then-Test is the tightest non-transfer family in its ablation, so our guarantee recipe is standard; its Transfer-Informed Betting (warm start from a source domain) is a candidate for our cross-task transfer problem (X23 proposal, not run). Its claimed benefit over plain betting is unverified (a summary says TIB ties WSR + LTT on the target set).

## 2026-10-30 22:10
SUPERVISOR_QUESTIONS.md updated (draft only, not sent).

## 2026-10-30 22:05
Thesis chapters 3 and 5 and Figure 4.3 updated with the plug-in bound results (X22b, X21c); figure checked visually.

## 2026-10-30 22:10
X21c: whole selection with the plug-in bound and permuted losses: violation rates 0.0-1.3% (delta 0.1) in simulation, including sorted storage; saves 3-6 points more than the 8-bet rule in the same simulation.

## 2026-10-30 22:05
X22 / X22a / X22b: a plug-in betting bound (one predictable bet) is valid in simulation (coverage 97-100%) and, with the calibration losses permuted by a fixed seed, raises the guaranteed saving by 1.4-1.6 points with full calibration and 2-5 points at 400-800 queries (0% violations): 36.4% at 5 points with about 1,900 queries, 29.8% with 400. The first run (unpermuted, task-ordered data) showed the bound is order-sensitive: a lesson for the thesis. 41 tests pass.

## 2026-10-30 21:55
Three figures for Chapter 4 made (savings by router, price sensitivity, guarantee) and referenced; checked visually.

## 2026-10-30 21:45
Consistency check of thesis numbers against result files (substring search): all found (only section numbers 4.10, 4.11 not data). Weak check; reviewer needed.

## 2026-10-30 22:00
Thesis Chapters 1 (Introduction) and 5 (Discussion and conclusion) drafted; all five chapter drafts exist in thesis/. Next: a consistency pass over the numbers (Chapters 1-5 against the result files).

## 2026-10-30 21:55
Thesis Chapter 2 (Related work) drafted in thesis/ch02_related_work.md from the notes; positioning stated without priority claims; old duplicate INDEX row for 2609.20824 removed.

## 2026-10-30 21:50
Thesis Chapter 4 (Experiments and results) drafted in thesis/ch04_experiments.md with tables copied from result files.

## 2026-10-30 21:45
Thesis Chapter 3 (Methods) drafted in thesis/ch03_methods.md, every number referenced to a card or result file; the guarantee is described as an application of known techniques. X2 (dataset survey) marked done in AUTONOMY.md (survey of 2026-10-19).

## 2026-10-30 21:40
Read 2609.20824 (small LMs, semantic entropy) via a fetch agent: token entropy is about zero for 2-5 token answers of sub-3B models, semantic entropy routing helps accuracy but costs more tokens; 20-50 examples per cell, no reasoning models, no AUROC, no cost saving. Not in conflict with our result (reasoning model, long outputs, 13 aggregated features); mention as a limitation: our signal needs long outputs. Note and INDEX row written.

## 2026-10-30 21:35
R8: tests for the valid selection rules; 36 tests pass.

## 2026-10-30 21:30
X21 / X21b: first simulation was uninformative (the cascade beat the expensive model, so no target was near the boundary); the harder population shows violation rates of 0.0-0.7% for all three selection rules at delta 0.1 (valid, conservative), fixed-sequence saving equal to the uncorrected rule within 0.8 points, union bound 2.6-12 points lower; at n = 400 and a 1-point target no rule finds a safe cheap region in most samples.

## 2026-10-30 21:25
X20: found (via BARGAIN) that the X16 / X17 selection had no multiple-threshold correction, so the 0% violations were empirical only. A fixed-sequence version (valid without a union bound) gives exactly the same savings (6.3 / 14.8 / 34.8%), the union-bound version 4.4 / 12.0 / 30.5%. The guarantee statement must refer to the fixed-sequence rule; caveats: mild dependence through cross-fitted scores, whole-procedure coverage not simulated.

## 2026-10-30 21:20
Read BARGAIN (2509.02896) partially via a fetch agent: it already uses the Waudby-Smith and Ramdas betting test, adaptive sampling and a cheaper multiple-threshold scheme to guarantee a cascade target with probability 1 - delta. Our X16 / X17 guarantee technique is therefore prior art; remaining differences (ground-truth accuracy loss, reasoning-model cascades, cost-aware ranking, measured calibration size) are listed in notes/bargain-zeighami2025.md. Two ideas to test: adaptive sampling and a descending-threshold walk instead of the union bound over 8 bets.

## 2026-10-30 21:10
Read 2605.06350 (Bouchard) partially through a fetch agent: note written. It reports that deeper cascades rarely help (consistent with our X4). CORRECTION: my earlier snippet-based claim that its router beats cascades on four of five datasets is not in the paper; removed from the sweep note. The paper has no ranking by P(wrong) x P(right)/cost in the part read and gives no finite-sample guarantee.

## 2026-10-30 21:00
Novelty sweep 2 (snippets only, notes/novelty-sweep-2026-10-30.md): betting / Learn-then-Test guarantees for cascade thresholds already exist (BARGAIN, Conformal Cascade, 2603.08907, Calibrate-Then-Delegate), so our guarantee is an application, not a new method. 2605.06350 (Bouchard, ICML 2026) is the closest to ranking C and to the direct-vs-cascade comparison: read in full next. Six rows added to INDEX (all SNIPPET).

## 2026-10-30 20:45
X19/X19b: the headroom for beating gpt-5 is small (cheap right & gpt-5 wrong = 2.6% of queries; oracle selector 0.883 vs 0.857). The cheap model's own features do predict gpt-5 errors among cheap-right queries (AUROC 0.70 overall, 0.77 on code) but this is probably a hardness signal and X18 shows no router exceeds gpt-5; I noticed that the first X19 AUROC was confounded by 'cheap right' and ran X19b to separate it.

## 2026-10-30 20:40
X18 (accuracy-first regime): at zero accuracy loss ranking C saves 3.2%, at half a point 11.0%; a target above always-gpt-5 is never reached (fallback to gpt-5, 0% saving). Honest savings shrink strongly when accuracy is the priority.

## 2026-10-30 20:35
D1: THESIS_OUTLINE.md refreshed (later results, software contribution, evidence map chapter -> card -> result file).

## 2026-10-30 20:25
R7: direct pre-answer router (query-only features + embedding PCA) is in routerkit and reproduces X7 exactly (42.1% saving at 5 points). Cascade and direct designs are both packaged.

## 2026-10-30 20:30
Literature check: searched for the two papers marked unread in the X1 line of AUTONOMY.md (Dekoninck 2410.10347; RouterXBench / Wu 2602.11877). Both already have notes with status PARTIAL in literature/INDEX.md (notes/cascade-routing-dekoninck.md, notes/routerxbench-wu2026.md); the search results only repeated their abstracts, so nothing new was added and no status was changed. The X1 'still unread' list in AUTONOMY.md is stale for these two.

## 2026-10-30 20:25
R6: calibration-size guard added. On LLMRouterBench only 2 of 5 task types have 400+ queries (guarantee level); 3 are rough-only (60-198). 30 tests pass (run_all3.py).

## 2026-10-30 20:20
R5: generic dataset format (routerkit-pair-v1) with export/load; real-data round trip identical and Q1 reproduced; 25 tests pass. The package is ready for the supervisor dataset once its format is known.

## 2026-10-30 20:10
X4 (three-tier cascade Qwen3-8B -> DeepSeek-R1 -> gpt-5): no gain (47.9% vs 47.8% at 5 points, 26.0 vs 25.6% at 2, 17.1 vs 16.8% at 1; within seed noise). Negative result logged; the two-tier gpt-5 row reproduces Q8.

## 2026-10-30 20:10
R4: 8 edge-case tests added, 21 tests pass on the server (one test of mine had a wrong expected value, fixed as test_edge2.py, old file kept because overwriting is not allowed). FRAMEWORK_DESIGN.md now lists built versus missing. Queue 2 finished.

## 2026-10-30 20:00
R3: routerkit README written (what is verified, how to run, limits).

## 2026-10-30 19:55
R2: cascade executor written with pluggable backends and a replay test equal to the vectorised evaluation; 13 tests pass on the server. Real API / local-model backends deliberately not written (keys, calls).

## 2026-10-30 19:45
R1: routerkit.guarantee + evaluate_guaranteed reproduce the X17 full rows exactly (betting bound: 0% violations, 34.8% saving at 5 points). Server CPU only.

## 2026-10-30 19:45
P3: routerkit.ranking + evaluate_ranked reproduce Q8 exactly (ranking C: 47.8% saving at 5 points). The headline method is now in the package, verified against the original script. Server CPU only.

## 2026-10-30 18:40
User returned after 5 days (last work 2026-10-25). Supervisor dataset status unknown (expected ~28 Oct had passed). Continued routerkit: signals, LLMRouterBench adapter, TOML config, evaluate CLI; the CLI reproduces Q1 exactly (9.4 / 18.5 / 35.0%). 9 tests pass. Server CPU only, GPU held by another user.

## 2026-10-25 16:30
P1 regression passed: routerkit reproduces Q1 (V3 probability, gpt-5) exactly, 9.4 / 18.5 / 35.0% saving at 1 / 2 / 5 points. Package core is equivalent to the validated script. Server idle again (CPU only).

## 2026-10-25 16:20
User asked to start work again when the server is free (GPU held by another user, 22.6 GB; CPU free). Started the routerkit package (card P1): bounds, threshold calibration, cost-aware score, cross-fit estimator, 7 unit tests passing on the server. Next: regression test against lrb_honest2.py numbers on real data.

## 2026-10-24 21:41 (autonomy tick 28)
Simulation check (experiments/test_bounds.py): the empirical-Bernstein and betting upper bounds used for the risk-controlled thresholds cover the true mean in 99.6-100% of 300-800 trials for four loss distributions and n = 100-1,600 (nominal 90%): valid but conservative, the betting bound tighter at small n.

## 2026-10-24 21:34 (autonomy tick 27: X17 guaranteed savings table)
Guaranteed (betting bound, delta 0.1) savings in-distribution: 34.8 / 14.8 / 6.3% at 5 / 2 / 1 point targets with about 1,900 calibration queries (realised loss 2.96 / 0.76 / 0.14), 29.1 / 10.7 / 3.3% with 800, 22.3 / 6.7 / 1.1% with 400, zero violations; the plain threshold saves 49.0 / 25.6 / 17.0% but violates its target in many cases. Tight targets need much more calibration data for a guaranteed saving.

## 2026-10-24 21:20 (autonomy tick 26)
Consolidated the REPORT_E2.md summary into six numbered findings (signal, ranking, task-type effect, robustness, transfer and calibration, what is not shown) and refreshed the next steps; numbers re-checked against CARDS.md.

## 2026-10-24 21:10 (autonomy tick 25)
Wrote REPRODUCE.md (how to rerun every experiment, script-to-result table, quirks and corrections).

## 2026-10-24 21:01 (autonomy tick 24: X16 betting bound)
A betting-based (Waudby-Smith and Ramdas style) upper confidence bound on the accuracy loss gives a guaranteed threshold with fewer calibration queries than empirical Bernstein: saving 4.4 / 14.5 / 23.5 / 28.6 / 33.2 / 34.8% at 100 / 200 / 400 / 800 / 1,600 / all queries (Bernstein 0 / 0 / 8.6 / 24.0 / 32.3 / 34.5%), always with zero violations. Recommended rule: betting-bound risk control when at least about 400-800 in-distribution labelled queries exist; margin rule below that (no formal guarantee).

## 2026-10-24 20:56 (autonomy tick 23: X15 risk-controlled thresholds)
Empirical-Bernstein risk control gives a threshold whose realised loss stays below the 5-point target in every case (0 violations) but is conservative: in-distribution with all about 1,900 training queries it saves 34.0% (realised loss 2.83) versus 48.0% for the plain rule (loss 4.94, 3 of 5 seeds above 5.0) and 36.8% for the 1.5-point margin rule (loss 3.29); with 100-200 calibration queries it saves nothing, with 400 8.9%, 800 23.6%, 1,600 32.5%. Few-shot (25-200 labelled queries of a new dataset): plain violates 45-69% of the time, margin 27-31%, risk-controlled never but with zero saving. Practical recommendation in CARDS.md. This is the first 'uncertainty-calibrated' (finite-sample guarantee) component for the thesis title.

## 2026-10-24 20:31 (autonomy tick 21: X14 other partners)
With five different expensive partners the cascade C saves 47.8 / 61.7 / 78.1 / 70.1 / 58.1% at the 5-point tolerance (gpt-5, DeepSeek-R1, Gemini-2.5-Pro, Qwen3-235B-thinking, Kimi-K2) and 25.7-64.6% at 2 points; the own-probability cascade beats the dataset-only router clearly with partners of intermediate cost and at 2 points; the Kimi result is the trivial 'always cheap' case (gap equals tolerance). The finding is not specific to gpt-5.

## 2026-10-24 20:20 (autonomy tick 20: X13 hidden-state probes)
A linear probe on the cheap model's own hidden states (best: layer 18, mean of the last 256 output tokens, PCA 32) reaches AUROC 0.869 vs 0.860 for the token-probability features (V5 + probe 0.878) but gives no gain in honest saving (probe alone 8.4 / 21.9 / 48.5%, V5 + probe 16.2 / 25.4 / 48.4% vs V5 16.0 / 25.5 / 47.5% at 1 / 2 / 5 points; all paired intervals contain 0, the probe alone is worse at 1 point). Token-probability features are enough.

## 2026-10-24 19:25 (autonomy tick 14)
Read the start of 2607.09197 (diversity and robustness of routers); note and INDEX row added. Checked the light pool on the five datasets: Qwen3-8B is the best light model (0.680); wrote DOWNLOAD_REQUEST.md proposing DeepSeek-R1-0528-Qwen3-8B (MIT, 16.4 GB) as a second cheap model; nothing downloaded, waiting for the user's yes.

## 2026-10-24 19:11 (autonomy tick 13: X12 intervals)
Query-level bootstrap intervals and paired differences: cascade C 48.9% [45.0, 52.9] vs dataset-only 48.3% [44.3, 52.1] at 5 points (difference +0.7% [-3.2, 4.5]); C beats dataset-only at 1 point (+7.4% [4.4, 10.3]) and marginally at 2 points (+4.4% [0.5, 8.3]); C beats P(wrong) ranking at every tolerance (+4.1, +3.9, +15.2 points). All three decision rules met.

## 2026-10-24 18:58 (autonomy tick 12)
Drafted THESIS_OUTLINE.md and SUPERVISOR_QUESTIONS.md (text only, nothing sent). REPORT_E2.md gets the X11 safety-margin sentence.

## 2026-10-24 18:55 (autonomy tick 11: X11 safety margin)
For few-shot threshold calibration (k = 25-100 labelled queries per task type), choosing the threshold with the target minus about 1.5 points keeps the realised loss near the 5-point target (4.0-4.7 points) at the price of roughly 7-15 points of saving (ranking C, k=25: 38.9% -> 31.4%). The margin curve is noisy and non-monotone (30 draws, no CIs); the transferred threshold (k=0) misses by 2.5-3.5 points regardless. Qualitative guidance only.

## 2026-10-24 18:40 (autonomy tick 10: X5 price sensitivity)
Cheap-model price scaled 0.1x-30x: the cascade's honest saving at 5 points is 50.9 / 47.8 / 41.0 / 17.2 / 0.0%; the direct dataset-only router 49.2 / 48.0 / 45.1 / 35.2 / 6.7%. The cascade claim must be conditioned on the cheap model costing only a few percent of the expensive one; otherwise pre-answer routing is better (paying the cheap model first is the weak point). Decision rule (within 5 points up to 3x) failed at 3x.

## 2026-10-24 18:35 (autonomy tick 9: X1 reading)
Read (main parts) The Routing Plateau (2606.07587) and Lookahead Routing (2510.19506); notes added, INDEX rows added. Both support the post-answer direction (the plateau paper explicitly proposes initial-attempt confidence as the next input; it does not test it); Lookahead predicts response features while we observe the cheap model's real token probabilities. No change to the results; a sharper positioning: query-only routers plateau, our post-answer own-probability signal gives within-task savings (X9) while the pooled headline is a task-type effect (X8).

## 2026-10-24 18:20 (autonomy tick 8: X9, complementing X8)
Inside LiveCodeBench and MMLU-Pro (analysed alone, honest protocol) the cost-aware own-probability ranking saves 51.0% and 54.3% at the 5-point tolerance (random escalation 23.2% and 26.2%) and 27.9% / 18.2% at 2 points (random 7.3% / 8.1%); GPQA (198 queries) does not beat random. So the query-level signal has real within-task value; the pooled five-dataset headline is a task-type effect (X8) because choosing task types already captures the saving at 5 points. Both statements are recorded in CARDS.md.

## 2026-10-24 18:17 (autonomy tick 7: X8, the headline is a task-type effect; CORRECTION of emphasis)
A pre-answer cost-aware router that sees only the dataset identity realises 9.3 / 21.8 / 47.9% saving at 1 / 2 / 5 points (accuracy loss 0.90 / 2.03 / 4.88), the same as the cascade with own token probabilities (16.8 / 25.6 / 47.8%); with prompt length 48.5%; adding the query embedding hurts (42.1%). The own-probability signal therefore adds value only at tight tolerances (+7.5 points of saving at 1 pt, +3.8 at 2 pts) and at the extremes of the budget curve, not at the 5-point headline. Earlier statements in this log and in PROJECT_STATUS that present the own-confidence signal as the driver of the 47.8% result are corrected here: the driver is cost-aware task-type routing. The signal itself is real (AUROC 0.73-0.94 within datasets, calibrated). REPORT_E2.md updated accordingly.

## 2026-10-24 18:10 (autonomy tick 7: X7, an important qualification)
A pre-answer cost-aware router (no cheap model run, no token probabilities) realises 10.2 / 18.5 / 42.1% saving at 1 / 2 / 5 points vs 16.8 / 25.6 / 47.8% for the cascade ranking C: 88% of the headline at the 5-point tolerance. So the cost-aware ranking with dataset-level information explains most of the gain; the own-probability signal adds about 0.4-1.0 accuracy points at equal budget and about 6 points of saving at 5 points. X8 will isolate dataset identity.

## 2026-10-24 17:58 (autonomy tick 6)
Wrote REPORT_E2.md (English working report: setup, results table with sources, the Q9 limitation, what is and is not shown, all caveats, next steps). Queue items Q1-Q10 finished.

## 2026-10-24 17:52 (autonomy tick 5: Q10 few-shot recalibration)
With k labelled queries of the new dataset the threshold is re-chosen: from k = 25 the pooled realised loss at the 5-point tolerance is 5.6-6.1 points (target 5) with 38-42% saving (ranking C) vs 8.5 points when the threshold is transferred; the 2-point tolerance is missed by 0.8-2.1 points for every k. So about 25 labelled outcomes per task type, plus a safety margin of about 1 point, restore the target approximately. Implication for the supervisor's dataset: ask for per-model outcomes on a few dozen queries per task type.

## 2026-10-24 17:42 (autonomy tick 4: Q9, an important limitation)
Leave-one-dataset-out: thresholds chosen on four datasets do not keep the accuracy target on the fifth (pooled realised loss 6.3 / 8.5 points for targets 2 / 5; livecodebench 14-18 points; mmlupro escalates everything). Transfers only on aime. The cost-aware ranking is not calibrated across task types. The Q8 headline (47.8% at 5 points) holds in-distribution only, with labelled outcomes from the same task mix available to set the threshold. Q10 queued: how many labelled queries from a new dataset recalibrate the threshold.

## 2026-10-24 17:35 (autonomy tick 3: Q8, headline result)
Honest protocol with the cost-aware ranking C (P(cheap wrong) x P(gpt-5 right | cheap wrong) / predicted gpt-5 cost): realised cost saving 16.8 / 25.6 / 47.8% at 1 / 2 / 5 points of accuracy loss (5 seeds, sd 0.8-1.6), versus P(wrong) ranking 11.7 / 20.2 / 34.0%, B 13.7 / 23.6 / 45.0%, random escalation 2.2 / 7.9 / 24.8%. Held-out accuracy loss about equals the tolerance. This is the strongest result so far. Remaining gap to the perfect-knowledge bound (about 80-89%) is large.

## 2026-10-24 17:32 (autonomy tick 3: Q7 cost-aware ranking)
Ranking escalations by P(cheap wrong) divided by predicted gpt-5 cost (and optionally times P(gpt-5 right | cheap wrong)) lifts accuracy at the same budget by +3.8 / +4.3 / +4.1 points at 20 / 35 / 50% of the always-gpt-5 cost (0.710 -> 0.748, 0.731 -> 0.774, 0.757 -> 0.798), whereas the P(wrong) ranking was no better than random escalation there. The mean accuracy over the 10-100% grid rises from 0.778 to 0.803-0.805 (random 0.772, bound 0.872). Part of the gain is dataset-level cost heterogeneity. 9 gpt-5 records have cost 0 (failed calls). Next Q8: honest tolerance protocol with the cost-aware rankings.

## 2026-10-24 17:30 (autonomy tick 3: Q5 curves)
Accuracy-cost curves (runs_lrb/curves_20261024_172645.png/.csv): the own-probability signal beats random escalation only near the top of the curve (75% budget: 0.829 vs 0.804); at 10-50% budgets it is no better than random escalation despite AUROC 0.86. Hypothesis: escalation cost is heterogeneous (hard/long queries are also expensive for gpt-5), so ranking by P(wrong) alone is wrong at a fixed budget; a cost-aware ranking (P(wrong) times P(expensive right) per predicted expensive cost) should help. Queue item Q7 added.

## 2026-10-24 17:25 (autonomy tick 2: Q4)
Query embedding (PCA32) alone: AUROC 0.682, saving 5.5 / 20.3% at 2 / 5 points (dataset prior 6.0 / 10.1%); adding it to V5 changes nothing (20.2 / 33.8% -> 18.6 / 34.0%). Pre-answer text is redundant once the model's own token probabilities are known; but as a stand-alone pre-answer signal it already reaches 20% at 5 points. Follow-up idea: direct routing (no cheap model run) with this signal.

## 2026-10-24 17:22 (autonomy tick 2: Q2 + Q3)
Calibration: raw logistic is already calibrated on held-out queries (ECE10 0.026); Platt no change; isotonic lowers ECE10 to 0.012 but not the savings (18.9 / 31.9% vs 20.2 / 33.8%), so plain logistic stays the default. Ablations: the full 13-feature set is needed (best compact group 0.806 AUROC vs 0.851); entropy-only 0.729, margin-only 0.710, log-prob-only 0.772; GBM +0.009 AUROC. A binary 'hit the 16k cap' flag alone saves 25.6% at 2 points (vs 18.7-20.2% for the full logistic) and 29.4% at 5 points (vs 35.1%): a trivial length-cap rule is competitive at tight tolerance. Details in experiments/CARDS.md.

## 2026-10-24 17:15 (autonomy tick 1: Q1 honest operating point)
Threshold chosen on training data only, 5 seeds, realised on held-out queries (runs_lrb/honest_20261024_170757.md). gpt-5 pair: probability features realise 9.4 / 18.5 / 35.0% cost saving at 1 / 2 / 5 points (CI at 5 points [32.2, 38.9]) vs length 1.6 / 6.5 / 22.7% and the dataset prior 6.0 / 6.0 / 10.1%; realised accuracy loss about equals the tolerance. The earlier in-sample numbers (10.3 / 20.1 / 35.1) were therefore not inflated. Per-dataset AUROC shows the probability signal helps most on mmlupro (0.785 vs length 0.681), gpqa and livemathbench; length is already strong on code (0.94) and AIME (0.89). With gpt-5-chat and gemini-2.5-flash the cheap model alone is within about 2 points, all signals tie and the answer is 'use the cheap model'. Novelty sweep note added (snippets only). Bug note: first Q1 script crashed (6 vs 8 column unpack), fixed in lrb_honest2.py.

## 2026-10-24 (own token-probability signal: first positive result for the calibrated-confidence direction)
Qwen3-8B (downloaded to models/Qwen3-8B on AutoDL, 16.4 GB, 19m43s, 13.8 MB/s with 5 parallel files and the Xet channel disabled) re-read its own 2,435 benchmark outputs teacher-forced (runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl; 2,925 s, 4090, cap 16,384 tokens, 0 errors; caveat: default chat template, not the exact sampling-time probabilities; long thinking traces truncated, flagged). Features: mean/min/p05 token log-prob, share of tokens with p<0.5, mean entropy, mean top1-top2 margin, whole output and last 256 tokens. Cascade analysis (cross-fitted 5 folds, logistic regression within-dataset z-scored; runs_lrb/cascade3_Qwen3-8B_to_*_20261024_162950.md).
Qwen3-8B -> gpt-5 (cheap wrong 32.0%): AUROC dataset prior 0.520, length 0.789 [0.769, 0.808], token-probability features 0.851 [0.834, 0.867], all combined 0.859 [0.843, 0.873]; ECE10 0.035 (probability features), 0.025 (all); Brier 0.168 (length) -> 0.140. Cost saving with accuracy within 1 / 2 / 5 points of always-gpt-5: prior 6.8 / 9.6 / 16.0%, length 1.0 / 6.7 / 22.5%, probability features 10.3 [6.3, 18.4] / 20.1 / 35.1%, all 11.3 [8.1, 19.3] / 20.8 / 33.6%. Accuracy at 75% of always-gpt-5 cost: 0.828 (probability) vs 0.802 (length), 0.775 (prior). The perfect-knowledge bound is about 80 / 83 / 89%, so the signal realises roughly a quarter to a third of it.
Pairs with a nearly-as-good cheap model (gpt-5-chat 0.700, gemini-2.5-flash 0.693 vs cheap 0.680): the savings column is dominated by 'just use the cheap model' (76-83% at 2 points) and the signals are indistinguishable there (CIs overlap); but accuracy at the expensive model's cost rises to 0.722 (chat) and 0.723 (flash) vs 0.700 / 0.693 for always-expensive, i.e. the cascade can beat the expensive model's accuracy at no higher cost.
Caveats: one split seed; 5 datasets; one cheap model with long reasoning traces; costs are benchmark hosted prices, not our GPU cost; pooled AUROC (per-dataset AUROC not yet checked); logistic regression on 13+ correlated features (cross-fitted but not regularisation-tuned); labels = benchmark scores (execution/judge based).
Next: per-dataset AUROC and isotonic / temperature recalibration; multiple seeds; full accuracy-cost curves (plot); a second cheap model (needs a download); compare with a query-only signal (Decider/StartLux or embeddings) and combine.

## 2026-10-24 (embedding kNN, GPU + CPU on AutoDL)
GPU was free again. Qwen3-Embedding-0.6B (downloaded to models/ on the server, 1.19 GB, Xet channel disabled because the mirror returned 401) embedded all 76,703 query prompts in 292 s with the resumable script (runs/lrb/emb_qwen3_0.6b_20261024_142750.npy; the earlier unexplained silent death of the first run did not recur). Embedding kNN baselines: runs_lrb/baselines_L_emb_20261024_143315.md and baselines_P_emb_20261024_143315.md.
- Setting L (20 light models): embedding kNN 0.7127 vs TF-IDF kNN 0.7083, best single 0.7101, dataset lookup 0.7375. kNN minus best single +0.26 points (CI [-0.43, +0.93], no gain); kNN minus lookup -2.48 points [-3.10, -1.84].
- Setting P (Qwen3-8B vs gpt-5): kNN max saving within 1 point 6.9% [3.4, 9.4], within 2 points 12.0%; lookup 9.1% and 9.1%; neither beats always-gpt-5 at equal cost.
Reading: better text embeddings help a little but query-text similarity still adds nothing beyond knowing the task type; consistent with the 'routing gap is task type' paper. Not tested: embeddings of other models, fine-tuned routers, k other than 20, learned (not kNN) predictors on top of embeddings.

## 2026-10-22 (cascade on more pairs + CORRECTION of the oracle row)
Pairs Qwen3-8B -> gemini-2.5-flash, deepseek-v3-0324, gpt-5-chat (runs_lrb/cascade_Qwen3-8B_to_*_20261022_160651.md) and a proper perfect-knowledge bound (runs_lrb/oracle_bound_20261022_b.md).
CORRECTION: the 'oracle cascade' row of the first cascade table (31.9% saving) evaluated only two points (escalate every cheap-wrong query, or none) and is NOT an upper bound. The proper bound (escalate only queries where the cheap answer is wrong and the expensive one is right, cheapest first, until accuracy is within the tolerance): vs gpt-5 +80.1% saving within 1 point, +83.0% within 2, +89.1% within 5; vs gpt-5-chat +75.7%; vs gemini-2.5-flash +83.0% (the cheap model alone is within 1.3 points); vs deepseek-v3-0324 -10.9% (that 'expensive' model is billed cheaper than Qwen3-8B with long thinking traces, so no cascade can save).
Accuracy gap between the models decides everything: gpt-5 0.857 vs cheap 0.680 -> length-signal cascade saves only 1-7% (random 2-8%); gpt-5-chat 0.705 -> 58% within 1 pt (dataset-only prior already 57% [-7, 68]; length+dataset CI [44, 76]); gemini-flash 0.693 -> 81-83%, mostly because the cheap model alone is nearly enough (random escalation already 62%). Length signal AUROC 0.79 in every pair, ECE about 0.04. Best accuracy at cost <= always-expensive: flash 0.710 vs 0.693 always-flash; gpt-5-chat 0.713 vs 0.705.
Lessons: (1) the headroom between a perfect cascade (about 80%) and a weak signal (1-7% for gpt-5) is large, which is where a stronger calibrated signal could matter; (2) 'saving within a tolerance' is unstable when the cheap model is nearly as good (wide CIs): report full accuracy-cost curves; (3) always check that the 'expensive' model is actually more expensive per query.

## 2026-10-22 (cascade with a free post-answer signal, AutoDL CPU)
Qwen3-8B first, escalate to gpt-5, 2,435 queries / 5 datasets, cross-fitted 5 folds (runs_lrb/cascade_20261022_160520.md). Signal = length of the cheap model's answer (completion tokens), no logprobs exist in the benchmark.
- The cheap answer is wrong in 32.0% of queries. Estimated P(wrong): dataset only AUROC 0.520 (no information beyond the prior), length only 0.789 [0.770, 0.809], dataset + length 0.791; ECE10 0.039-0.044, Brier 0.168 vs 0.217 for the dataset prior. So length is a genuine, reasonably calibrated signal.
- But it does not turn into savings: with accuracy kept within 1 point of always-gpt-5 the cascade saves only 1.0-1.4% of cost (CI includes 0), within 2 points 6.7-7.0%; random escalation gives 2.2% and 7.9%, the dataset prior 6.8% and 9.6%. The oracle cascade (escalate exactly when the cheap answer is wrong) would save 31.9%.
- Reading: gpt-5 is far more accurate (0.857 vs 0.680), so a router must catch almost every cheap error to stay within 1 point; AUROC 0.79 is not enough. A good AUROC or calibration alone does not give savings (consistent with the Confidence Tokens finding that calibration does not guarantee better routing).
Caveats: single split seed, 5 datasets, simple logistic model on two length features, one pair, cost = benchmark billed cost, 'wrong' = score < 0.5.
Next ideas: pairs with a smaller accuracy gap (e.g. Qwen3-8B vs gemini-2.5-flash), report full accuracy-cost curves, stronger signals (Decider/StartLux probabilities, hidden-state probes) once a GPU is free.

## 2026-10-22 (first baselines, run on the AutoDL server, CPU only)
Alignment by `index` verified for all 30 dataset/splits (agreement 1.0000, unique per model; text cross-check 25,703 rows, 0 mismatches), so the earlier text-based dedupe is superseded. Baselines (cross-fitted 5 folds, k=20 TF-IDF kNN; runs_lrb/baselines_L_20261022_134757.md, baselines_P_20261022_134757.md).
- Setting L (20 light models, 14,040 queries, 18 dataset/splits, accuracy first): random 0.539, best single 0.710, dataset lookup 0.7375 (+2.7 points over best single, 95% CI [2.1, 3.4]; recovers 13% of the oracle gap), TF-IDF kNN 0.708 (no gain, CI includes 0), oracle 0.918. A router must beat the dataset lookup, not only best single.
- Setting P (Qwen3-8B vs gpt-5, 2,435 queries, 5 datasets, one model per query chosen from the query only): always-expensive accuracy 0.857, always-cheap 0.680 at about 3% of the cost per query. Neither lookup nor kNN beats always-expensive at equal cost. Max cost saving with accuracy within 1 point of always-expensive: lookup 9.1% [6.3, 11.2], kNN 4.7% [1.6, 7.2]; the pre-answer oracle saves 62.6% (it knows the outcomes, so it is an upper bound, not a target). Note the definition differs from the earlier 29% figure, which was a cheap-first cascade that pays for both models on failures.
Caveats: kNN uses plain TF-IDF (weak text representation; not a verdict on semantic embeddings); dataset lookup uses the dataset id as a free feature; single split seed; P covers only 5 datasets; the benchmark has one run per model so no noise floor.

## 2026-10-22 (gate papers read)
Read the three gate papers (full text for 2607.24801; main body of 2608.23023 and 2608.08265, appendices not read). Findings: GEPA evidence is indirect (different task, tiny budget), so GEPA stays a pilot, not dismissed; a task-type lookup baseline is mandatory; the oracle gap must be reported as a ladder (oracle / pre-answer signal / learned router) with held-out, selection-valid inference, and our +3.3 point gains are near the run-to-run noise floor. Notes added, INDEX updated.

## 2026-10-19 (LLMRouterBench downloaded and measured)
Hash-verified download, safe extraction, compact table, headroom per dataset and for cheap-vs-expensive pairs. Many-model oracle gap about +0.19; ideal cheap-first router vs gpt-5: +3.3 points and 29% cost saving. Details in notes/datasets-survey.md and runs_lrb/.

## 2026-10-19 (dataset survey)
Surveyed ready-made routing datasets from primary sources (HF API metadata, dataset cards, GitHub READMEs; nothing downloaded): LLMRouterBench (MIT, 1.28 GB, 33 models, raw outputs + tokens + cost), SPROUT, RouterBench, RouterEval, EmbedLLM, Lurume response bank, RouterArena, xRouteBench. Details and assessment in notes/datasets-survey.md. Key consequence: routing headroom (oracle minus best single) can be computed from LLMRouterBench directly, so our own pool run (E1) may be unnecessary. Vast.ai 2x3060 instance: connected once read-only (GPUs idle, 16 GB disk, Python 3.12.3); user said stop; nothing installed there.

## 2026-10-15 14:50 (morning check)
Overnight chain finished 01:33 server time without errors. Strands Decider: acc 0.779, ECE10 0.063, AUROC 0.877; StartLux: acc 0.848, ECE10 0.067, AUROC 0.874 (details in experiments/CARDS.md, files in runs_e0/). Nothing of ours is running on the server; the GPU load seen at 14:49 (12.7 GB, 84%) belongs to someone else. Next: cheap local analyses (order averaging, cross-validated post-hoc calibration), read the three gate papers.

## 2026-10-15 (night: server setup and unattended E0)
- Server: AutoDL shared root machine (RTX 4090 D 24 GB). Work folder /root/autodl-tmp/turgutino/projects/course-project. User rule: NO deletions/overwrites on the server (see memory). Only create-only commands were used.
- StartLux-Decision-v1-2B found locally at /root/autodl-tmp/huggingface/StartLux-Decision-2B (4.3 GB, CC BY-NC 4.0, TypeSafe /v1/systemone format, README claims 196/231 JevBench public; vendor number, not verified). The supervisor's "startlux" is probably this model family (inference from the cache name; unconfirmed).
- envs/decider (Python 3.13, torch 2.14.1+cu126, transformers 5.19, strands-decider) built OK; causal-conv1d compiled with the CUDA 12.4 toolkit in /usr/local/cuda. StartLux's own check said "fast kernels NOT active": false negative caused by transformers 5.19 having no is_fast_path_available flag (StartLux was tested with transformers 5.8.1). Second venv envs/startlux (transformers 5.8.1) being built.
- Side effect to report: a BOM bug in my first launch created /root/logs/ (one 52-byte log) outside the project folder; not deleted.
- Unattended chain server/overnight_e0_v2.sh started 01:18 (server clock, CST): waits for setups, then per model pilot -> gate -> full -> gate -> reversed options -> analyze. Status: runs/e0/STATUS_20261015_011814.txt. Results: runs/e0/<model>_report_*.md.

## 2026-10-14 (evening: prior-art check per pipeline step, user request)
Web searches per step (Decider confidence, calibration, GEPA, router baselines); results in notes/step-by-step-prior-art.md (snippets only, not read). Key warnings: GEPA was best for no model in a small-model query-routing study (2607.24801); kNN/simple baselines often beat learned routers; calibration does not guarantee better routing; Decider's ranking is AWS-reported and contested by blogs. E0 setup done (env_decider, external/jevbench, experiments/e0_decider_calibration.py); model download (~4.5 GB) awaits user approval.

## 2026-10-14 17:18-17:40 (unattended research block, 40-minute timer set by the user)
Timer file: .timer_start / .timer_deadline (deadline 17:58). Work done: downloaded and read (full text or stated portions) 30+ additional sources; see INDEX for exact statuses. New notes: routerxbench-wu2026, routellm, frugalgpt, hybrid-llm, automix, early-abstention-cascades, confidence-driven-router, generalized-correctness-models, calibration-cascading-cleaning, confidence-routing-audit, orchestration-gepa-controlled, gepa-confidence-adapter, calibration-metrics-guidance, conformal-llm-routing-acl-srw, dars-supervision, margin-sampling-ramirez, jev-crash-narratives-audit, vllm-semantic-router, routerbench, unsolvability-ceiling, routing-collapse, routerarena, llmrouterbench, prefill-activations-router, llmrouter-lib, aws-builder-decider-routing-benchmark, practical-feasibility. Updated: decider (README, results, JevBench, history, schema/evaluate source, preregistration, JevBench tasks), gepa (adapter contract), cascade-routing (experiments are simulated-noise on RouterBench), conformal-cascade (appendix cost accounting).
Corrections made during this block: JevBench ECE is standard top-label ECE on max(probs) (my code-based worry about Decider's internal normalized-confidence ECE is only a partial concern); Dekoninck's RouterBench gains come from simulated noisy estimators.
Late additions (17:40-17:46): Routing Plateau, RPT (GEPA + calibration precedent), UCCI repo/replication, GCM results, RouterXBench analysis, FrugalGPT and CP-Router results text, TypeSafe confidence docs, AWS Decider serving post. Report: REPORT_2026-10-14.md (includes a draft supervisor message). Block closed at about 17:48 of the 17:58 deadline after the last substantive sources were processed.
Side effect to report: a stray 14-byte file C:\Program Files\Git\tmp_jb.py (content "404: Not Found") was created by one of my curl commands writing to /tmp_jb.py; my attempt to delete it was blocked by the safety check, so it is still there and can be removed by the user.

## 2026-10-14 (fourth block: evaluation/label papers and Decider docs)
- Read Decider evaluation/results.md (lines 1-530) and docs/architecture.md (routing convention): calibration done per primitive on short classification; authors say the bands hold ONLY on short classification and that no single temperature serves both short classification and long documents; noul ECE 0.162, choice 0.040. Strong support for our calibration-transfer question. Added to notes/decider.md.
- Read Unsolvability Ceiling (label artifacts, majority-class collapse), Routing Collapse (RouterBench is 94.9% near-ties), RouterArena (metrics: optimality ratios, robustness, latency, empirical difficulty), LLMRouterBench (many routers do not beat Best Single; model-recall failures), Prefill-Activations router (hidden-state correctness probe, calibration suite).
- Found wrong arXiv id: 2505.14524 is "Guarded Query Routing" (not Firewall Routing). Firewall Routing is EMNLP 2025 main.331; arXiv id unconfirmed. Wu et al. 2026 still not located.
- Still unread: Decider docs/inference.md and evaluation/jevbench.md (calibration section), GEPA sections 5+, appendices, Wu 2026, Firewall Routing, Hybrid LLM / RouteLLM / FrugalGPT originals, AutoMix.

## 2026-10-14 (third block: deep reading)
- Method change: download PDFs/READMEs directly with curl (arxiv.org/pdf/<id>, raw.githubusercontent.com) and extract text with PyMuPDF (fitz) in the scratchpad; this works and avoids the lossy summary tool.
- Read in full text: UCCI (all), Conformal Cascade (main body), RouteNLP (main body), RACER (main body), CAUC (method+Table 1), CP-Router (sections 1-4.1), GEPA (sections 1-4), Dekoninck (sections 1-3), Chuang 2025b (sections 1-3.2), Self-REF (sections 1-4.1), survey (sections 1-7 partly, 9-11), Decider README (full), LLMRouter README + paper (to main results).
- Corrections of my earlier summary-tool notes: UCCI's ECE 0.12->0.03 is measured on the calibration set (in-sample); CAUC cost = parameter count, gains over cascade baselines small; RouteNLP baselines were adapted to 4 tiers by the authors and calibration is reported as coverage violation not ECE.
- New insight: LLMRouter already provides a plugin framework and a routing data format; extend it instead of rebuilding.
- Still unread: appendices of most papers; GEPA sections 5+ and appendices; Decider docs/ and evaluation/; Wu 2026 metrics paper (arXiv id unknown); Lai & Ye routing collapse; Firewall Routing; RouterArena and LLMRouterBench papers; JevBench.

## 2026-10-14 (second session block)
- Read survey (Moslem & Kelleher, TMLR 2026) from extracted PDF text, sections 1-7 partly and 9-11; note written.
- Read RACER method (partial). Read Decider HF model card via summary. Read GEPA abstract only.
- Correction: earlier claim "Decider calibration not measured by anyone" was wrong. AWS reports Brier/ECE on JevBench; remaining question is transfer to routing targets. Fixed in RESEARCH.md and IDEAS.md.
- Tool limits met: arxiv.org and github.com fetches sometimes fail ("unable to verify domain"); PDFs come back binary but are saved locally, then text can be extracted with PyMuPDF (fitz works on this machine).
- Next: GEPA full paper, Conformal Cascade (2607.25018), CP-Router full text, Decider GitHub README, Chuang 2025b, Wu 2026 metrics paper, Cascade Routing (Dekoninck).

## 2026-10-14
- Web search over routing, calibration, frameworks, GEPA. Results summarized in ../RESEARCH.md.
- Read UCCI and CAUC through a page-summary tool, RouteNLP through extracted PDF text (partial). Notes in notes/.
- Created this literature folder (INDEX, TEMPLATE, IDEAS, LOG).
- Supervisor confirmed: focus on performance first (final task accuracy), cost later; official title "Research on Cost-Aware & Uncertainty-Calibrated LLM Router".
- Supervisor dataset expected in about 20 days (around 2026-10-28).
- Still unconfirmed with supervisor: does "startlux" mean Strands; dataset format; deadline and deliverable.
