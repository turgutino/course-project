# Novelty sweep 2, 2026-10-30 (web search snippets only; NOT read)

Read status: SNIPPET for every item below (search-engine summaries of the abstracts; a summary tool can be wrong). Do not cite before reading the paper. Three queries: (1) finite-sample guarantees / betting bounds for cascade thresholds; (2) expected-benefit-per-cost ranking for escalation; (3) task-type / dataset-identity confound in router evaluation.

## 1. Guarantees for cascade thresholds
- 2509.02896 "Cut Costs, Not Accuracy: LLM-Powered Data Processing with Guarantees" (BARGAIN): picks a cascade threshold that keeps answer quality with a statistical guarantee at low cost; reports that a naive sampling baseline misses its target often at small samples (the same failure we measured for plain thresholds in X17).
- 2607.25018 Conformal Cascade (already read; distribution-free accuracy guarantee with a per-tier union bound).
- 2604.14251 Calibrate-Then-Delegate: Learn-then-Test fixed-sequence testing for the escalation threshold; the bound is on the delegated fraction, not on the accuracy loss.
- 2512.20012 telecom edge-cloud-expert cascades: multiple hypothesis testing for thresholds with finite-sample bounds on misalignment risk.
- 2603.08907 (selective prediction / caching): compares nine finite-sample bound families, including betting confidence sequences (Waudby-Smith and Ramdas) with Learn-then-Test, and a transfer-informed warm start for the betting wealth. Adjacent to our X16 / X17.
IMPLICATION: using a betting bound with a union bound over bets for the cascade accuracy-loss threshold is NOT new as a technique; the contribution can only be the application and the measured calibration-size requirement (about 400-800 queries) on LLMRouterBench. Do not claim a new guarantee method.

## 2. Ranking by expected benefit per cost
- 2605.06350 Bouchard, "Is Escalation Worth It? On the Depth of LLM Cascades": READ PARTIALLY on 2026-10-30, see notes/bouchard-escalation-depth-2026.md. Threshold cascades with first-order conditions; the escalation rule is a score threshold, not our P(wrong) x P(expensive right | wrong) / cost ranking; main finding: a third model rarely helps. CORRECTION: the earlier snippet claim that a direct router beats the best cascade on four of five datasets is NOT in the paper text read (removed).
- 2410.10347 Dekoninck (already read, partial): q - lambda c routing and cascades; a decision-theoretic view of the same idea.
- No source found using exactly P(expensive right | cheap wrong) / cost (absence of evidence from a shallow search).

## 3. Task-type confound in router evaluation
- 2601.07206 LLMRouterBench (already in INDEX): many routers perform alike; several fail to beat a simple fixed-model baseline; routers do not reliably cut cost without losing performance relative to the best single model.
- 2504.07113 (DSC benchmark): preference-based routers make category-driven choices, e.g. send all coding and math queries to the strongest model; subsets built to test this.
- NeurIPS 2025 "Who Routes the Router: Rethinking the Evaluation of LLM Routing Systems": limited task diversity, imbalanced model pools, oversimplified metrics.
- 2602.11877 RouterXBench (read partially): router ability, scenario alignment, cross-domain robustness.
- No source found that compares a learned router with a dataset-identity-only cost-aware baseline (our X8). Task-type effects are a known theme (see also notes/task-type-routing-gap.md), our contribution would be the quantification on this benchmark under the honest protocol.

## Consequences for the plan
1. Soften the guarantee claim (technique known) and cite BARGAIN, Conformal Cascade, 2603.08907, Calibrate-Then-Delegate.
2. 2605.06350 read partially (note written): supports our X4 negative result; the rest of the paper (Sections 4-5, appendices) still unread.
3. Keep the avoid-list: no 'first' or 'new' claims; the shallow sweeps still prove nothing about novelty.
