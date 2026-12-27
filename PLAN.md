# Course Project: LLM Routing System

Official title (from supervisor, 2026-10-14): "Research on Cost-Aware & Uncertainty-Calibrated LLM Router"
- Cost-aware: cost is part of the project, handled after performance (stage 6 is not optional extra).
- Uncertainty-calibrated: router confidence should match the real chance of being correct (metrics: ECE, reliability diagram).

## Confirmed by supervisor (Prof. Ruirui Li)
- Build a new routing system (based on ParamAgent only loosely, "totally different").
- Focus on performance first; cost is a later, harder stage.
- "Performance" = final task accuracy of the routed system.
- Supervisor is preparing the dataset (about 20 days from 2026-10-08).
- Suggested tools: GEPA, and probably Strands ("startlux" in chat, not yet confirmed).
- The framework should look like a real industry framework.

## Not yet confirmed (assumptions)
- Router chooses between several LLMs per task. Candidate models are not fixed.
- Dataset format, probably task plus each model's outcome. Unknown.
- Strands Decider 2B (released 2026-10-01, open source) as a router candidate.
- Deadline and deliverable form (code, report, presentation).

## Goal
Given a task, pick the model that gives the best final result. Compare against:
- best single model
- random choice
- oracle router (always picks the best model per task)

## Stages
1. Framework skeleton: Python package, common model interface, config files, logging.
2. Evaluation code: accuracy of routed system vs the baselines above.
3. Baseline routers: rule-based, simple classifier.
4. Candidate routers: Strands Decider 2B, then GEPA-optimized prompts.
5. Plug in the supervisor's dataset and rerun everything.
6. Later, if time allows: cost as an objective (including router's own cost).

## Open questions for supervisor
- Dataset format and which models it covers.
- Whether "startlux" means Strands.
- Deadline and deliverable.
