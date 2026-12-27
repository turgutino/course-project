# AutoMix: Automatically Mixing Language Models (arXiv 2310.12963v5, NeurIPS 2024)

Authors: Pranjal Aggarwal*, Aman Madaan* et al. (CMU, Google, IIT Delhi). Code: github.com/automix-llm/automix
Read status: PARTIAL: lines 1-330 of ~29 pages (abstract, intro, background, formulation, method, start of experiments). NOT read: results, ablations, appendices (POMDP details).
Date read: 2026-10-14
Link: https://arxiv.org/abs/2310.12963

## Method (verified)
Three steps with black-box APIs only: (1) the small LM answers; (2) the SAME small LM self-verifies the answer by few-shot prompt (4-shot, framed as entailment of the answer against the given context); verification probability v = fraction of k verifier samples at high temperature that say "correct"; (3) a router decides to accept or escalate. Routers: simple threshold on v, or a POMDP router (states = <current model, performance of each LM>; observations = noisy verifier outputs; reward R = performance - lambda*cost; observation model by Gaussian-kernel density estimate on a train set; AdaOps particle-filter solver; learns from as few as 50 examples). The router can decline to escalate "unsolvable" queries (to save cost).
Tasks: context-grounded reasoning/QA and dialogue (five datasets, five models); needs a context to verify against.
Metric: Incremental Benefit per Cost (IBC): slope of a method relative to the small-large line.
Claim in abstract: reduces computational cost by over 50% at comparable performance (numbers not read).

## Notes for us
- Treats verifier confidence as a NOISY observation and learns the mapping to a decision from a small amount of data, i.e., it implicitly recalibrates the verifier. Conceptually related to our recalibration of Decider's confidence.
- Self-verification is context-grounded; the survey notes verbalized confidence is weak elsewhere (Chuang 2025b).
- Handles "unsolvable" queries explicitly, relevant to the abstention discussion (see Unsolvability Ceiling for caveats about label artifacts).
