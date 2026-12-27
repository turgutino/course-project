# Novelty sweep, 2026-10-24 (web search snippets only; NOT read)

Read status: SNIPPET for every item below (search-engine summaries). Do not cite before reading.

Query: calibrated confidence cascade, small model token probabilities, escalate to large model.
- 2609.20824 "Do small language models know what they don't know?": reports that token-level entropy is near zero for both correct and wrong answers of small models (entropy thresholds cannot separate them); proposes top-2 probability gap and semantic entropy. Relevance: our own-probability features worked for Qwen3-8B (AUROC 0.85); check which features carry the signal (queue Q3) and whether entropy alone is weak, as this paper says.
- 2601.07965 "Calibration, Cascading, and Cleaning" (already in INDEX): calibrated confidence advantage as routing signal.
- 2501.09345 "Rational Tuning of LLM Cascades via Probabilistic Modeling": decision-theoretic threshold tuning for cascades (abstract level only).
- Conformal Cascade 2607.25018 and UCCI 2605.18796 (already read). A related paper (Llama 3.1 8B -> 405B) uses a calibrated logistic-regression confidence from next-token probabilities and a verification token "Y" probability; ids/titles not captured.
Query: do not escalate unsolvable queries.
- 2502.09054 "Cost-Saving LLM Cascades with Early Abstention" (already in INDEX): early abstention lowers cascade loss on average 2.2%; no source found quantifying the cost wasted when both tiers fail on unsolvable queries (possible gap for queue X3).
- CascadeDebate (ACL 2026 industry track, aclanthology 2026.acl-industry.93): multi-agent deliberation at each escalation boundary to avoid premature escalation on ambiguous queries.
- 2609.07395 "Uncertainty Quantification for LLM Agents: a taxonomy, an evaluation protocol, and an empirical study" (2026): background.
Query: routing plateau and post-answer signals.
- 2606.07587 "The Routing Plateau" (Lu et al.): 21 routers, top-15 within 0.23 pp on RouterBench; kNN in the top 2 (already in INDEX as routing-plateau note).
- 2510.19506 "Lookahead Routing for LLMs": argues input-only routing overlooks information in potential outputs. Direct relevance to our post-answer signal; read next.

Novelty status: no source found that combines an own-token-probability cascade with an honest held-out operating point on LLMRouterBench; this is absence of evidence from a shallow search, not a claim.
