# Switchcraft: AI Model Router for Agentic Tool Calling (arXiv 2605.07112, May 2026)
Authors: Agarwal, Namyar, Wolman, Ambavat, Gupta (Microsoft), Zhang (Stanford). Read status: READ abstract, introduction and motivation (first 7,500 characters of the extracted text, 41 pages in total); NOT read: design, experiments, appendices. Date read: 2026-10-24. (An earlier search snippet said the paper uses repeated sampling for soft labels; I did not verify that in the text.)

## Claims
- A model router for agentic tool calling (query plus context in, model out): a DistilBERT-based classifier (66M parameters) trained on five function-calling benchmarks (BFCL v3, ConFETTI, xLAM-60K, Glaive, Hermes), deployed under a latency budget, with an AST-based correctness checker.
- 82.9% accuracy (best single model GPT-5.3-chat 82.3%) with 84% lower inference cost; closes 37% of the gap to an oracle that picks the cheapest correct model (89.4%).
- Larger models are not consistently better on tool use; nominally cheaper models can cost more in total because of token-intensive reasoning.

## Relevance for us (my reading)
1. Same cost lesson as our finding that the 'cheap' reasoning model is cheap per token but not per query, and that a cascade that always pays the cheap model first depends on its real cost (X5); Switchcraft is again a query-only router (no first-attempt signal), reporting large savings on a task type where model choice matters a lot.
2. It supports the task-type/domain view: a query-only classifier trained on in-domain data reaches near-best accuracy at much lower cost (consistent with our X8).
3. Different setting (agentic tool calls, many models); no cascade, no calibrated own-confidence signal; numbers not comparable.
