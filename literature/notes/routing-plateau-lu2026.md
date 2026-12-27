# The Routing Plateau: Understanding the Accuracy Limits of LLM Routers (arXiv 2606.07587v2, Sep 2026)
Authors: Lu, Zhang, Zhang, Yu, Wang, Chen, Xing (Rice University, Amazon). Read status: READ abstract, introduction, related work, problem setup and the first results section (Tables 1-2, plateau figures; lines 1-510 of the extracted text) and the concluding remarks; NOT read: the correctness-prediction bottleneck analysis in detail, the Nine-by-300k scaling experiments in detail, appendices. Date read: 2026-10-24.

## Claims
- 21 routing methods x 6 query encoders on 5 benchmarks (RouterBench, Nine-by-30k, EmbedLLM, R2-Bench, CARROT/SPROUT): a broad "routing plateau". Top-5 methods differ by 0.22 pp on average (paired bootstrap finds no significant differences); kNN is in the top 2 on all five benchmarks; the best configuration stays 10.6-29.4 pp below the per-query oracle.
- Hypothesis (correctness-prediction bottleneck): routers learn coarse, global model-capability trends rather than query-specific signals; hence kNN-style routers are competitive.
- Scaling test: a new Nine-by-300k benchmark (302k training queries); more data, larger encoders and end-to-end fine-tuning improve eight routers by 1.24 pp on average (up to 2.13), the plateau stays.
- Conclusion: further progress may need inputs beyond the query, "such as partial output trajectories or confidence estimates derived from an initial attempt". They do not test this.

## Relevance for us
1. Strong support for the direction of post-answer signals: query-only routers are capped; our own-token-probability signal is exactly an "initial attempt" confidence estimate (AUROC 0.85, calibrated), and within one task type it saves 51-54% at a 5-point tolerance where random escalation saves 23-26% (X9).
2. Their "global capability trends" is what our X8 finds in a different form: a cost-aware task-type rule alone reproduces the pooled 47.9% saving.
3. Evaluation lessons we already follow: paired bootstrap, same splits, report cost-utility at several lambda.
4. Caveats on comparing: their setting is selecting among many models from query features, ours is a two-model cascade with a post-answer signal; numbers are not comparable.
