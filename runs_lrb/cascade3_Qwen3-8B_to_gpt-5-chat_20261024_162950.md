# Cascade with own-token-probability features: Qwen3-8B -> gpt-5-chat

2435 queries (0 unscored outputs dropped), datasets [np.str_('aime/hybrid'), np.str_('gpqa/test'), np.str_('livecodebench/test'), np.str_('livemathbench/test'), np.str_('mmlupro/test_1000')]; cross-fitted 5 folds; run 2026-10-24 16:30.

Always cheap: accuracy 0.6801, cost/query 0.001186. Always expensive: accuracy 0.6998, cost/query 0.004939. Cheap wrong: 32.0%.

| signal | AUROC [95% CI] | ECE10 | Brier | acc @25% cost | acc @50% | acc @75% | acc @100% | saving within 1pt [95% CI] | within 2pt | within 5pt |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 dataset prior | 0.520 [0.497, 0.543] | 0.008 | 0.217 | 0.680 | 0.693 | 0.693 | 0.693 | 63.4% [-5.4%, 76.6%] | 76.0% | 76.0% |
| V1 length | 0.789 [0.769, 0.808] | 0.039 | 0.168 | 0.680 | 0.702 | 0.704 | 0.704 | 63.7% [40.5%, 76.5%] | 76.0% | 76.0% |
| V3 token-probability features | 0.851 [0.834, 0.867] | 0.035 | 0.146 | 0.680 | 0.688 | 0.711 | 0.711 | 48.0% [41.4%, 76.5%] | 76.0% | 76.0% |
| V4 length + probability | 0.855 [0.842, 0.871] | 0.018 | 0.142 | 0.680 | 0.688 | 0.713 | 0.713 | 48.8% [40.4%, 76.4%] | 76.0% | 76.0% |
| V5 dataset + length + probability | 0.859 [0.843, 0.873] | 0.025 | 0.140 | 0.680 | 0.688 | 0.721 | 0.722 | 49.6% [40.8%, 76.7%] | 76.0% | 76.0% |

Reference: always-cheap accuracy 0.680 at 24.0% of the expensive cost; always-expensive 0.700 at 100%.

elapsed 14s