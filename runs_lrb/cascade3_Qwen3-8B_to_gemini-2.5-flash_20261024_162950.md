# Cascade with own-token-probability features: Qwen3-8B -> gemini-2.5-flash

2435 queries (0 unscored outputs dropped), datasets [np.str_('aime/hybrid'), np.str_('gpqa/test'), np.str_('livecodebench/test'), np.str_('livemathbench/test'), np.str_('mmlupro/test_1000')]; cross-fitted 5 folds; run 2026-10-24 16:30.

Always cheap: accuracy 0.6801, cost/query 0.001186. Always expensive: accuracy 0.6928, cost/query 0.006986. Cheap wrong: 32.0%.

| signal | AUROC [95% CI] | ECE10 | Brier | acc @25% cost | acc @50% | acc @75% | acc @100% | saving within 1pt [95% CI] | within 2pt | within 5pt |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 dataset prior | 0.520 [0.497, 0.543] | 0.008 | 0.217 | 0.681 | 0.687 | 0.687 | 0.697 | 72.8% [6.0%, 84.6%] | 83.0% | 83.0% |
| V1 length | 0.789 [0.769, 0.808] | 0.039 | 0.168 | 0.685 | 0.703 | 0.706 | 0.708 | 82.5% [53.0%, 84.5%] | 83.0% | 83.0% |
| V3 token-probability features | 0.851 [0.834, 0.867] | 0.035 | 0.146 | 0.687 | 0.687 | 0.709 | 0.715 | 80.2% [29.7%, 84.6%] | 83.0% | 83.0% |
| V4 length + probability | 0.855 [0.842, 0.871] | 0.018 | 0.142 | 0.685 | 0.687 | 0.706 | 0.715 | 82.4% [33.2%, 84.2%] | 83.0% | 83.0% |
| V5 dataset + length + probability | 0.859 [0.843, 0.873] | 0.025 | 0.140 | 0.686 | 0.689 | 0.710 | 0.723 | 82.4% [31.4%, 84.2%] | 83.0% | 83.0% |

Reference: always-cheap accuracy 0.680 at 17.0% of the expensive cost; always-expensive 0.693 at 100%.

elapsed 14s