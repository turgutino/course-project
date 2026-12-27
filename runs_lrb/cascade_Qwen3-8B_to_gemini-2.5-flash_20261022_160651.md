# Cascade: Qwen3-8B first, escalate to gemini-2.5-flash on a post-answer signal

2435 queries, datasets [np.str_('aime/hybrid'), np.str_('gpqa/test'), np.str_('livecodebench/test'), np.str_('livemathbench/test'), np.str_('mmlupro/test_1000')]; cross-fitted 5 folds; run 2026-10-22 16:06.

Always cheap: accuracy 0.6801, cost/query 0.001186. Always expensive: accuracy 0.6928, cost/query 0.006986. Cheap answer wrong in 32.0% of queries.

| signal | AUROC (cheap wrong) [95% CI] | ECE10 | Brier | best accuracy at cost <= always-expensive [95% CI] | max saving, accuracy >= exp - 1pt [95% CI] | same, -2pt |
|---|---|---|---|---|---|---|
| V0 dataset only | 0.520 [0.496, 0.545] | 0.008 | 0.217 | 0.6969 [0.6809, 0.7133] | 72.8% [3.3%, 84.4%] | 83.0% |
| V1 length only | 0.789 [0.770, 0.809] | 0.039 | 0.168 | 0.7076 [0.6901, 0.7277] | 82.5% [54.4%, 84.2%] | 83.0% |
| V2 dataset + length | 0.791 [0.770, 0.811] | 0.044 | 0.167 | 0.7101 [0.6905, 0.7302] | 80.6% [52.8%, 84.3%] | 83.0% |
| oracle cascade (escalate iff cheap wrong) | 1.000 | - | - | 0.7877 | 23.2% | - |

Random escalation needs q=0.21 to stay within 1pt of always-expensive: cost saving +61.6%.

Random escalation needs q=0.00 to stay within 2pt of always-expensive: cost saving +83.0%.

## Per dataset

| dataset | n | cheap wrong | acc cheap | acc exp | mean cheap completion tokens |
|---|---|---|---|---|---|
| aime/hybrid | 60 | 0.233 | 0.767 | 0.633 | 14833 |
| gpqa/test | 198 | 0.424 | 0.576 | 0.662 | 8056 |
| livecodebench/test | 1055 | 0.323 | 0.677 | 0.600 | 12653 |
| livemathbench/test | 121 | 0.256 | 0.744 | 0.736 | 9250 |
| mmlupro/test_1000 | 1001 | 0.309 | 0.691 | 0.795 | 3720 |

elapsed 9s