# Cascade: Qwen3-8B first, escalate to deepseek-v3-0324 on a post-answer signal

2435 queries, datasets [np.str_('aime/hybrid'), np.str_('gpqa/test'), np.str_('livecodebench/test'), np.str_('livemathbench/test'), np.str_('mmlupro/test_1000')]; cross-fitted 5 folds; run 2026-10-22 16:07.

Always cheap: accuracy 0.6801, cost/query 0.001186. Always expensive: accuracy 0.6912, cost/query 0.001070. Cheap answer wrong in 32.0% of queries.

| signal | AUROC (cheap wrong) [95% CI] | ECE10 | Brier | best accuracy at cost <= always-expensive [95% CI] | max saving, accuracy >= exp - 1pt [95% CI] | same, -2pt |
|---|---|---|---|---|---|---|
| V0 dataset only | 0.520 [0.496, 0.545] | 0.008 | 0.217 | nan [nan, nan] | -17.7% [-92.9%, -8.0%] | -10.8% |
| V1 length only | 0.789 [0.770, 0.809] | 0.039 | 0.168 | nan [nan, nan] | -11.3% [-29.0%, -7.0%] | -10.8% |
| V2 dataset + length | 0.791 [0.770, 0.811] | 0.044 | 0.167 | nan [nan, nan] | -11.3% [-28.9%, -6.3%] | -10.8% |
| oracle cascade (escalate iff cheap wrong) | 1.000 | - | - | nan | -57.5% | - |

Random escalation needs q=0.10 to stay within 1pt of always-expensive: cost saving -20.7%.

Random escalation needs q=0.00 to stay within 2pt of always-expensive: cost saving -10.8%.

## Per dataset

| dataset | n | cheap wrong | acc cheap | acc exp | mean cheap completion tokens |
|---|---|---|---|---|---|
| aime/hybrid | 60 | 0.233 | 0.767 | 0.433 | 14833 |
| gpqa/test | 198 | 0.424 | 0.576 | 0.596 | 8056 |
| livecodebench/test | 1055 | 0.323 | 0.677 | 0.666 | 12653 |
| livemathbench/test | 121 | 0.256 | 0.744 | 0.620 | 9250 |
| mmlupro/test_1000 | 1001 | 0.309 | 0.691 | 0.760 | 3720 |

elapsed 8s