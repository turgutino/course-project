# Cascade: Qwen3-8B first, escalate to gpt-5-chat on a post-answer signal

2599 queries, datasets [np.str_('aime/hybrid'), np.str_('gpqa/test'), np.str_('humaneval/test'), np.str_('livecodebench/test'), np.str_('livemathbench/test'), np.str_('mmlupro/test_1000')]; cross-fitted 5 folds; run 2026-10-22 16:07.

Always cheap: accuracy 0.6764, cost/query 0.001161. Always expensive: accuracy 0.7053, cost/query 0.004921. Cheap answer wrong in 32.4% of queries.

| signal | AUROC (cheap wrong) [95% CI] | ECE10 | Brier | best accuracy at cost <= always-expensive [95% CI] | max saving, accuracy >= exp - 1pt [95% CI] | same, -2pt |
|---|---|---|---|---|---|---|
| V0 dataset only | 0.526 [0.506, 0.550] | 0.008 | 0.219 | 0.6991 [0.6851, 0.7176] | 57.1% [-6.6%, 67.9%] | 64.6% |
| V1 length only | 0.791 [0.773, 0.807] | 0.038 | 0.168 | 0.7076 [0.6926, 0.7272] | 58.2% [11.8%, 75.2%] | 69.3% |
| V2 dataset + length | 0.794 [0.776, 0.811] | 0.038 | 0.167 | 0.7126 [0.6958, 0.7314] | 57.9% [43.7%, 75.5%] | 70.6% |
| oracle cascade (escalate iff cheap wrong) | 1.000 | - | - | 0.7980 | 33.2% | - |

Random escalation needs q=0.65 to stay within 1pt of always-expensive: cost saving +11.1%.

Random escalation needs q=0.31 to stay within 2pt of always-expensive: cost saving +45.7%.

## Per dataset

| dataset | n | cheap wrong | acc cheap | acc exp | mean cheap completion tokens |
|---|---|---|---|---|---|
| aime/hybrid | 60 | 0.233 | 0.767 | 0.717 | 14833 |
| gpqa/test | 198 | 0.424 | 0.576 | 0.737 | 8056 |
| humaneval/test | 164 | 0.378 | 0.622 | 0.787 | 5706 |
| livecodebench/test | 1055 | 0.323 | 0.677 | 0.622 | 12653 |
| livemathbench/test | 121 | 0.256 | 0.744 | 0.579 | 9250 |
| mmlupro/test_1000 | 1001 | 0.309 | 0.691 | 0.788 | 3720 |

elapsed 9s