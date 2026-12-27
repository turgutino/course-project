# Real CostBench Edge-to-Cloud Planning (qwen25-1.5b [$0 RTX 3060] -> deepseek-flash — 2026-12-26 18:02:56)

- Queries: 6 (1/task x 6) | refinement_level=2 | tool_cost_to_usd=5e-05 | logprob_threshold=0.85 | max_cloud_calls=40

## Regime: `static`

| Policy | Success | Exact-Opt | Tool/Opt Ratio | Total ($) | Model ($) | Tool ($) | Saving vs Cloud | Cloud Esc | Invalid | Steps | TC-ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysCloud | 83.3% | 83.3% | 1.00x | 0.00485 | 0.00100 | 0.00385 | +0.0% | 100.0% | 0.33 | 2.17 | 0.077 |
| AlwaysEdge | 16.7% | 16.7% | 1.01x | 0.00615 | 0.00002 | 0.00613 | -26.7% | 0.0% | 1.67 | 3.67 | 0.799 |
| DM-Cascade | 83.3% | 16.7% | 1.46x | 0.00620 | 0.00055 | 0.00565 | -27.8% | 55.6% | 0.33 | 2.67 | 0.111 |
| DM-Joint-Escalate | 100.0% | 100.0% | 1.00x | 0.00522 | 0.00054 | 0.00467 | -7.5% | 69.4% | 0.00 | 2.17 | 0.032 |
| DM-Joint-Reroute | 100.0% | 100.0% | 1.00x | 0.00469 | 0.00001 | 0.00468 | +3.3% | 0.0% | 0.00 | 2.33 | 0.108 |

## Regime: `cost_change`

| Policy | Success | Exact-Opt | Tool/Opt Ratio | Total ($) | Model ($) | Tool ($) | Saving vs Cloud | Cloud Esc | Invalid | Steps | TC-ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysCloud | 100.0% | 100.0% | 1.00x | 0.00568 | 0.00101 | 0.00467 | +0.0% | 100.0% | 0.17 | 2.67 | 0.031 |
| AlwaysEdge | 16.7% | 16.7% | 1.01x | 0.00976 | 0.00002 | 0.00975 | -71.8% | 0.0% | 1.67 | 3.67 | 0.802 |
| DM-Cascade | 100.0% | 33.3% | 2.23x | 0.01097 | 0.00055 | 0.01042 | -93.0% | 55.6% | 0.17 | 2.83 | 0.081 |
| DM-Joint-Escalate | 100.0% | 100.0% | 1.00x | 0.00511 | 0.00043 | 0.00468 | +10.1% | 66.7% | 0.00 | 2.00 | 0.035 |
| DM-Joint-Reroute | 100.0% | 100.0% | 1.00x | 0.00470 | 0.00001 | 0.00469 | +17.4% | 0.0% | 0.00 | 2.17 | 0.113 |

## Regime: `ban_tool`

| Policy | Success | Exact-Opt | Tool/Opt Ratio | Total ($) | Model ($) | Tool ($) | Saving vs Cloud | Cloud Esc | Invalid | Steps | TC-ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysCloud | 83.3% | 83.3% | 1.00x | 0.00523 | 0.00137 | 0.00386 | +0.0% | 100.0% | 0.33 | 3.33 | 0.050 |
| AlwaysEdge | 16.7% | 16.7% | 1.01x | 0.00615 | 0.00002 | 0.00613 | -17.6% | 0.0% | 1.67 | 3.67 | 0.799 |
| DM-Cascade | 83.3% | 0.0% | 1.50x | 0.00645 | 0.00065 | 0.00580 | -23.4% | 52.2% | 0.33 | 3.17 | 0.101 |
| DM-Joint-Escalate | 100.0% | 100.0% | 1.00x | 0.00542 | 0.00074 | 0.00468 | -3.7% | 73.6% | 0.00 | 2.83 | 0.025 |
| DM-Joint-Reroute | 100.0% | 100.0% | 1.00x | 0.00470 | 0.00001 | 0.00468 | +10.2% | 0.0% | 0.00 | 2.67 | 0.106 |

- **Live cloud API calls used (excluding disk cache hits):** `36` / `40`
- **Live local RTX 3060 calls used ($0):** `8`

