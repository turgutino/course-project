# Real CostBench Edge-to-Cloud Planning (qwen25-1.5b [$0 RTX 3060] -> deepseek-flash — 2026-12-26 17:55:21)

- Queries: 6 (1/task x 6) | refinement_level=2 | tool_cost_to_usd=5e-05 | logprob_threshold=0.85 | max_cloud_calls=120

## Regime: `static`

| Policy | Success | Exact-Opt | Tool/Opt Ratio | Total ($) | Model ($) | Tool ($) | Saving vs Cloud | Cloud Esc | Invalid | Steps | TC-ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysCloud | 83.3% | 83.3% | 1.00x | 0.00485 | 0.00100 | 0.00385 | +0.0% | 100.0% | 0.33 | 2.17 | 0.077 |
| AlwaysEdge | 16.7% | 16.7% | 1.01x | 0.00615 | 0.00002 | 0.00613 | -26.7% | 0.0% | 1.67 | 3.67 | 0.799 |
| DM-Cascade | 83.3% | 16.7% | 1.46x | 0.00617 | 0.00052 | 0.00565 | -27.1% | 55.6% | 0.33 | 2.67 | 0.111 |
| DM-Hybrid | 83.3% | 16.7% | 1.46x | 0.00617 | 0.00052 | 0.00565 | -27.1% | 55.6% | 0.33 | 2.67 | 0.111 |

## Regime: `cost_change`

| Policy | Success | Exact-Opt | Tool/Opt Ratio | Total ($) | Model ($) | Tool ($) | Saving vs Cloud | Cloud Esc | Invalid | Steps | TC-ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysCloud | 100.0% | 100.0% | 1.00x | 0.00568 | 0.00101 | 0.00467 | +0.0% | 100.0% | 0.17 | 2.67 | 0.031 |
| AlwaysEdge | 16.7% | 16.7% | 1.01x | 0.00976 | 0.00002 | 0.00975 | -71.8% | 0.0% | 1.67 | 3.67 | 0.802 |
| DM-Cascade | 100.0% | 33.3% | 2.24x | 0.01098 | 0.00051 | 0.01047 | -93.3% | 55.6% | 0.17 | 2.83 | 0.081 |
| DM-Hybrid | 100.0% | 33.3% | 2.24x | 0.01098 | 0.00051 | 0.01047 | -93.3% | 55.6% | 0.17 | 2.83 | 0.081 |

## Regime: `ban_tool`

| Policy | Success | Exact-Opt | Tool/Opt Ratio | Total ($) | Model ($) | Tool ($) | Saving vs Cloud | Cloud Esc | Invalid | Steps | TC-ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysCloud | 83.3% | 83.3% | 1.00x | 0.00523 | 0.00137 | 0.00386 | +0.0% | 100.0% | 0.33 | 3.33 | 0.050 |
| AlwaysEdge | 16.7% | 16.7% | 1.01x | 0.00615 | 0.00002 | 0.00613 | -17.6% | 0.0% | 1.67 | 3.67 | 0.799 |
| DM-Cascade | 83.3% | 0.0% | 1.50x | 0.00641 | 0.00061 | 0.00580 | -22.7% | 52.2% | 0.33 | 3.17 | 0.101 |
| DM-Hybrid | 83.3% | 16.7% | 1.46x | 0.00630 | 0.00065 | 0.00565 | -20.4% | 55.6% | 0.33 | 3.00 | 0.099 |

- **Live cloud API calls used (excluding disk cache hits):** `50` / `120`
- **Live local RTX 3060 calls used ($0):** `47`

