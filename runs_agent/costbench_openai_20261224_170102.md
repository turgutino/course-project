# CostBench Agent Evaluation (OPENAI backend — 2026-12-24 16:53:00)

- Train queries: 1 (1/task x 6) | Test queries: 1 (1/task x 6) | refinement_level=2 | tool_cost_to_usd=0.0002

## Regime: `static`

| Policy | Success | Total Cost ($) | Model ($) | Tool ($) | Saving vs Frontier | Steps | TC-ECE | Early Gap | Late Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysFrontier | 100.0% | 0.03952 | 0.00359 | 0.03593 | +0.0% | 9.00 | 0.050 | -0.050 | -0.050 |
| CostUnaware | 100.0% | 0.07145 | 0.00309 | 0.06836 | -80.8% | 6.00 | 0.050 | -0.050 | -0.050 |
| GreedyTool | 100.0% | 0.03953 | 0.00360 | 0.03593 | -0.0% | 9.00 | 0.050 | -0.050 | -0.050 |
| SkillOrchestra | 100.0% | 0.06872 | 0.00036 | 0.06836 | -73.9% | 6.00 | 0.143 | -0.143 | -0.143 |
| DMLite (conf>=0.80) | 100.0% | 0.04031 | 0.00249 | 0.03782 | -2.0% | 5.00 | 0.000 | +0.000 | +0.000 |
| DMLite (conf>=0.68) | 100.0% | 0.03979 | 0.00198 | 0.03782 | -0.7% | 5.00 | 0.000 | +0.000 | +0.000 |
| DMLite (open) | 100.0% | 0.03813 | 0.00032 | 0.03782 | +3.5% | 5.00 | 0.000 | +0.000 | +0.000 |
| AlwaysCheap | 100.0% | 0.03644 | 0.00051 | 0.03593 | +7.8% | 9.00 | 0.200 | -0.200 | -0.200 |

- **Episode-level betting certification** (`tol=5%`, `delta=0.10`, `n=1`): selected=`reference_fallback`, certified=`False`, empirical_loss=`+0.00%`, UCB_loss=`0.00%`, mean_cost=`$inf`.

## Regime: `cost_change`

| Policy | Success | Total Cost ($) | Model ($) | Tool ($) | Saving vs Frontier | Steps | TC-ECE | Early Gap | Late Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysFrontier | 100.0% | 0.07229 | 0.00396 | 0.06833 | +0.0% | 9.00 | 0.050 | -0.050 | -0.050 |
| CostUnaware | 100.0% | 0.10175 | 0.00262 | 0.09913 | -40.8% | 6.00 | 0.050 | -0.050 | -0.050 |
| GreedyTool | 100.0% | 0.07164 | 0.00331 | 0.06833 | +0.9% | 9.00 | 0.050 | -0.050 | -0.050 |
| SkillOrchestra | 100.0% | 0.09949 | 0.00037 | 0.09913 | -37.6% | 6.00 | 0.143 | -0.143 | -0.143 |
| DMLite (conf>=0.80) | 100.0% | 0.08401 | 0.00348 | 0.08053 | -16.2% | 8.00 | 0.000 | +0.000 | +0.000 |
| DMLite (conf>=0.68) | 100.0% | 0.08375 | 0.00322 | 0.08053 | -15.9% | 8.00 | 0.000 | +0.000 | +0.000 |
| DMLite (open) | 100.0% | 0.08101 | 0.00048 | 0.08053 | -12.1% | 8.00 | 0.000 | +0.000 | +0.000 |
| AlwaysCheap | 100.0% | 0.06888 | 0.00055 | 0.06833 | +4.7% | 9.00 | 0.200 | -0.200 | -0.200 |

- **Episode-level betting certification** (`tol=5%`, `delta=0.10`, `n=1`): selected=`reference_fallback`, certified=`False`, empirical_loss=`+0.00%`, UCB_loss=`0.00%`, mean_cost=`$inf`.

## Regime: `ban_tool`

| Policy | Success | Total Cost ($) | Model ($) | Tool ($) | Saving vs Frontier | Steps | TC-ECE | Early Gap | Late Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysFrontier | 100.0% | 0.03895 | 0.00301 | 0.03593 | +0.0% | 9.00 | 0.050 | -0.050 | -0.050 |
| CostUnaware | 100.0% | 0.07050 | 0.00214 | 0.06836 | -81.0% | 6.00 | 0.050 | -0.050 | -0.050 |
| GreedyTool | 100.0% | 0.03939 | 0.00346 | 0.03593 | -1.1% | 9.00 | 0.050 | -0.050 | -0.050 |
| SkillOrchestra | 100.0% | 0.06872 | 0.00036 | 0.06836 | -76.5% | 6.00 | 0.143 | -0.143 | -0.143 |
| DMLite (conf>=0.80) | 100.0% | 0.04008 | 0.00226 | 0.03782 | -2.9% | 5.00 | 0.000 | +0.000 | +0.000 |
| DMLite (conf>=0.68) | 100.0% | 0.04015 | 0.00234 | 0.03782 | -3.1% | 5.00 | 0.000 | +0.000 | +0.000 |
| DMLite (open) | 100.0% | 0.03814 | 0.00033 | 0.03782 | +2.1% | 5.00 | 0.000 | +0.000 | +0.000 |
| AlwaysCheap | 100.0% | 0.03648 | 0.00055 | 0.03593 | +6.3% | 9.00 | 0.200 | -0.200 | -0.200 |

- **Episode-level betting certification** (`tol=5%`, `delta=0.10`, `n=1`): selected=`reference_fallback`, certified=`False`, empirical_loss=`+0.00%`, UCB_loss=`0.00%`, mean_cost=`$inf`.

