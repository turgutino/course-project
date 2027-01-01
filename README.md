# Cost-Aware & Uncertainty-Calibrated High-Level Decision Model for Agent Scheduling

Research codebase for graduation thesis at Beijing University of Chemical Technology (BUCT), supervised by Prof. Ruirui Li.

This repository implements **`routerkit`** — a modular framework for cost-aware, uncertainty-calibrated routing and multi-step agent scheduling across heterogeneous models and tools:

- **Phase 1 (`routerkit/`):** Two-tier cost-aware LLM routing and cascade escalation with finite-sample episode-level risk control (`LLMRouterBench`, `Qwen3-8B -> gpt-5`, 20 cheap/expensive model pairs).
- **Phase 2 (`routerkit/agent/`):** High-Level Decision Model for multi-model and multi-tool agent scheduling, combining unified cost estimation (model + tool + KV-cache switching), semantic-token logprob uncertainty, Bayesian tool reliability tracking, episode-level betting risk control, and a 100% graph-free learned tool-regret estimator (`GraphFreeToolRegretModel`).
- **Drop-In Proxy (`routerkit serve`):** OpenAI-compatible local HTTP routing proxy (`/v1/chat/completions`, `/v1/models`, `/stats`, `/health`) with built-in multi-model presets (`openai`, `openrouter`, `deepseek`, `hybrid-ollama-openai`, `hybrid-ollama-deepseek`) and live semantic-logprob + tool-loop escalation.

---

## Headline Results

### 1. 5-Model High-Level Decision Model on Real `LLMRouterBench` (`M1`)
Source: [`runs_agent/multimodel_lrb_20261226_171043.md`](runs_agent/multimodel_lrb_20261226_171043.md) (5-model pool: `deepseek-v3-0324`, `qwen3-235b-a22b-2507`, `deepseek-r1-0528`, `gpt-5`, `gemini-2.5-pro`; 5 seeds x 5-fold stratified CV).

- **`ALL_14` (`N=13,596`):** Episode-level betting-guaranteed `DM-Direct` / `DM-Cascade` (`delta=0.10`) save **+69.9% to +86.3%** with **0%–8% violation rate** (vs. **52%** violations for plain `SkillOrchestra` at 5 pts), and beat `gemini-2.5-pro` by **+0.66 pp** at 1 pt.
- **`AGENTIC_HARD` (`tau2 + swe-bench + hle`, `N=2,936`):** `DM-Cascade (betting guar)` saves **+39.7%** at 5 pts (`4%` viol), outperforming `SkillOrchestra` (`+30.5%`).
- **Zero-retraining dynamic price spike (`2.5x` `gpt-5`):** `DM-Direct` adapts zero-shot to **+59.0% / +59.8%** cost saving vs. stale `SkillOrchestra` (`+30.5% / +34.7%`).

![M1 5-Model LLMRouterBench Results](thesis/figures/fig5_1_multimodel_lrb.png)

### 2. Live Edge-to-Cloud Multi-Step `CostBench` & Graph-Free `DM-Learned` (`M2` / `M3`)
Source: [`runs_agent/costbench_edge_cloud_20261227_151301.md`](runs_agent/costbench_edge_cloud_20261227_151301.md) (`N=30` held-out test queries x 3 regimes x 7 policies = **630 episodes**; Edge Tier 0 = local RTX 3060 `qwen25-1.5b`, Cloud Tier 1 = `deepseek-flash`).

- **Silent Suboptimal Tool Trap:** Model-only logprob escalation (`DM-Cascade`) achieves `100%` task success and cuts Cloud LLM cost by ~50%, **yet worsens unified Cost/Solved by `-19.1%` (`static`), `-93.5%` (`cost_change`), and `-13.4%` (`ban_tool`)** due to `1.42x–2.30x` suboptimal tool costs.
- **Graph-Free `DM-Learned-Escalate` (0 Dijkstra at test time):** Trained strictly offline on 300 disjoint `train_queries` (`7,538` samples; `94.0%` accuracy / `95.3%` recall on `N=930` held-out test states), matches the explicit-graph Dijkstra upper bound across all 3 regimes (**96.7% / 100.0% / 96.7%** success, **`1.00x`** exact-optimal tool cost, **+11.9% / +11.8% / +16.3%** Saved/Solved, **TC-ECE `0.027–0.053`**).
- **Graph-Free `DM-Learned-Reroute` (0 Dijkstra, `0%` Cloud calls):** Achieves **100.0%** success and **+21.3% / +15.9% / +25.9%** Saved/Solved (`1.00x / 1.04x / 1.02x` Tool/Opt vs. graph upper bound `+21.3% / +18.9% / +27.3%`).

![M2/M3 Live Edge-to-Cloud CostBench Results](thesis/figures/fig5_2_costbench_edge_cloud.png)

---

## Repository Structure

| Path | Description |
|---|---|
| `routerkit/` | Core routing package (Phase 1 signals, ranking, finite-sample betting bounds) |
| `routerkit/agent/` | Phase 2 High-Level Decision Model (7 modules: cost, uncertainty, risk control, graph-free regret model, CostBench adapter, OpenAI-compatible backend) |
| `routerkit/serve.py` & `cli.py` | Drop-in OpenAI-compatible multi-model routing proxy (`routerkit serve`, `routerkit presets`) |
| `tests_routerkit/` | Unit & integration test suite (**59 tests, 0 failures**) |
| `experiments/` | Reproducible experiment scripts (`agent_multimodel_lrb.py`, `agent_costbench_real.py`, Phase 1 scripts, `CARDS.md`) |
| `runs_agent/`, `runs_lrb/`, `runs_e0/` | Primary experiment output tables |
| `thesis/` | Reproducible figure scripts (`make_agent_figures.py`, `make_fig4_4.py`), verified figures (`thesis/figures/`), and BibTeX references (`references.bib`) |
| `literature/` | Structured science log (`LOG.md`), literature index (`INDEX.md`), and paper notes (`notes/`) |
| `configs/` | Configuration templates (`agent_endpoints.example.toml`, `lrb_*.toml`) |

---

## Quick Start — Try `routerkit serve` with Your Own API Key

### 1. Install
```bash
git clone https://github.com/turgutino/course-project.git
cd course-project
pip install -e .
```

### 2. Start the Multi-Model Routing Proxy
Use a single **OpenAI**, **OpenRouter**, **DeepSeek**, or **Hybrid Ollama + Cloud** key:
```bash
# See all built-in model tiers & prices
routerkit presets

# Example 1: OpenAI multi-model pool (gpt-4o-mini -> gpt-4.1-mini -> gpt-4.1)
export OPENAI_API_KEY="sk-..."
routerkit serve --preset openai --port 8000

# Example 2: Hybrid local RTX/Ollama ($0) -> OpenAI Cloud
routerkit serve --preset hybrid-ollama-openai --port 8000
```

### 3. Point Any OpenAI SDK or Agent at `http://127.0.0.1:8000/v1`
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-routerkit")
resp = client.chat.completions.create(
    model="routerkit-auto",
    messages=[{"role": "user", "content": "Explain binary search in 2 sentences."}],
)
print(resp.choices[0].message.content)
# Check live savings & model breakdown at http://127.0.0.1:8000/stats
```
Every response includes observability headers (`X-RouterKit-Selected-Model`, `X-RouterKit-Confidence`, `X-RouterKit-Escalated`, `X-RouterKit-Reason`, `X-RouterKit-Saved-USD`).

### 4. Run All 59 Unit & Proxy Integration Tests
```bash
python tests_routerkit/run_all3.py
```

### 5. Reproducing Phase 2 Experiments & Figures
- **External data (not tracked in Git due to size):**
  - Place `llmrouterbench_compact.jsonl` under `data/` for `M1` (`experiments/agent_multimodel_lrb.py`).
  - Clone `JiayuJeff/CostBench` into `external/costbench` for `M2`/`M3` (`experiments/agent_costbench_real.py`).
  - Copy `configs/agent_endpoints.example.toml` to `configs/agent_endpoints.local.toml` and set `DEEPSEEK_API_KEY` in a local `.env` file (never commit `.env`).
- **Regenerate Phase 2 figures directly from primary result files:**
```bash
python thesis/make_agent_figures.py
```
