"""Generate publication-quality figures for Phase 2 High-Level Decision Model results (M1, M2, M3).

Reads numbers directly from primary result files:
  - runs_agent/multimodel_lrb_20261226_171043.md  (M1: 5-model LLMRouterBench)
  - runs_agent/costbench_edge_cloud_20261227_151301.md  (M2/M3: 630-ep Edge-to-Cloud CostBench)

Outputs:
  - thesis/figures/fig5_1_multimodel_lrb.png
  - thesis/figures/fig5_2_costbench_edge_cloud.png
"""

import os
import re
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LRB_PATH = os.path.join(REPO_ROOT, "runs_agent", "multimodel_lrb_20261226_171043.md")
CB_PATH = os.path.join(REPO_ROOT, "runs_agent", "costbench_edge_cloud_20261227_151301.md")
OUT_DIR = os.path.join(REPO_ROOT, "thesis", "figures")

# Cohesive publication palette matching thesis/make_fig4_4.py
BG = "#fcfcfb"
INK = "#111111"
MUTED = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
TEAL = "#1f9d8b"
ORANGE = "#eb6834"
RED = "#d64545"
SLATE = "#7a828e"
DARK_TEAL = "#136f63"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
        }
    )


def parse_lrb_results(path: str) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Parse 5-pt saving/violation and cost_spike saving from multimodel_lrb report."""
    text = open(path, encoding="utf-8").read()
    scopes = text.split("## Dataset Scope: ")
    parsed: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for block in scopes[1:]:
        scope_key = "ALL_14" if block.startswith("`ALL_14") else "AGENTIC_HARD"
        parsed[scope_key] = {}
        for line in block.splitlines():
            if not line.startswith("|") or line.startswith("|---"):
                continue
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) == 4 and cols[0] in (
                "SkillOrchestra",
                "DM-Direct (betting guar)",
                "DM-Cascade (betting guar)",
            ):
                # 5 pts column is cols[3]: "**+96.5%** (+4.79 pp / 52%)"
                m = re.search(r"([+-]?\d+\.\d+)%.*?/\s*(\d+)%\)", cols[3])
                if m:
                    parsed[scope_key][cols[0]] = (float(m.group(1)), float(m.group(2)))
            elif len(cols) == 3 and cols[0].startswith("cost_spike"):
                m = re.search(r"([+-]?\d+\.\d+)%", cols[2])
                if m:
                    parsed[scope_key][cols[0]] = (float(m.group(1)), 0.0)
    return parsed


def parse_costbench_results(path: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Parse regime -> policy -> metrics from costbench_edge_cloud report."""
    text = open(path, encoding="utf-8").read()
    regimes: Dict[str, Dict[str, Dict[str, float]]] = {}
    current_regime = None
    for line in text.splitlines():
        m_reg = re.match(r"^## Regime: `([^`]+)`", line.strip())
        if m_reg:
            current_regime = m_reg.group(1)
            regimes[current_regime] = {}
            continue
        if current_regime and line.startswith("|") and not line.startswith("|---"):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if cols[0] == "Policy" or len(cols) < 13:
                continue
            pol = cols[0]
            regimes[current_regime][pol] = {
                "success": float(cols[1].rstrip("%")),
                "exact_opt": float(cols[2].rstrip("%")),
                "tool_ratio": float(cols[3].rstrip("x")),
                "saved_solved": float(cols[8].rstrip("%").replace("+", "")),
                "cloud_esc": float(cols[9].rstrip("%")),
                "tc_ece": float(cols[12]),
            }
    return regimes


def make_fig5_1(lrb: Dict[str, Dict[str, Tuple[float, float]]]) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel A: 5-pt Saving & Violation Rate ---
    groups = ["ALL_14\n(N=13,596; 14 datasets)", "AGENTIC_HARD\n(tau2 + SWE + HLE; N=2,936)"]
    x = np.arange(len(groups))
    w = 0.24

    policies = [
        ("SkillOrchestra", "SkillOrchestra (plain)", ORANGE),
        ("DM-Direct (betting guar)", "DM-Direct (betting guar, δ=0.1)", BLUE),
        ("DM-Cascade (betting guar)", "DM-Cascade (betting guar, δ=0.1)", TEAL),
    ]

    for i, (key, label, color) in enumerate(policies):
        vals = [lrb["ALL_14"][key][0], lrb["AGENTIC_HARD"][key][0]]
        viols = [lrb["ALL_14"][key][1], lrb["AGENTIC_HARD"][key][1]]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, color=color, label=label, edgecolor="white", linewidth=0.6)
        for bar, val, viol in zip(bars, vals, viols):
            v_color = RED if viol > 15 else INK
            v_weight = "bold" if viol > 15 else "normal"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.8,
                f"+{val:.1f}%\n({int(viol)}% viol)",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=v_color,
                fontweight=v_weight,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9)
    ax1.set_ylabel("Cost Saving vs Best Single Model (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. 5-Model Routing at 5-pt Tolerance (5-Seed CV)", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.2)

    # --- Panel B: Zero-Retraining Dynamic Price Spike Adaptation ---
    x2 = np.arange(2)
    w2 = 0.30
    stale_vals = [
        lrb["ALL_14"]["cost_spike — SkillOrchestra (stale)"][0],
        lrb["AGENTIC_HARD"]["cost_spike — SkillOrchestra (stale)"][0],
    ]
    adapt_vals = [
        lrb["ALL_14"]["cost_spike — DM-Direct (0-retrain adapt)"][0],
        lrb["AGENTIC_HARD"]["cost_spike — DM-Direct (0-retrain adapt)"][0],
    ]

    b1 = ax2.bar(x2 - w2 / 2, stale_vals, width=w2, color=SLATE, label="SkillOrchestra (stale weights)", edgecolor="white")
    b2 = ax2.bar(x2 + w2 / 2, adapt_vals, width=w2, color=BLUE, label="DM-Direct (0-retrain adapt)", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"+{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["ALL_14\n(2.5× gpt-5 spike)", "AGENTIC_HARD\n(2.5× gpt-5 spike)"], fontsize=9)
    ax2.set_ylabel("Cost Saving vs Best Single Model (%)")
    ax2.set_ylim(0, 76)
    ax2.set_title("B. Zero-Retraining Adaptation to Price Spike (2-pt)", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.2)

    fig.suptitle(
        "M1: 5-Model High-Level Decision Model on Real LLMRouterBench ($0 API, 5 Seeds × 5-Fold CV)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig5_1_multimodel_lrb.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig5_2(cb: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})

    regime_keys = ["static", "cost_change", "ban_tool"]
    regime_labels = ["Static", "Dynamic\nCost Change", "Dynamic\nTool Ban"]
    x = np.arange(len(regime_keys))

    # --- Panel A: Saved / Solved (%) showing Silent Suboptimal Tool Trap vs Graph-Free DM-Learned ---
    w = 0.205
    specs = [
        ("DM-Cascade", "DM-Cascade (logprob only)", RED, 1.0),
        ("DM-Learned-Escalate", "DM-Learned-Escalate (0 Dijkstra)", BLUE, 1.0),
        ("DM-Learned-Reroute", "DM-Learned-Reroute (0 Dijkstra, 0% Cloud)", TEAL, 1.0),
        ("DM-Joint-Reroute", "DM-Joint-Reroute (Graph Upper Bound)", DARK_TEAL, 0.45),
    ]

    for i, (pol, label, color, alpha) in enumerate(specs):
        vals = [cb[r][pol]["saved_solved"] for r in regime_keys]
        offset = (i - 1.5) * w
        hatch = "///" if pol == "DM-Joint-Reroute" else None
        bars = ax1.bar(
            x + offset,
            vals,
            width=w,
            color=color,
            alpha=alpha,
            label=label,
            edgecolor=DARK_TEAL if hatch else "white",
            linewidth=0.7,
            hatch=hatch,
        )
        for bar, val in zip(bars, vals):
            if val >= 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 1.8,
                    f"+{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold" if "Learned" in pol else "normal",
                    color=INK,
                )
            else:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    val - 2.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="top",
                    fontsize=7.6,
                    fontweight="bold",
                    color=RED,
                )

    ax1.axhline(0, color=INK, linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_labels, fontsize=9)
    ax1.set_ylabel("Saved / Solved vs AlwaysCloud (%)")
    ax1.set_ylim(-112, 42)
    ax1.set_title("A. Unified Cost/Solved Saving: Trap vs Graph-Free DM-Learned", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, loc="lower right", fontsize=7.8, ncol=1)

    # Annotate the trap in the clean open space under Static
    ax1.annotate(
        "Silent Suboptimal\nTool Trap (-93.5%)",
        xy=(1 - 1.5 * w - 0.04, -85.0),
        xytext=(-0.38, -74.0),
        fontsize=8.2,
        fontweight="bold",
        color=RED,
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.1},
    )

    # --- Panel B: Tool Cost Efficiency (Tool/Opt Ratio) + Success Rate annotated ---
    w2 = 0.21
    eff_specs = [
        ("AlwaysCloud", "AlwaysCloud (deepseek-flash)", SLATE),
        ("DM-Cascade", "DM-Cascade (logprob only)", RED),
        ("DM-Learned-Escalate", "DM-Learned-Escalate (0 Dijkstra)", BLUE),
        ("DM-Learned-Reroute", "DM-Learned-Reroute (0 Dijkstra)", TEAL),
    ]
    for i, (pol, label, color) in enumerate(eff_specs):
        ratios = [cb[r][pol]["tool_ratio"] for r in regime_keys]
        succs = [cb[r][pol]["success"] for r in regime_keys]
        offset = (i - 1.5) * w2
        bars = ax2.bar(x + offset, ratios, width=w2, color=color, label=label, edgecolor="white", linewidth=0.6)
        for bar, rat, suc in zip(bars, ratios, succs):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                rat + 0.04,
                f"{rat:.2f}×\n{suc:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=RED if rat > 1.2 else INK,
                fontweight="bold" if (rat > 1.2 or "Learned" in pol) else "normal",
            )

    ax2.axhline(1.0, color=MUTED, linestyle="--", linewidth=0.9, label="Exact-Optimal Tool Cost (1.00×)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regime_labels, fontsize=9)
    ax2.set_ylabel("Realized Tool Cost / Optimal Tool Cost (×)")
    ax2.set_ylim(0, 2.75)
    ax2.set_title("B. Tool Cost Ratio (top) & Task Success % (bottom)", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.6)

    fig.suptitle(
        "M2/M3: Live Edge (RTX 3060 qwen25-1.5b) → Cloud (deepseek-flash) CostBench (630 Episodes)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig5_2_costbench_edge_cloud.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    _set_style()
    lrb = parse_lrb_results(LRB_PATH)
    cb = parse_costbench_results(CB_PATH)
    p1 = make_fig5_1(lrb)
    p2 = make_fig5_2(cb)
    print(f"GENERATED: {p1}")
    print(f"GENERATED: {p2}")


if __name__ == "__main__":
    main()
