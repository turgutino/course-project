"""Generates the two figures used in the proposal (.png, 200 dpi).

Run:  python deliverables/make_proposal_figures.py
Out:  deliverables/fig_workflow.png   (Figure 1 - research workflow, 5 stages)
      deliverables/fig_system.png     (Figure 2 - system workflow, one query)

Palette matches the slides: navy #1F2A44, teal #0F7B6C, amber #D97706, grey #6B7280.
Layout rule: the title is anchored to the TOP of a box and the body to its BOTTOM, so the two can
never overlap regardless of font metrics.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))

NAVY = "#1F2A44"
TEAL = "#0F7B6C"
AMBER = "#D97706"
GREY = "#6B7280"
LIGHT = "#F3F4F6"
PALE_TEAL = "#E3F1EE"
PALE_AMBER = "#FDF1E0"
PALE_NAVY = "#E8EBF0"


def box(ax, x, y, w, h, title, body, edge, fill=LIGHT, ts=10.0, bs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.03",
                                linewidth=1.3, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h - 0.055, title, ha="center", va="top",
            fontsize=ts, fontweight="bold", color=NAVY, linespacing=1.2)
    if body:
        ax.text(x + w / 2, y + 0.075, body, ha="center", va="bottom",
                fontsize=bs, color=GREY, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, color=GREY, style="-|>", lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color, shrinkA=0, shrinkB=0))


# =====================================================================
# FIGURE 1 — research workflow
# =====================================================================
H = 0.80           # box height
fig, ax = plt.subplots(figsize=(9.6, 6.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7.4)
ax.axis("off")

ax.text(0.05, 7.28, "RESEARCH WORKFLOW  |  how the study is built", fontsize=12.5,
        fontweight="bold", color=NAVY, va="top")
ax.text(0.05, 7.02, "Steps 01-03 are complete. Steps 04-05 are the remaining work; every step has a fixed criterion.",
        fontsize=8.4, color=GREY, va="top")

rows = [
    # (y of box bottom, number, name, colour, [(x, w, title, body, fill, edge)])
    (6.00, "01", "MEASURE THE SIGNAL", TEAL, [
        (2.95, 2.15, "Re-read the answers", "teacher-forced pass\n2,435 answers, 49 min GPU", LIGHT, TEAL),
        (5.30, 2.15, "Compute 13 features", "log-prob, entropy, margin\nwhole answer + last 256 tokens", LIGHT, TEAL),
        (7.65, 2.25, "Predict P(wrong)", "cross-fitted logistic model\nAUROC 0.85", PALE_TEAL, TEAL),
    ]),
    (4.80, "02", "RANK AND DECIDE", TEAL, [
        (2.95, 2.15, "Three estimators", "P(wrong) \u00b7 P(right | wrong)\nridge predicted cost", LIGHT, TEAL),
        (5.30, 2.15, "One score", "P(wrong) \u00d7 P(right) / cost\ngain per unit cost", LIGHT, TEAL),
        (7.65, 2.25, "Threshold", "chosen on training data\ncheapest that meets the target", PALE_TEAL, TEAL),
    ]),
    (3.60, "03", "CERTIFY THE LOSS", AMBER, [
        (2.95, 2.15, "Calibration sample", "400 / 800 / 1,900\nlabelled queries", LIGHT, AMBER),
        (5.30, 2.15, "Upper confidence bound", "Bernstein \u00b7 betting bound\nmean + safety margin", LIGHT, AMBER),
        (7.65, 2.25, "Certified threshold", "loss \u2264 5 points, 90%\n0 violations in every run", PALE_AMBER, AMBER),
    ]),
    (2.30, "04", "GENERALISE  \u2014 remaining", AMBER, [
        (2.95, 2.15, "Second small model", "DeepSeek-R1-0528-8B\nthe signal must replicate", LIGHT, AMBER),
        (5.30, 2.15, "Second benchmark", "a different benchmark family", LIGHT, AMBER),
        (7.65, 2.25, "New task type", "transfer and per-task\ncalibration", LIGHT, AMBER),
    ]),
    (1.00, "05", "REPORT  \u2014 remaining", AMBER, [
        (2.95, 3.35, "Gate model and proxy server", "trained on 15,541 labelled queries\none environment variable", LIGHT, AMBER),
        (6.60, 3.30, "Thesis and defence", "every number traceable to a result file", LIGHT, AMBER),
    ]),
]

for y, num, name, col, boxes in rows:
    ax.text(0.05, y + H - 0.10, num, fontsize=11, fontweight="bold", color=col, va="top")
    ax.text(0.42, y + H - 0.11, name, fontsize=8.6, fontweight="bold", color=col, va="top")
    ax.plot([2.80, 2.80], [y + 0.08, y + H - 0.08], color="#D1D5DB", linewidth=1.0)
    for (bx, bw, title, body, fill, edge) in boxes:
        box(ax, bx, y, bw, H, title, body, edge, fill)

# horizontal arrows inside each row
for y, _, _, _, boxes in rows:
    mid = y + H / 2
    for (bx, bw, *_rest) in boxes[:-1]:
        arrow(ax, bx + bw + 0.02, mid, bx + bw + 0.20, mid)

# vertical arrows between rows
arrow(ax, 8.77, 6.00, 8.77, 5.62)
arrow(ax, 8.77, 4.80, 8.77, 4.42)
arrow(ax, 8.77, 3.60, 8.77, 3.12)
arrow(ax, 8.77, 2.30, 8.77, 1.82)

ax.text(0.05, 0.55, "Every criterion is fixed before running; a negative result is reported with the same weight.",
        fontsize=8.2, color=GREY, style="italic", va="top")
ax.text(0.05, 0.35, "Source: LLMRouterBench, 2,435 queries, 5 datasets. All numbers traceable to runs_lrb/.",
        fontsize=8.2, color=GREY, style="italic", va="top")

fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_workflow.png"), dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)


# =====================================================================
# FIGURE 2 — system workflow for one query
# =====================================================================
HB = 0.70
fig, ax = plt.subplots(figsize=(8.2, 9.0))
ax.set_xlim(0, 8.2)
ax.set_ylim(0, 9.8)
ax.axis("off")

ax.text(0.05, 9.74, "SYSTEM WORKFLOW  |  what happens to one query", fontsize=12.5,
        fontweight="bold", color=NAVY, va="top")
ax.text(0.05, 9.50, "The agent does not change. The router decides before the expensive model is called.",
        fontsize=8.4, color=GREY, va="top")

# --- query
box(ax, 3.10, 8.62, 2.20, 0.58, "Query arrives", "from the agent", NAVY, PALE_NAVY, ts=9.8)
arrow(ax, 4.20, 8.60, 4.20, 8.30)

# --- gate
box(ax, 2.75, 7.58, 2.90, HB, "GATE  —  ~10 ms, CPU", "reads only the question",
    TEAL, PALE_TEAL, ts=10.2)

# --- branch arrows + labels
arrow(ax, 3.40, 7.56, 1.95, 7.24)
arrow(ax, 4.20, 7.56, 4.20, 7.24)
arrow(ax, 5.00, 7.56, 6.15, 7.24)
ax.text(2.35, 7.42, "easy", fontsize=8.4, color=TEAL, fontweight="bold", ha="center")
ax.text(4.30, 7.38, "hard", fontsize=8.4, color=AMBER, fontweight="bold", ha="left")
ax.text(5.90, 7.42, "unsure", fontsize=8.4, color=GREY, fontweight="bold", ha="center")

# --- first row
box(ax, 0.55, 6.50, 2.30, HB, "Small model", "answer returned", TEAL, PALE_TEAL, ts=9.8)
box(ax, 3.15, 6.50, 2.10, HB, "Large model", "answer returned", AMBER, PALE_AMBER, ts=9.8)
box(ax, 5.55, 6.50, 2.20, HB, "Cascade", "small model answers first", GREY, LIGHT, ts=9.8)

# --- cascade chain (right column)
arrow(ax, 6.65, 6.48, 6.65, 6.16)
box(ax, 5.45, 5.44, 2.40, HB, "13 features", "from its own answer", TEAL, PALE_TEAL, ts=9.8)
arrow(ax, 6.65, 5.42, 6.65, 5.10)
box(ax, 5.45, 4.38, 2.40, HB, "Score", "P(wrong) × P(right) / cost", TEAL, PALE_TEAL, ts=9.8)
arrow(ax, 6.65, 4.36, 6.65, 4.04)
box(ax, 5.45, 3.32, 2.40, HB, "Confident enough?", "threshold from training data", TEAL, PALE_TEAL, ts=9.4)

# keep (down) vs escalate (left)
arrow(ax, 6.65, 3.30, 6.65, 2.52)
ax.text(6.74, 2.95, "yes → keep", fontsize=7.8, color=TEAL, ha="left")
arrow(ax, 5.43, 3.66, 3.30, 3.66)
ax.text(4.85, 3.74, "no → escalate", fontsize=7.8, color=AMBER, ha="center")

# --- large model from "hard" (straight down) and from escalation (horizontal)
arrow(ax, 4.20, 6.48, 4.20, 2.52) if False else None
arrow(ax, 4.20, 6.48, 4.20, 2.52)
arrow(ax, 3.30, 3.66, 3.30, 2.52)
box(ax, 2.75, 1.80, 2.90, HB, "Large model (escalation)", "answer returned", AMBER, PALE_AMBER, ts=9.2)

# --- merge into the answer
arrow(ax, 1.70, 6.48, 1.70, 1.28)
arrow(ax, 4.20, 1.78, 4.20, 1.28)
arrow(ax, 6.65, 2.50, 6.65, 1.28)

box(ax, 1.05, 0.62, 5.95, 0.64, "Answer returned to the agent",
    "plus the cost, the decision, and whether the loss was certified", NAVY, PALE_NAVY, ts=9.8)

ax.text(0.05, 0.30, "Latency: ~10 ms at the gate. The cascade path waits for the small model, so it is bounded by a token cap and a timeout.",
        fontsize=7.8, color=GREY, style="italic", va="top")
ax.text(0.05, 0.12, "Before deployment the guarantee layer admits a threshold only if an upper confidence bound on the realised loss is within tolerance.",
        fontsize=7.8, color=GREY, style="italic", va="top")

fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_system.png"), dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("written: fig_workflow.png, fig_system.png")
