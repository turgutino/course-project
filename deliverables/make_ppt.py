"""Generates the 5-minute proposal-defence deck (.pptx): 9 main slides + 4 backup slides, 16:9.

Run:  python deliverables/make_ppt.py
Out:  deliverables/Slides_Turgut_Sofuyev.pptx

Narrative: problem -> the signal we found -> the price of using it (time, not money) -> the gate
that removes that price -> the evidence -> what we measured ourselves -> the plan -> closing.
Backup slides answer the four questions the committee is most likely to ask.

Every number comes from runs_lrb/ (see RESULTS_AT_A_GLANCE.md). Derived numbers are marked as such
in the speaker notes; nothing on the slides is invented.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Slides_Turgut_Sofuyev.pptx")

NAVY = RGBColor(0x1F, 0x2A, 0x44)
TEAL = RGBColor(0x0F, 0x7B, 0x6C)
AMBER = RGBColor(0xD9, 0x77, 0x06)
GREY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
LINE = RGBColor(0xE5, 0xE7, 0xEB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xC9, 0xD6, 0xE3)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def rect(s, l, t, w, h, fill, edge=None, edge_w=1.5):
    shp = s.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if edge is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = edge
        shp.line.width = Pt(edge_w)
    shp.shadow.inherit = False
    return shp


def text(s, l, t, w, h, runs, align=PP_ALIGN.LEFT, spacing=6, size=14, bold=False, color=None):
    """runs: string, tuple, or list of either. Tuple = (text, size, bold, [color], [italic])."""
    if isinstance(runs, str):
        runs = [runs]
    if isinstance(runs, tuple):
        runs = [runs]
    tf = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    first = True
    for spec in runs:
        if isinstance(spec, str):
            txt, sz, bd, col, italic = spec, size, bold, (color or NAVY), False
        else:
            txt, sz, bd = spec[0], spec[1], spec[2]
            col = spec[3] if len(spec) > 3 and spec[3] is not None else (color or NAVY)
            italic = spec[4] if len(spec) > 4 else False
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(spacing)
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(sz)
        r.font.bold = bd
        r.font.italic = italic
        r.font.color.rgb = col
        r.font.name = "Calibri"
    return tf


def header(s, title_text, sub=None):
    text(s, 0.8, 0.45, 11.9, 0.9, [(title_text, 29, True, NAVY)])
    rect(s, 0.8, 1.32, 1.5, 0.05, TEAL)
    if sub:
        text(s, 0.8, 1.45, 11.9, 0.5, [(sub, 14, False, GREY)])


def kpi(s, l, t, value, label, color, w=3.7, vsize=42):
    text(s, l, t, w, 1.0, [(value, vsize, True, color)], PP_ALIGN.CENTER, 0)
    text(s, l, t + 0.9, w, 1.0, [(label, 12.5, False, GREY)], PP_ALIGN.CENTER, 2)


def footer(s, n):
    text(s, 11.5, 6.95, 1.5, 0.35, [(str(n), 11, False, GREY)], PP_ALIGN.RIGHT, 0)


# ============================================================ 1 — TITLE
s = slide()
rect(s, 0, 0, 13.333, 3.05, NAVY)
text(s, 0.9, 0.55, 11.6, 0.4, [("THESIS PROPOSAL   ·   BEIJING UNIVERSITY OF CHEMICAL TECHNOLOGY", 13, True, RGBColor(0x9C, 0xD3, 0xCB))])
text(s, 0.9, 1.05, 11.6, 1.5, [("Calibrated and Cost-Aware Routing\nfor Large Language Models", 33, True, WHITE)], spacing=0)
text(s, 0.9, 2.35, 11.6, 0.5, [("Measuring, calibrating and certifying the accuracy cost of routing", 16, False, PALE)])
text(s, 0.9, 3.55, 11.6, 0.5, [("Turgut Sofuyev", 24, True, NAVY)])
text(s, 0.9, 4.05, 11.6, 0.8, [
    ("Supervisor:  Prof. Ruirui Li", 15, False, GREY),
    ("Date:  20 November 2026", 15, False, GREY),
])
rect(s, 0.9, 5.25, 1.9, 0.06, TEAL)
text(s, 0.9, 5.5, 11.6, 1.2, [("“Most routers pick a model.\nThis one proves the choice is safe.”", 21, False, TEAL, True)], spacing=0)

# ============================================================ 2 — PROBLEM
s = slide()
header(s, "Most requests do not need the largest model",
       "Coding agents are used for far more than hard tasks")

text(s, 0.9, 2.1, 6.0, 0.4, [("A small model answers these correctly", 14, True, TEAL)])
rect(s, 0.9, 2.5, 7.8, 0.7, TEAL)
text(s, 1.05, 2.6, 3.0, 0.5, [("68%", 24, True, WHITE)])
rect(s, 8.7, 2.5, 3.7, 0.7, LIGHT, GREY, 1)
text(s, 8.75, 2.55, 3.65, 0.62, [("32% wrong — 20.3 fixed by the large model,\n11.7 wrong for both", 9.5, False, GREY)], PP_ALIGN.CENTER)

text(s, 0.9, 3.45, 11.8, 0.5, [("In a fixed-model setup, every request goes to the same top model — a chat message, a one-line edit, or a full refactor.", 15.5, False, NAVY)])
rect(s, 0.9, 4.25, 11.5, 0.03, LINE)
text(s, 0.9, 4.5, 11.5, 1.5, [
    ("Choosing the model by hand is possible.", 17, True, NAVY),
    ("But nobody does it: it costs attention, and you must know in advance how hard the request is.", 17, False, GREY),
], spacing=8)
text(s, 0.9, 6.1, 11.5, 0.5, [("Question: can this decision be made automatically, per request?", 17, True, AMBER)])
text(s, 0.9, 6.75, 8.5, 0.4, [("Measured on 2,435 benchmark queries, 5 datasets (LLMRouterBench).", 10, False, GREY, True)])
footer(s, 2)

# ============================================================ 3 — THE SIGNAL
s = slide()
header(s, "The cheap model already knows when it is unsure",
       "It writes the answer — and reports a probability for every token")

tokens = [("the", "0.98", TEAL), ("proof", "0.94", TEAL), ("follows", "0.61", AMBER), ("from", "0.12", AMBER)]
x = 0.9
for tok, p, col in tokens:
    rect(s, x, 2.15, 2.35, 0.8, LIGHT, col, 1.5)
    text(s, x, 2.25, 2.35, 0.5, [(tok, 20, True, NAVY)], PP_ALIGN.CENTER)
    text(s, x, 2.62, 2.35, 0.4, [(p, 14, True, col)], PP_ALIGN.CENTER)
    x += 2.55
text(s, 9.9, 2.35, 2.6, 0.5, [("illustrative", 9, False, GREY, True)])

text(s, 0.9, 3.2, 11.5, 0.5, [("Later tokens carry the conclusion — when they are uncertain, the answer is more likely wrong.", 15, False, GREY)])

kpi(s, 0.9, 4.0, "0.85", "AUROC of the confidence features alone\n(answer length alone: 0.79 · task type alone: 0.52)", NAVY, 6.2)
kpi(s, 7.3, 4.0, "0 extra\ncalls", "no additional generation;\none scoring pass at most", TEAL, 4.2, 34)

text(s, 0.9, 6.4, 11.5, 0.5, [("No extra generation call, and no labels at inference — the probabilities come with the answer.", 13.5, True, AMBER)])
footer(s, 3)

# ============================================================ 4 — THE PRICE
s = slide()
header(s, "The cascade saves money, but costs time",
       "The small model must finish before we know whether we trust it")

# flow
rect(s, 0.9, 2.15, 2.2, 0.75, NAVY)
text(s, 0.9, 2.3, 2.2, 0.5, [("1,000 requests", 14, True, WHITE)], PP_ALIGN.CENTER)

for top, fill, label in ((1.95, TEAL, "≈ 510 confident  →  keep the answer"),
                         (2.75, AMBER, "≈ 490 unsure  →  escalate")):
    arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(3.2), Inches(top + 0.19),
                               Inches(0.45), Inches(0.36))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = GREY
    arrow.line.fill.background()
    arrow.shadow.inherit = False
    rect(s, 3.8, top, 6.7, 0.62, fill)
    text(s, 3.8, top + 0.15, 6.7, 0.4, [(label, 14, True, WHITE)], PP_ALIGN.CENTER)

rect(s, 0.9, 3.45, 11.5, 0.03, LINE)

kpi(s, 0.9, 3.7, "52%", "of the always-large cost\n(47.8% saved)", TEAL, 3.7)
kpi(s, 4.8, 3.7, "3.4%", "extra spent on each\nescalated request", NAVY, 3.7)
kpi(s, 8.7, 3.7, "8,500", "tokens the small model writes,\non average, before we know", AMBER, 3.9)

text(s, 0.9, 6.35, 11.5, 0.5, [("Money is fine. Time is the real price.", 17, True, AMBER)])
footer(s, 4)

# ============================================================ 5 — THE GATE
s = slide()
header(s, "So we decide before we pay",
       "A small model of our own reads only the question — 10 ms, no generation")

rect(s, 0.9, 2.05, 11.5, 1.25, LIGHT, TEAL, 2)
text(s, 1.1, 2.15, 11.1, 1.0, [
    ("question  →  GATE  →  easy / hard / unsure", 20, True, NAVY),
    ("easy → small model      hard → large model      unsure → cascade", 14, False, GREY),
], spacing=6)

kpi(s, 0.9, 3.6, "10 ms", "per decision,\nCPU only", TEAL, 3.7)
kpi(s, 4.8, 3.6, "15,541", "labelled queries\n(22 datasets)", NAVY, 3.7)
kpi(s, 8.7, 3.6, "0.68", "AUROC today — weaker than the post-answer\nsignal (0.85); the trained gate targets ≥ 0.70", AMBER, 3.9)

text(s, 0.9, 5.55, 11.5, 1.2, [
    ("It is not more accurate. It is faster, and it avoids paying for answers we would throw away.", 15, True, NAVY),
    ("Only the unsure middle enters the cascade — so both the waiting and the double payment shrink.", 14, False, GREY),
], spacing=7)
footer(s, 5)

# ============================================================ 6 — EVIDENCE
s = slide()
header(s, "Measured, not estimated", "2,435 queries · 5 benchmarks · thresholds chosen on training data only")

kpi(s, 0.75, 2.05, "47.8%", "cost saved at a 5-point\naccuracy loss (held-out)", TEAL, 3.8, 44)
kpi(s, 4.75, 2.05, "36.4%", "saved with a finite-sample\nguarantee · 0 violations", AMBER, 3.8, 44)
kpi(s, 8.75, 2.05, "44", "unit tests · four packaged\ncommands reproduce exactly", NAVY, 3.8, 44)

rect(s, 0.9, 3.9, 11.5, 0.03, LINE)
text(s, 0.9, 4.1, 11.5, 2.0, [
    ("•  Ranking by “will it fail”: 34.0%   →   by gain per unit cost: 47.8%   (+13.8 points)", 13, False, NAVY),
    ("•  Four other expensive models: 58–78% at 5 points (with gpt-5 itself: 47.8%)", 13, False, NAVY),
    ("•  Holds across 20 cheap/expensive model pairs with a real price gap: 40–75% at 5 points", 13, False, NAVY),
], spacing=8)
footer(s, 6)

# ============================================================ 7 — HONEST LIMITS
s = slide()
header(s, "What we measured ourselves", "Three findings that bound the claim — and that we will report")

items = [
    ("At a loose tolerance, the task type does most of the work.",
     "Knowing only which dataset a query comes from already saves 47.9% at 5 points. Our signal adds +7.4 points at 1 point, and inside one task type the saving reaches 51–54%.", TEAL),
    ("A threshold tuned on one task type fails on another.",
     "On a new task type it loses 6.3 / 8.5 points for targets of 2 / 5. About 25 labelled queries bring it back only roughly.", NAVY),
    ("If the small model is not much cheaper, do not cascade.",
     "At ten times the small model's price the cascade saves only 17%, while a router that decides before answering keeps 35%.", AMBER),
]
top = 2.0
for head, body, col in items:
    rect(s, 0.9, top + 0.05, 0.09, 1.1, col)
    text(s, 1.2, top, 11.2, 1.25, [(head, 16, True, NAVY), (body, 12.5, False, GREY)], spacing=4)
    top += 1.45
footer(s, 7)

# ============================================================ 8 — WHAT WE DELIVER
s = slide()
header(s, "What we will deliver — and how it will be used",
       "A proxy between the agent and the models; the target interface is one environment variable")

# left: deliverables
rect(s, 0.82, 2.45, 5.75, 2.03, LIGHT, TEAL, 2)
text(s, 1.12, 2.64, 5.4, 0.4, [("WHAT WE WILL DELIVER", 13, True, TEAL)])
text(s, 0.93, 3.14, 5.4, 2.0, [
    ("①  Gate model — 25 MB, ships inside the package, runs on CPU", 13, False, NAVY),
    ("②  Router library — calibrate, certify, log every decision", 13, False, NAVY),
    ("③  Proxy server — OpenAI- and Anthropic-compatible, runs locally", 13, False, NAVY),
], spacing=14)

# right: usage
rect(s, 6.83, 2.45, 5.70, 2.03, LIGHT, NAVY, 2)
text(s, 7.21, 2.59, 5.3, 0.4, [("HOW IT WILL BE USED", 13, True, NAVY)])
text(s, 7.05, 2.93, 5.3, 2.0, [
    ("1.  pip install llm-router", 13, False, NAVY),
    ("2.  routerkit calibrate   (20 min, automatic)", 13, False, NAVY),
    ("3.  export ANTHROPIC_BASE_URL=http://localhost:8000", 12, False, NAVY),
    ("→  the agent runs unchanged", 13, True, TEAL),
], spacing=12)

text(s, 0.85, 4.62, 11.7, 0.45, [("You provide the models — a hosted API, an existing Ollama, or an explicit local download.", 13, False, GREY, True)])

text(s, 0.85, 5.17, 11.7, 1.3, [
    ("Gate latency: about 10 ms; the unsure bucket is bounded by a token cap and a timeout.", 14, False, NAVY),
    ("Target outcome: the same agent, roughly half the cost, with the accuracy loss certified before deployment.", 14, True, AMBER),
], spacing=8)
footer(s, 8)

# ============================================================ 9 — PLAN
s = slide()
header(s, "Plan: from now to the final submission", "Every step has a pre-registered success criterion")

phases = [
    ("PHASE 1", "Train the gate model\n(15,541 labelled queries)\n+ second cheap model", "Gate AUROC ≥ 0.70\nSecond model AUROC ≥ 0.80\nSaving reproduced"),
    ("PHASE 2", "Proxy server\n+ real backends\n+ GEPA pilot", "Works with one\nenvironment variable"),
    ("PHASE 3", "Second benchmark\n+ transfer study\n+ policy-aware calibration", "Generalises, or is\nshown not to"),
    ("FINAL", "Thesis writing\n+ defence", "Submission"),
]
left = 0.75
for label, work, crit in phases:
    rect(s, left, 2.0, 2.9, 0.5, NAVY)
    text(s, left, 2.08, 2.9, 0.4, [(label, 14, True, WHITE)], PP_ALIGN.CENTER)
    text(s, left + 0.08, 2.62, 2.75, 1.2, work.split("\n"), PP_ALIGN.CENTER, 2, 12.5)
    text(s, left + 0.08, 3.8, 2.75, 1.0, [(c, 11, False, GREY) for c in crit.split("\n")], PP_ALIGN.CENTER, 2)
    left += 3.15

rect(s, 0.75, 5.0, 11.85, 0.03, LINE)
text(s, 0.85, 5.2, 11.7, 1.5, [
    ("•  Existing: 10,500 lines of code · 44 tests · 69 result files · 6 chapter drafts · 78 sources", 14, False, NAVY),
], spacing=7)
footer(s, 9)

# ============================================================ 9 — CLOSING
s = slide()
rect(s, 0, 0, 13.333, 7.5, NAVY)
text(s, 1.0, 1.5, 11.3, 0.5, [("WHAT WE ARE REALLY BUILDING", 16, True, RGBColor(0x9C, 0xD3, 0xCB))])
text(s, 1.0, 2.2, 11.3, 2.6, [("Not a router that says “trust me”.\nA router that says: here is the number,\nhere is the confidence — and if I cannot\ncertify it, I refuse.", 29, True, WHITE)], spacing=2)
rect(s, 1.0, 5.35, 1.9, 0.06, TEAL)
text(s, 1.0, 5.6, 11.3, 0.5, [("Turgut Sofuyev   ·   Prof. Ruirui Li   ·   20 November 2026", 13, False, PALE)])

# ============================================================ B1
s = slide()
header(s, "Backup 1 — Method reference", "Everything needed to answer a method question in one place")

# ---------- left: the six whole-answer features
text(s, 0.65, 1.85, 6.2, 0.32, [("1–6", 11.5, True, TEAL)])
left_rows = [
    ("mean_lp",         "−0.42", "overall confidence"),
    ("min_lp",          "−8.1",  "one catastrophic token"),
    ("p05_lp",          "−3.2",  "the worst 5% — not one token"),
    ("frac_p_lt_half",  "0.11",  "how often it hesitated (p < 0.5)"),
    ("mean_ent",        "0.85",  "spread across the options"),
    ("mean_margin",     "0.61",  "how close the runner-up was"),
]
y = 2.2
for name, val, why in left_rows:
    text(s, 0.65, y, 2.0, 0.3, [(name, 10.5, True, NAVY)])
    text(s, 2.6, y, 0.7, 0.3, [(val, 10.5, False, AMBER)])
    text(s, 3.35, y, 3.5, 0.3, [(why, 10.5, False, GREY)])
    y += 0.38

rect(s, 0.65, 4.55, 6.2, 0.02, LINE)
text(s, 0.65, 4.7, 6.2, 0.3, [("WHY ALL THIRTEEN — ablation (Q3, AUROC for “small model wrong”)", 10.5, True, NAVY)])
text(s, 0.65, 5.05, 6.2, 1.5, [
    ("all 13:  0.851", 10.5, False, NAVY),
    ("whole answer only:  0.806", 10.5, False, GREY),
    ("truncated flag alone:  0.756   ·   entropy only:  0.729", 10.5, False, GREY),
    ("margin only:  0.710   ·   last-256 only:  0.711", 10.5, False, GREY),
], spacing=3)
text(s, 0.65, 6.55, 6.2, 0.3, [("None alone reaches 0.85 — each catches something different.", 10.5, True, AMBER)])

# ---------- right: tail features, flag, then the other components
text(s, 7.15, 1.85, 5.6, 0.32, [("7–12  ·  THE LAST 256 TOKENS", 11.5, True, TEAL)])
text(s, 7.15, 2.2, 5.6, 0.8, [
    ("The same six features, recomputed on the last 256 tokens.", 10.5, False, NAVY),
    ("The conclusion sits at the end: the tail can be confident while the middle was not, and the reverse.", 10.5, False, GREY),
], spacing=4)

text(s, 7.15, 3.25, 5.6, 0.32, [("13  ·  FLAG", 11.5, True, TEAL)])
text(s, 7.15, 3.6, 5.6, 0.5, [
    ("truncated  (0 / 1)  —  the model ran out of room and never finished thinking", 10.5, False, NAVY),
], spacing=3)

rect(s, 7.15, 4.15, 5.6, 0.02, LINE)
text(s, 7.15, 4.28, 5.6, 0.32, [("THE OTHER FOUR COMPONENTS", 11.5, True, TEAL)])
text(s, 7.15, 4.62, 5.6, 2.3, [
    ("Estimates:  logistic P(small wrong) · ridge predicted large-model cost · logistic P(large right | small wrong)", 10, False, NAVY),
    ("Ranking:  score = P(wrong) × P(large right | wrong) / predicted cost", 10, False, NAVY),
    ("Gate:  encoder 22–44M, ~25 MB int8, query only, ~10 ms, trained on 15,541 labelled queries", 10, False, NAVY),
    ("Thresholds:  training data only, out-of-fold, fixed-sequence from most conservative to cheapest", 10, False, NAVY),
    ("Source of the 13 features: the small model re-reads its own recorded answer (teacher forcing).", 10, False, GREY, True),
], spacing=6)
footer(s, "B1")

# ============================================================ B2
s = slide()
header(s, "Backup 2 — Guarantee reference", "What is certified, how, at what price, and what it does not cover")

# ---------------- left column
text(s, 0.65, 1.8, 6.2, 0.3, [("WHAT IS CERTIFIED", 11.5, True, TEAL)])
text(s, 0.65, 2.13, 6.2, 1.2, [
    ("Per-query loss:  d = s_large − s_policy", 10.5, True, NAVY),
    ("positive = accuracy lost versus always calling the large model; negative = gained", 10, False, GREY),
    ("Statement:  E[d] ≤ tolerance  with probability at least 1 − δ,  δ = 0.1", 10.5, True, NAVY),
], spacing=3)

text(s, 0.65, 3.15, 6.2, 0.3, [("HOW A THRESHOLD IS ADMITTED", 11.5, True, TEAL)])
text(s, 0.65, 3.48, 6.2, 0.8, [
    ("An upper confidence bound on E[d] must be at most the tolerance — not the sample mean.", 10.5, False, NAVY),
    ("So the bound is a mean plus a margin that grows when the sample is small or the losses vary.", 10, False, GREY),
], spacing=3)

text(s, 0.65, 4.35, 6.2, 0.3, [("THE TWO BOUNDS", 11.5, True, TEAL)])
text(s, 0.65, 4.68, 6.2, 0.8, [
    ("Empirical Bernstein — classic, conservative.", 10.5, False, NAVY),
    ("Betting bound (Waudby-Smith & Ramdas) — a plug-in bet with the losses permuted by a fixed seed; tighter, order matters.", 10, False, GREY),
], spacing=3)

text(s, 0.65, 5.55, 6.2, 0.3, [("HOW THE THRESHOLD IS SELECTED", 11.5, True, TEAL)])
text(s, 0.65, 5.88, 6.2, 1.0, [
    ("Fixed-sequence testing: walk from the most conservative candidate to the cheapest, stop at the first failure.", 10.5, False, NAVY),
    ("Valid without a union bound over thresholds. A union-bound variant saves 2–4 points less (30.5% vs 34.8% at 5 points).", 10, False, GREY),
], spacing=3)

# ---------------- right column
text(s, 7.05, 1.8, 5.7, 0.3, [("GUARANTEED SAVING — 0 violations in every cell", 11.5, True, TEAL)])
text(s, 7.05, 2.15, 5.7, 1.6, [
    ("calibration queries:        400        800      ~1,900", 10, True, GREY),
    ("1-point target                0.0%       4.8%       7.7%", 10.5, False, NAVY),
    ("2-point target                9.7%     13.8%     16.3%", 10.5, False, NAVY),
    ("5-point target              29.8%     30.8%     36.4%", 10.5, True, NAVY),
    ("8-bet variant, same protocol:  0.0 / 2.8 / 6.3  ·  6.7 / 10.1 / 14.8  ·  25.0 / 27.9 / 34.8", 9.5, False, GREY),
], spacing=3)

text(s, 7.05, 3.85, 5.7, 0.3, [("WHAT IT COSTS", 11.5, True, TEAL)])
text(s, 7.05, 4.18, 5.7, 0.8, [
    ("10–15 points of saving, and 400–800 labelled queries in-distribution.", 10.5, False, NAVY),
    ("A new task type needs 400–600 labelled queries and saves 13–21% at 5 points.", 10, False, GREY),
], spacing=3)

text(s, 7.05, 5.0, 5.7, 0.3, [("WHAT IT DOES NOT COVER", 11.5, True, AMBER)])
text(s, 7.05, 5.33, 5.7, 1.1, [
    ("· i.i.d. calibration losses — the dependence from cross-fitted scores is not covered", 10, False, NAVY),
    ("· distribution shift without recalibration", 10, False, NAVY),
    ("· the average over all queries, not each task type separately", 10, True, NAVY),
], spacing=3)

text(s, 7.05, 6.45, 5.7, 0.6, [
    ("Prior art: BARGAIN (2025), Basu (2026). Our part is the application and the measured calibration budget.", 10, True, AMBER),
], spacing=2)
footer(s, "B2")

# ============================================================ B3
s = slide()
header(s, "Backup 3 — “Does Claude Code not already do this?”",
       "Claude Code has three switching mechanisms; none of them is cost-aware routing")
rows = [
    ("opusplan", "Opus while planning, Sonnet for execution", "phase-based"),
    ("Fallback chains", "switch when the model is overloaded or unavailable", "availability"),
    ("Automatic fallback", "switch when a safety classifier flags the request", "safety"),
]
top = 2.05
for name, what, kind in rows:
    rect(s, 0.9, top, 2.9, 0.75, LIGHT, NAVY)
    text(s, 0.95, top + 0.2, 2.8, 0.4, [(name, 13, True, NAVY)], PP_ALIGN.CENTER)
    text(s, 4.0, top + 0.18, 6.3, 0.5, [(what, 13, False, NAVY)])
    text(s, 10.5, top + 0.2, 2.0, 0.4, [(kind, 12, True, GREY)], PP_ALIGN.RIGHT)
    top += 0.95
text(s, 0.9, 5.1, 11.6, 1.4, [
    ("None of them decides per query from expected cost against measured accuracy, calibrates on the customer's data, "
     "or certifies the accuracy loss.", 14.5, True, AMBER),
    ("Our layer is complementary: it works with any models, including a local one.", 13.5, False, GREY),
], spacing=8)
footer(s, "B3")

# ============================================================ B4
s = slide()
header(s, "Backup 4 — How we differ from existing routers", "Read status of every source is recorded in literature/INDEX.md")
rows = [
    ("RouteLLM (2024)", "query-only router, preference labels", "no cost model, no guarantee"),
    ("FrugalGPT (2023)", "cascade with a learned scorer", "no calibration layer, no guarantee"),
    ("Hybrid LLM (2024)", "encoder router on quality gaps", "no post-answer signal"),
    ("UCCI (2026)", "isotonic calibration + cost-optimal threshold", "single task, in-sample ECE, no guarantee"),
    ("Conformal Cascade (2026)", "conformal set size as deferral", "16 samples per tier, MCQ only"),
    ("BARGAIN (2025)", "betting-test threshold guarantee", "classification, no cost-aware ranking"),
    ("Bouchard (2026)", "benefit-trained escalation scores", "no division by cost, no guarantee"),
]
top = 1.8
for name, what, gap in rows:
    text(s, 0.9, top, 3.2, 0.4, [(name, 12, True, NAVY)])
    text(s, 4.1, top, 4.6, 0.4, [(what, 12, False, NAVY)])
    text(s, 8.8, top, 3.8, 0.4, [(gap, 11, False, GREY)])
    rect(s, 0.9, top + 0.4, 11.6, 0.02, LINE)
    top += 0.6
text(s, 0.9, 6.25, 11.6, 0.8, [("We combine the signal, the cost-aware ranking, the honest protocol and the certificate — "
                                 "and measure where it breaks. No claim of a new algorithm.", 12.5, True, AMBER)])
footer(s, "B4")

# ============================================================ B5
s = slide()
header(s, "Backup 5 — Correct is not the same as fully correct",
       "ArenaHard is scored 0 / 0.5 / 1 — wrong, partial, correct — so the gap can be measured")

# ---------------- left: the measurement
text(s, 0.65, 1.82, 6.3, 0.32, [("MEASURED ON OUR OWN DATA", 11.5, True, TEAL)])
text(s, 0.65, 2.14, 6.3, 0.6, [
    ("1,500 ArenaHard model pairs; in 400 of them both models score at least 0.5.", 10, False, GREY),
    ("Among those 400:", 10, False, GREY),
], spacing=3)

rows = [
    ("both fully correct  (1.0 / 1.0)", "208", "52.0%", GREY),
    ("large fully correct, small partial  (1.0 / 0.5)", "102", "25.5%", AMBER),
    ("both partial  (0.5 / 0.5)", "56", "14.0%", GREY),
    ("small fully correct, large partial  (0.5 / 1.0)", "34", "8.5%", TEAL),
]
y = 2.95
for label, n, pct, col in rows:
    text(s, 0.65, y, 4.6, 0.32, [(label, 9.5, False, NAVY)])
    text(s, 5.35, y, 0.7, 0.32, [(n, 10, True, NAVY)], PP_ALIGN.RIGHT)
    text(s, 6.15, y, 0.8, 0.32, [(pct, 10, True, col)], PP_ALIGN.RIGHT)
    y += 0.38

rect(s, 0.65, 4.55, 6.3, 0.02, LINE)
text(s, 0.65, 4.68, 6.3, 1.4, [
    ("A query can be answered correctly and still be answered only partly.", 11, True, AMBER),
    ("When both models pass, the large model is fully correct and the small one only", 11, True, AMBER),
    ("partial three times as often as the reverse — 102 against 34, in 400 pairs.", 11, True, AMBER),
], spacing=2)

# ---------------- right
text(s, 7.1, 1.82, 5.6, 0.32, [("WHY THE MAIN RESULTS STAY BINARY", 11.5, True, TEAL)])
text(s, 7.1, 2.14, 5.6, 2.0, [
    ("· the certificate needs a bounded per-query loss d in {-1, 0, 1}; a 0/0.5/1 score is not a tolerance", 9.5, False, NAVY),
    ("· ArenaHard is the only family with partial scores, and 1,500 pairs is not enough to certify a threshold", 9.5, False, NAVY),
    ("· judge scores carry label noise: the Unsolvability Ceiling reports 10.9 to 23.8 points of judge / exact-match disagreement on MMLU", 9.5, False, NAVY),
], spacing=5)

rect(s, 7.1, 4.25, 5.6, 0.02, LINE)

text(s, 7.1, 4.38, 5.6, 0.32, [("WHAT EXTENDING IT WOULD REQUIRE", 11.5, True, TEAL)])
text(s, 7.1, 4.70, 5.6, 1.6, [
    ("· a rubric or a reliable judge, and a tolerance stated on quality rather than on accuracy", 9.5, False, NAVY),
    ("· preference-style labels — RouteLLM already does this, so it is an extension, not a new direction", 9.5, False, NAVY),
    ("· a guarantee on a graded target: the betting bound applies to any bounded loss, so it would carry over", 9.5, False, NAVY),
], spacing=5)

text(s, 7.1, 6.45, 5.6, 0.5, [
    ("We measured the effect. We do not claim to certify it.", 11, True, AMBER),
], spacing=2)
footer(s, "B5")

prs.save(OUT)
print("written:", OUT, "| slides:", len(prs.slides._sldIdLst))
