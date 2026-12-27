"""Generates the thesis proposal (.docx) in the six-section opening-report structure.

Run:  python deliverables/make_proposal.py
Out:  deliverables/Proposal_Turgut_Sofuyev.docx

Structure follows the Chinese opening-report example supplied by the faculty
(background/significance; related work; main content and problems; method and implementation;
schedule; references), plus a status block on page 1 and a closing "what this does and does not
claim" section.

Every number is from runs_lrb/ or runs_e0/ (see RESULTS_AT_A_GLANCE.md) and matches the slides.
Text is English (project rule).
"""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Proposal_Turgut_Sofuyev.docx")

NAVY = RGBColor(0x1F, 0x2A, 0x44)
TEAL = RGBColor(0x0F, 0x7B, 0x6C)
AMBER = RGBColor(0xC2, 0x41, 0x0C)
GREY = RGBColor(0x6B, 0x72, 0x80)

doc = Document()

for section in doc.sections:
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.2)

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)
style.paragraph_format.line_spacing = 1.22
style.paragraph_format.space_after = Pt(6)


# ------------------------------------------------------------------ helpers
def H1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(15)
    r.font.color.rgb = NAVY
    p.paragraph_format.keep_with_next = True
    return p


def H2(text, color=TEAL):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = color
    p.paragraph_format.keep_with_next = True
    return p


def P(text, bold_lead=None, italic=False, size=10.5, color=None, after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
        r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    r = p.add_run(text)
    r.italic = italic
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    return p


def BUL(text, bold_lead=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
        r.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    return p


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def TABLE(headers, rows, widths, header_fill="1F2A44", zebra="F3F4F6", size=9):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, name in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        r = p.add_run(name)
        r.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(hdr[i], header_fill)
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(value))
            r.font.size = Pt(size)
            if k % 2 == 1:
                shade(cells[i], zebra)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
    for row in list(t.rows)[:-1]:
        for cell in row.cells:
            for par in cell.paragraphs:
                par.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def FIGURE(path, width_cm, caption):
    """Image and caption live in ONE paragraph, separated by a line break, so they can never be
    split across a page boundary."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(10)
    p.add_run().add_picture(path, width=Cm(width_cm))
    brk = p.add_run()
    brk.add_break()
    r = p.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY


def page_field(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin); run._r.append(instr); run._r.append(fld_end)
    run.font.size = Pt(8)


# footer on every page
footer = doc.sections[0].footer
fp = footer.paragraphs[0]
fp.text = ""
fp.style = doc.styles["Normal"]   # drop the Footer style's own centre/right tab stops
fp.paragraph_format.tab_stops.add_tab_stop(Cm(16.2), WD_TAB_ALIGNMENT.RIGHT)
r = fp.add_run("CALIBRATED AND COST-AWARE ROUTING  |  PROPOSAL\t")
r.font.size = Pt(8)
r.font.color.rgb = GREY
page_field(fp)

# ============================================================ PAGE 1 — TITLE
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(2)
r = p.add_run("Beijing University of Chemical Technology  ·  Bachelor Thesis Proposal")
r.font.size = Pt(9.5)
r.font.color.rgb = GREY

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(14)
p.paragraph_format.space_after = Pt(4)
r = p.add_run("Calibrated and Cost-Aware Routing\nfor Large Language Models")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = NAVY

P("Working title: calibrated and cost-aware routing for large language models, with a certified "
  "bound on the accuracy loss.",
  italic=True, size=9.5, color=GREY, after=2)
P("Plain-English meaning: use the model's own confidence to send easy requests to a cheap model and "
  "hard ones to an expensive model, with a measured limit on how much accuracy is lost.",
  italic=True, size=9.5, color=GREY, after=10)

TABLE(["Student details", "Confirmed"],
      [["Name / student number", "Turgut Sofuyev  /  2023150014"],
       ["University / programme", "Beijing University of Chemical Technology  /  Computer Science"],
       ["Supervisor / proposal date", "Prof. Ruirui Li  /  20 November 2026"]],
      widths=[6.0, 10.4], size=9.5)

P(" The data checks, the signal measurement and a tested software package are in place. Still open: "
  "the gate model, the proxy server, the second small model, and any labels for a task type the "
  "benchmark does not already cover. The official title still has to be confirmed by the faculty; the "
  "student details above are filled in.", bold_lead="Proposal status.", size=10)

# ============================================================ 1
H1("1. Background and purpose")
P("A flagship model and a small open model do not cost the same. In the benchmark used here, one call "
  "to gpt-5 costs about thirty times as much as one call to Qwen3-8B, an open 8-billion-parameter "
  "reasoning model that costs 3.4% of the flagship per query. The small model answers 68.0% of the "
  "queries correctly and the flagship 85.7%, so the small model is wrong on 32.0% of queries. Of "
  "those 32.0 points, the flagship fixes 20.3; on the remaining 11.7 both models are wrong.")
P("Most requests are not hard. In a coding-agent setting the same model is asked to explain a line, "
  "to make a one-line edit, and to refactor a service. The decision about which model to use has to be "
  "made before the answer exists, and that is the difficulty: the text of a request does not reliably "
  "reveal whether a small model will fail on it. Routers that look only at the query have plateaued - "
  "twenty-one routing methods on five benchmarks fall within about one accuracy point of each other "
  "and 10-30 points below the per-query oracle [15].")
P("This project takes a different input. A small gate model reads the query - and nothing else - and "
  "assigns it to one of three paths: the small model answers directly, the large model answers "
  "directly, or the request enters a cascade. For requests on the cascade path the small model answers "
  "first; its own token probabilities are read from that answer; a calibrated score estimates the "
  "probability that the answer is wrong; and a cost-aware ranking decides whether escalation is worth "
  "its cost. Around that rule sits the project-specific contribution: the system measures its "
  "own accuracy loss, certifies it with a finite-sample bound on the expected loss, and refuses to "
  "route when the available data cannot support the statement.")

H2("Aim")
P("Build and evaluate a routing layer that keeps the accuracy of always calling the expensive model "
  "within a stated tolerance while reducing cost, and that states before deployment how much accuracy "
  "it will lose and how much cost it will save - with a statistical guarantee - on the user's own "
  "labelled data.")

H2("Why it matters")
P("The value is not a new router. Several exist, and most of them work. The value is that the "
  "operating point becomes measurable and auditable: a deployment team can state a tolerance, obtain "
  "a certified threshold, and know when the certificate cannot be given. The wider contribution is "
  "evidence on where this kind of routing actually works, measured honestly: at tight tolerances and "
  "inside a task type it helps, and at loose tolerances most of the saving is the task type itself.")

H2("What is already done")
BUL("A signal measurement: the small model's own token probabilities predict its errors with AUROC "
    "0.85, against 0.79 for answer length and 0.52 for the task type alone.")
BUL("An honest evaluation: thresholds chosen on training data only, realised numbers reported on "
    "held-out folds over five seeds.")
BUL("A certified threshold: a finite-sample upper confidence bound on the expected accuracy loss, "
    "with zero observed violations in every run, and a measured calibration budget of 400-800 "
    "labelled queries (in-distribution).")
BUL("A tested package: 44 unit tests, and four packaged commands that reproduce their stored tables "
    "line by line.")
BUL("Drafts of six thesis chapters and a literature base of 78 sources with their read status.")

# ============================================================ 2
H1("2. Related work")
P("Routing and cascading. FrugalGPT [1] introduced the cascade with a learned reliability score; "
  "Hybrid LLM [2] and RouteLLM [3] train query-only routers; AutoMix [4] adds self-verification. "
  "Dekoninck et al. [5] unify routing and cascading as one optimisation and show that the quality "
  "estimator, not the architecture, is the critical factor. Bouchard [6] shows that a third tier "
  "rarely adds accuracy and introduces scores trained to predict the benefit of escalation.")
P("Confidence and calibration. UCCI [7] calibrates token-margin uncertainty with isotonic regression "
  "and chooses a cost-optimal threshold, reporting calibration error on its own calibration set. "
  "CAUC [8] uses temperature scaling; Chuang et al. [9] compare eight uncertainty estimators and find "
  "probes and perplexity strongest. RouterXBench [10] reports output-probability signals near chance "
  "on open-ended tasks, which our setting does not reproduce: with a reasoning model and long outputs "
  "the same family of features reaches AUROC 0.85.")
P("Statistical guarantees. Conformal Cascade [11], CP-Router [12] and RACER [13] give "
  "distribution-free deferral guarantees; BARGAIN [14] selects cascade thresholds with a betting test "
  "and adaptive sampling. StartLux [22] shows that calibration established on individual predictions "
  "does not survive selection, and proposes policy-aware recalibration. Our guarantee is an "
  "application of these techniques to the expected accuracy loss of a cost-aware cascade, with a "
  "measurement of the calibration budget that it requires. The proposal cites 22 of the 78 sources "
  "in its literature base; the remainder are recorded with their read status in the project index.")
P("Commercial agents. Today's coding agents already support several forms of model switching. Claude "
  "Code, for example, offers phase-based model selection (a stronger model while planning, a cheaper "
  "one while executing), fallback when a model is unavailable or overloaded, and safety-triggered "
  "fallback [23]. These mechanisms serve different operational purposes. The system proposed here "
  "addresses a different objective: choosing a model per query from predicted reliability and expected "
  "cost, while providing a finite-sample bound on the expected accuracy loss. It is complementary to "
  "agent-level switching and works with both hosted and local models.")
P("Evaluation. LLMRouterBench [16], RouterBench [17], Routing Collapse [18], the Unsolvability "
  "Ceiling [19], the Routing Plateau [15] and Opportunity Is Not Realizability [20] show that many "
  "routers do not beat the best single model, that oracle headroom is not realisable, and that the "
  "task type explains much of the routing gap. The protocol in this proposal follows their "
  "recommendations: cross-fitted scores, thresholds chosen on training data, realised held-out "
  "numbers, and a task-only baseline.")

H2("Research questions")
P("RQ1. Does the small model's own token-probability profile predict its errors better than free "
  "signals, and is it calibrated?", bold_lead="")
P("RQ2. How much cost can a cascade save honestly - thresholds chosen on training data only - at a "
  "stated accuracy tolerance?", bold_lead="")
P("RQ3. Does ranking escalations by expected accuracy gain per unit cost improve on ranking by "
  "failure probability alone?", bold_lead="")
P("RQ4. How much of the saving is attributable to the signal, and how much to the task type and the "
  "price ratio?", bold_lead="")
P("RQ5. Can the accuracy loss be certified in finite samples, and what calibration budget does a "
  "guarantee require?", bold_lead="")
P("RQ6. Does calibration survive the routing policy itself, and how should it be corrected?",
  bold_lead="")

# ============================================================ 3
H1("3. Main content and problems to solve")
P("The system decides one thing per request: whether the small model should answer, whether the "
  "expensive model should answer directly, or whether the small model should answer first and the "
  "answer then be checked before it is trusted.")
TABLE(["Decision", "Meaning and action"],
      [["easy", "The gate expects the small model to succeed; its answer is returned directly."],
       ["hard", "The gate expects the small model to fail; the large model is called directly."],
       ["unsure", "The small model answers, its token confidence is scored, and the answer is kept or "
                  "escalated to the large model."]],
      widths=[2.6, 13.8])

H2("Preliminary results")
P("Setting: LLMRouterBench [16], small model Qwen3-8B, large model gpt-5, 2,435 queries from five "
  "datasets (AIME, GPQA, LiveCodeBench, LiveMathBench, MMLU-Pro). Always-expensive accuracy 0.857, "
  "always-small 0.680. All numbers are realised on held-out folds with thresholds chosen on training "
  "data only.")
TABLE(["Quantity", "1 point", "2 points", "5 points"],
      [["Ranking by \u201cwill it fail\u201d", "11.7%", "20.2%", "34.0%"],
       ["Cost-aware ranking", "16.8%", "25.6%", "47.8%"],
       ["Task-only router", "9.3%", "21.8%", "47.9%"],
       ["Guaranteed (zero violations)", "7.7%", "16.3%", "36.4%"],
       ["Random escalation", "2.2%", "7.9%", "24.8%"]],
      widths=[7.0, 3.1, 3.1, 3.2])
P("Table 2. Realised cost saving at a stated accuracy loss, as a percentage of the always-gpt-5 cost. "
  "The two headline numbers differ in status: 47.8% is the realised saving of a cascade whose threshold "
  "was chosen on training data, while 36.4% is the saving of a threshold that additionally satisfies "
  "the finite-sample certificate - a stricter object. Column values are means over five fold seeds; "
  "paired differences quoted in the text are computed on the seed-0 folds and can therefore differ "
  "from the difference of two column values by up to about a point.",
  italic=True, size=8.5, color=GREY, after=8)
P("The cascade pays for the small model on every query. In this benchmark that extra payment is small: "
  "the small model costs 3.4% of the large one per query, so an escalated request costs 3.4% more than "
  "calling the large model alone, and the realised total stays at 52% of the always-large cost. The "
  "price of the design is therefore time rather than money: the small model writes about 8,500 tokens "
  "on average before its answer can be scored. This is what the gate in section 4.6 exists to reduce.")
P("The signal is calibrated as well as discriminative: expected calibration error with ten bins is "
  "0.026 on held-out queries. The result is not specific to gpt-5; with DeepSeek-R1-0528, "
  "Gemini-2.5-Pro, Qwen3-235B-thinking and Kimi-K2 as the expensive partner the cascade saves 61.7%, "
  "78.1%, 70.1% and 58.1% at the five-point tolerance, and over twenty cheap/expensive model pairs it "
  "saves 40-75% whenever there is a real price gap.")

H2("Three findings that bound the claim")
P("These were measured by us, not taken from the literature.")
BUL("a router that knows only the dataset identity already saves 47.9% at five points; the signal adds "
    "+7.4 points at one point on the paired seed-0 comparison (the five-seed columns give 7.5), and "
    "inside a single task type the saving reaches 51-54%.",
    bold_lead="At a loose tolerance the task type does most of the work: ")
BUL("on a new task type it loses 6.3 and 8.5 points for targets of 2 and 5; about 25 labelled queries "
    "restore the target only roughly, and 400-600 are needed for a guarantee.",
    bold_lead="A threshold tuned on one task type fails on another: ")
BUL("at ten times the small model's price the cascade saves only 17%, while a router that decides "
    "before answering keeps 35%.", bold_lead="If the small model is not much cheaper, do not cascade: ")

H2("Exploratory quality check")
_q = P("The main study measures binary correctness, because the certificate needs a bounded per-query loss. "
  "One family in the benchmark, ArenaHard, is scored on a three-level scale - 0 wrong, 0.5 partial, "
  "1 correct - so the gap between “correct” and “fully correct” can be measured "
  "there. This check is separate from the certified quantity and is reported as exploratory.")
_q.paragraph_format.keep_with_next = True
TABLE(["Outcome (both 0.5 or above, n = 400)", "Pairs", "Share"],
      [["both fully correct (1.0 / 1.0)", "208", "52.0%"],
       ["large full, small partial (1.0 / 0.5)", "102", "25.5%"],
       ["both partial (0.5 / 0.5)", "56", "14.0%"],
       ["small full, large partial (0.5 / 1.0)", "34", "8.5%"]],
      widths=[9.4, 3.2, 3.4])
P("Table 3. Exploratory quality check. The 102-against-34 comparison is conditional on both models "
  "reaching at least partial correctness in the 400 selected pairs; it is not a comparison across all "
  "1,500 ArenaHard queries and must not be read as one. Answering correctly is not the same as "
  "answering fully. Extending the routing objective to a graded quality target would need a rubric or "
  "a judge - preference labels are what RouteLLM [3] already uses. A guarantee on such a target would "
  "require the quality loss to be defined in advance and bounded, and the exchangeability assumption "
  "of the certificate to hold; under those conditions the same betting construction applies, but this "
  "is not tested here.",
  italic=True, size=8.5, color=GREY, after=8)

H2("Problems that remain open")
BUL("Only one small model has probability features; the second one is prepared but needs a free GPU.",
    bold_lead="The signal on a second model. ")
BUL("Thresholds do not transfer; the per-task calibration budget is known only coarsely.",
    bold_lead="Transfer. ")
BUL("The certified quantity is the average loss over all queries, not the loss within each task type.",
    bold_lead="The guarantee is marginal. ")
BUL("Calibration established on individual predictions does not survive selection [22].",
    bold_lead="Policy-aware calibration. ")

# ============================================================ 4
H1("4. Method and implementation")
P("The system has six components. Each is a separate module with a defined interface, so that the "
  "whole can be configured and audited rather than merely executed.")


H2("4.1 Data and evaluation protocol")
P("The primary benchmark is LLMRouterBench [16] under the MIT licence: per-query outputs, scores, "
  "token counts and billed costs. Records are aligned by their index, which was verified for all 30 "
  "dataset/splits. The study pair shares 2,435 queries. Evaluation uses outer 5-fold splitting "
  "stratified by task, an inner 4-fold cross-fit so that training scores are out-of-fold, and five "
  "fold seeds; the threshold is chosen on training data only and applied to the held-out fold. "
  "Reported numbers are realised values, never threshold-tuned ones. Bootstrap intervals are reported "
  "for the paired differences between routers.")

P("Two different DeepSeek models appear in this proposal and must not be confused. "
  "DeepSeek-R1-0528-Qwen3-8B is an 8-billion-parameter Qwen-architecture model used as the candidate "
  "second small model; DeepSeek-R1-0528 is a separate flagship model used as one of the four "
  "alternative expensive partners. They are distinct checkpoints with different sizes and prices.")

H2("4.2 Signal layer")
P("The recorded answer of the small model is re-read by the same model in one teacher-forced pass, "
  "and thirteen features are computed from the token probabilities: the mean, minimum and 5th "
  "percentile log-probability, the share of tokens below probability 0.5, the mean entropy and the "
  "mean top-1/top-2 margin - each over the whole answer and over its last 256 tokens - plus a flag "
  "for answers cut at the 16k-token cap. The tail is kept separately because the conclusion sits at "
  "the end of an answer. The full set is needed: an ablation gives AUROC 0.851 for all thirteen, "
  "0.806 for the whole answer alone, 0.756 for the truncation flag alone, 0.729 for entropy, 0.710 "
  "for the margin and 0.711 for the tail alone.")

H2("4.3 Decision layer")
P("A logistic regression estimates P(small model wrong); a second estimates P(large model right | "
  "small wrong); a ridge regression predicts the large model's cost. Escalations are ranked by")
P("score = P(wrong) \u00d7 P(right | wrong) / predicted large-model cost",
  italic=True, size=10.5, color=NAVY, after=6)
P("which is the expected recovery per unit of expected cost. The numerator is the probability of the "
  "one case in which escalation helps - the small model is wrong and the large one is right, measured "
  "at 20.3% of queries. The opposite case, the small model right and the large one wrong, is not "
  "modelled in this score; it occurs on 2.6% of queries, about an eighth as often, so the ranking is "
  "an expected recovery rather than a strictly net expected gain. An ablation of the formula shows "
  "that the division by the predicted cost, not the benefit target, is what produces most of the gain "
  "over ranking by failure probability. On the five-seed means in Table 2 the two figures are 47.8% "
  "and 34.0%, a gap of 13.8 points; on the seed-0 folds used for the paired bootstrap they are 48.9% "
  "and 33.8%, a paired difference of 15.2 points with a 95% interval of [10.1, 20.0], which excludes "
  "zero. The two statements differ only in the fold aggregation, never in the direction of the effect.")

H2("4.4 Calibration layer")
P("Calibration is not preserved by the routing policy. StartLux [22] reports that answers assigned "
  "80-90% confidence are 92% correct individually but only 78% after selecting the best of 32 "
  "candidates, and that thresholds certified on individual predictions lost their error bound in 44 "
  "of 67 pairs once selection was applied. The thesis will measure this effect for cascades and "
  "correct it by stratifying calibration on routing-confidence quantiles, fitting a separate isotonic "
  "map per stratum, and certifying thresholds separately per route.")

H2("4.5 Guarantee layer")
P("For a calibration sample of n queries the per-query loss is d = (score of the large model) - (score "
  "of the policy). A threshold is admitted only when an upper confidence bound on E[d] is at most the "
  "tolerance, with failure probability delta = 0.1; the bound is a mean plus a safety margin that "
  "grows when the sample is small or the losses vary. Two bounds are implemented, an empirical "
  "Bernstein bound and a betting bound in the style of Waudby-Smith and Ramdas, and thresholds are "
  "selected by fixed-sequence testing from the most conservative candidate to the cheapest, which is "
  "valid without a union bound over thresholds. Both bounds were checked by simulation: coverage "
  "99.6-100% at a nominal 90%.")
P("Three calibration sizes are quoted in this document and they refer to different situations. Four "
  "hundred to eight hundred queries are what an in-distribution guarantee needs before it saves more "
  "than random escalation; the three sizes that were tested are 400, 800 and about 1,900 - the last "
  "being all training queries of an outer fold, which certifies a five-point target with a realised "
  "loss of 2.96 points and a saving of 36.4%; and 400 to 600 are what a guarantee on an unseen task "
  "type requires, where it saves 13-21% at the five-point tolerance. About 25 labelled queries are "
  "enough only for a rough recalibration, with no certificate.")

H2("4.6 Gate model")
P("A small encoder (22-44 million parameters, about 25 MB in int8) is trained on the 15,541 labelled "
  "queries that the benchmark already provides across 22 datasets, to predict from the query alone "
  "whether the small model will be wrong. It costs about 10 ms on CPU and decides easy, hard or "
  "unsure before any model is called. Today the query-only signal reaches AUROC 0.68; the trained gate "
  "targets at least 0.70. The gate is a latency and cost optimisation, not an accuracy improvement: "
  "the accuracy comes from the confidence layer and the certificate.")

H2("4.7 Deployment")
P("The deliverable is a proxy that sits between an agent and the model providers and speaks both the "
  "OpenAI and the Anthropic API, so that an existing agent can be switched by changing one "
  "environment variable. The gate model ships inside the package; the small language model is chosen "
  "by the user - a hosted API, an existing local runtime, or an explicit local download. Nothing is "
  "downloaded silently.")

FIGURE(os.path.join(HERE, "fig_system.png"), 12.2,
       "Figure 1. System workflow for one query. The agent is unchanged; the router decides before "
       "the expensive model is called.")

H2("4.8 Risks and fallbacks")
TABLE(["Risk", "Mitigation"],
      [["No free GPU for the second small model", "Report the single-model result as a limitation; the "
        "free-signal baselines for five small models are already computed."],
       ["The gate does not reach AUROC 0.70", "Report it as a negative result; the system still works "
        "with the confidence layer alone, which is where the accuracy comes from."],
       ["The faculty dataset does not arrive", "The work does not depend on it; public benchmarks are "
        "the primary evidence."],
       ["GEPA does not help", "Pre-registered kill criterion; a negative result is reported with the "
        "same weight."]],
      widths=[6.2, 10.2])


# ============================================================ 5
H1("5. Work schedule")
P("The sequence below is a planning estimate. No faculty deadline has been confirmed, so the plan "
  "is expressed in phases with a completion criterion rather than in dates.")
TABLE(["Phase", "Planned work", "Completion evidence"],
      [["1", "Train the gate model on the 15,541 labelled queries; test the signal on a second small "
             "model (DeepSeek-R1-0528-Qwen3-8B).",
        "Gate AUROC at least 0.70; second-model signal AUROC at least 0.80; the saving reproduced within the seed "
        "spread."],
       ["2", "Build the proxy server and the real model backends; run the GEPA pilot suggested by the "
             "supervisor.",
        "An agent runs unchanged behind one environment variable; GEPA compared against a few-shot "
        "baseline."],
       ["3", "Second benchmark and a new task type; policy-aware calibration layer.",
        "The result generalises, or is shown not to."],
       ["Final", "Thesis writing, proofreading, submission and defence.",
        "Submission."]],
      widths=[1.6, 7.6, 7.2])

FIGURE(os.path.join(HERE, "fig_workflow.png"), 15.4,
       "Figure 2. Research workflow. Steps 01-03 are complete; steps 04-05 and the remaining "
       "components are the work proposed here.")

# ============================================================ 6
H1("6. References")
refs = [
    "[1] Chen, L., Zaharia, M., Zou, J. (2023). FrugalGPT: How to Use Large Language Models While "
    "Reducing Cost and Improving Performance. arXiv:2305.05176.",
    "[2] Ding, D., Mallick, A., et al. (2024). Hybrid LLM: Cost-Efficient and Quality-Aware Query "
    "Routing. ICLR. arXiv:2404.14618.",
    "[3] Ong, I., Almahairi, A., et al. (2025). RouteLLM: Learning to Route LLMs with Preference Data. "
    "ICLR. arXiv:2406.18665.",
    "[4] Aggarwal, P., Madaan, A., et al. (2024). AutoMix: Automatically Mixing Language Models. "
    "NeurIPS. arXiv:2310.12963.",
    "[5] Dekoninck, J., Baader, M., Vechev, M. (2025). A Unified Approach to Routing and Cascading for "
    "LLMs. ICML. arXiv:2410.10347.",
    "[6] Bouchard, S. (2026). Is Escalation Worth It? On the Depth of LLM Cascades. arXiv:2605.06350.",
    "[7] Kotte, V. (2026). UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing. "
    "arXiv:2605.18796.",
    "[8] Zhang, Y., Jiang, H., et al. (2026). Calibration-Aware Uncertainty Cascades. arXiv:2609.11446.",
    "[9] Chuang, Y.-N., Yu, L., et al. (2025). Confident or Seek Stronger: Uncertainty-Based On-device "
    "LLM Routing. arXiv:2502.04428.",
    "[10] Wu, W., Zhu, H., Li, Y., et al. (2026). RouterXBench: Towards Fair and Comprehensive "
    "Evaluation of Routers. arXiv:2602.11877.",
    "[11] Dou, Y., Lian, S., Li, S. (2026). Conformal Cascade: Distribution-Free Accuracy Guarantees "
    "for Multi-Tier LLM Inference. arXiv:2607.25018.",
    "[12] Su, J., Lin, F., Feng, Z., et al. (2025). CP-Router: An Uncertainty-Aware Router Between LLM "
    "and LRM. arXiv:2505.19970.",
    "[13] Hao, S., Zeng, H., Wei, H., Jing, B. (2026). RACER: Risk-Aware Calibrated Efficient Routing. "
    "arXiv:2603.06616.",
    "[14] Zeighami, S., Shankar, S., Parameswaran, A. (2025). Cut Costs, Not Accuracy: LLM-Powered "
    "Data Processing with Guarantees (BARGAIN). SIGMOD'26. arXiv:2509.02896.",
    "[15] Lu, Y., Zhang, Q., et al. (2026). The Routing Plateau: Understanding the Accuracy Limits of "
    "LLM Routers. arXiv:2606.07587.",
    "[16] Li, H., Zhang, Y., Guo, Z., et al. (2026). LLMRouterBench: A Massive Benchmark and Unified "
    "Framework for LLM Routing. arXiv:2601.07206.",
    "[17] Hu, Q. J., et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. "
    "arXiv:2403.12031.",
    "[18] Lai, G., Ye, H.-J. (2026). When Routing Collapses: On the Degenerate Convergence of LLM "
    "Routers. arXiv:2602.03478.",
    "[19] Garg, S., Sagtani, A. (2026). Unsolvability Ceiling in Multi-LLM Routing. arXiv:2605.07395.",
    "[20] Shihab, M., Ahsan, M., Swaqeeb, A. (2026). Opportunity Is Not Realizability: Selection-Valid "
    "Diagnostics for Multi-LLM Routing. arXiv:2608.08265.",
    "[21] Huang, et al. (2025). Lookahead Routing for Large Language Models. NeurIPS. arXiv:2510.19506.",
    "[23] Anthropic. Claude Code documentation: model configuration. "
    "https://code.claude.com/docs/en/model-config (accessed 2026-11-18).",
    "[22] Zhuang, X., Su, Z., Pan, J., Wong, N., Chen, G., Kuo, C.-W. (2026). StartLux-Decision: "
    "AutoThink Decision Models with Reinforcement Learning for Calibrated Deliberative Decisions. "
    "arXiv:2610.17309.",
]
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    r = p.add_run(ref)
    r.font.size = Pt(8.5)

# ============================================================ closing
H1("Scope: what is claimed, and what is not")
P("Already in place: the signal measurement on 2,435 queries; the honest evaluation protocol; "
  "the certified threshold with its calibration budget; a tested package of 44 unit tests that "
  "reproduces its tables line by line; six chapter drafts; and a literature base of 78 sources with "
  "their read status recorded.")
P("Not completed: the trained gate model, the proxy server and the real model backends, the second "
  "small model, the second benchmark, and any result on a dataset supplied by the faculty. No "
  "numerical target is promised for those items beyond the criteria stated in section 5.")
P("No new routing algorithm and no new guarantee technique are claimed. The closest prior work is "
  "cited [5][6][7][11][14][22], and the guarantee is presented as an application of known betting "
  "methods. The contribution is the combination, the honest measurement, and the measured calibration "
  "budget.")

P("Format note: the section order follows the faculty's opening-report template; a status block on "
  "page one and this closing statement of scope are added. The document is in English - the title, "
  "the identity fields and any bilingual or signed version should be settled before submission.",
  italic=True, size=8.5, color=GREY)

doc.save(OUT)
print("written:", OUT)
