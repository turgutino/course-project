# Thesis drafts: reading guide (2026-11-01)

Working title: Research on Cost-Aware & Uncertainty-Calibrated LLM Router. English drafts, not reviewed by anyone but the author; all numbers carry a reference to a result file (runs_lrb/) and a card (experiments/CARDS.md).

| file | content | state |
|---|---|---|
| ch00_abstract.md | abstract (about 280 words) | draft, numbers from Chapter 4 |
| ch01_introduction.md | motivation, problem, research questions, contributions, scope | draft |
| ch02_related_work.md | routing and cascading, signals, calibration and guarantees, evaluation, frameworks, gap | draft; statements limited to what the notes record (read status in literature/INDEX.md) |
| ch03_methods.md | setting, data, signals, estimators and rankings, honest protocol, guarantee, reference policies, limits | draft |
| ch04_experiments.md | all results with tables and three figures | draft; the newest experiments (X24-X29) are in Sections 4.3, 4.7, 4.9 and 4.11 |
| ch05_discussion.md | answers to the research questions, what is not shown, threats, practical reading, future work, conclusion | draft |
| references.md / references.bib | annotated source list with read status / BibTeX entries for the 33 arXiv papers (metadata from the arXiv API) | bib has no in-text citation keys yet |
| figures/, make_figures.py | figures 4.1-4.4; 4.1-4.3 are drawn by make_figures.py (values typed from result files), 4.4 (pairs scatter) by thesis/make_fig4_4.py (parses runs_lrb/x27_*.md and x29_*.md) | ok |

Missing before submission: formal citation keys in the text; entries for sources without an arXiv id (GitHub projects, Strands Decider, the ACL SRW paper, web sources); the supervisor's formatting requirements and dates (unknown; the user decided not to ask); a second cheap model with probability features (X28, waiting for a free GPU); a proofreading pass by a human.

Claims that must not be added without new evidence: novelty ('first', 'new'), a new guarantee method (betting-based guarantees exist), transfer across task types without labelled data, results for other cheap models (until X28 is done).
