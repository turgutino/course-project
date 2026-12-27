# Speaker notes — 5-minute proposal defence (2026-11-20)

**Rules.** One message per slide. Short sentences — the interpreter translates consecutively, so
pause at the end of every sentence. Target **4:45**, leaving 15 seconds of buffer.

**Number sources.** Every figure on the slides comes from `runs_lrb/`. Two values are *derived* and
must be described as such if asked:
- **≈510 / ≈490** escalated: computed from the realised cost (0.522 = 0.034 + p → p ≈ 0.49).
- **8,500 tokens**: query-weighted mean of the small model's completion length over the five datasets.
The **10 ms** gate latency and the **25 MB** model size are *design targets*, not measurements — say
"about" if asked.

---

## 1 — Title  (0:00 – 0:15)

> Good morning. My name is Turgut Sofuyev.
> My supervisor is Professor Ruirui Li.
> My topic is calibrated and cost-aware routing for large language models.

Do not read the subtitle. Pause.

---

## 2 — The problem  (0:15 – 0:45)

> Today, most developers use coding agents, and every request goes to the same top model.
>
> But we do not only give agents hard tasks. We ask small questions, we chat, we make one-line edits.
> The top model can do all of this — but it is expensive, often an order of magnitude more.
>
> A human could switch models by hand. But nobody does: it takes attention, and you must know in
> advance how hard the request is.
>
> So: can this decision be made automatically, per request?

*(68% on screen = share of the 2,435 queries the small model answers correctly.)*

---

## 3 — The signal  (0:45 – 1:25)

> The key observation is that the small model already knows when it is unsure.
>
> While it writes, it reports a probability for every token. Here the first words are almost certain —
> ninety-eight percent — and then it drops to twelve.
>
> We measured this on 2,435 queries: the token-confidence features predict the model's own errors with
> AUROC zero point eight five. Answer length alone gives zero point seven nine; task type alone gives
> zero point five two, which is basically chance.
>
> And there is no extra generation call: the probabilities come with the answer. In our offline
> pipeline we needed one additional scoring pass.

**Bridge (say before clicking):**

> But we get this knowledge only **after** the answer is finished. And finishing the answer costs time
> and money.

---

## 4 — The price  (1:25 – 2:00)

> In our setting the small model costs about three percent of the large one per query.
> So paying twice is cheap: on an escalated request we pay three point four percent extra, not a
> hundred percent.
>
> Out of a thousand requests, about half are confident and are kept; about half escalate.
> Total cost is still fifty-two percent of sending everything to the large model.
>
> So money is not the problem. The problem is time: the small model writes about eight and a half
> thousand tokens before we know whether we trust it.

---

## 5 — The gate  (2:00 – 2:35)

> That is why the system decides before it pays.
>
> We train a small model of our own — an encoder of about twenty-two million parameters — that reads
> only the question, in about ten milliseconds, and says: easy, hard, or unsure.
>
> Easy goes straight to the small model; hard goes straight to the large model.
> Only the unsure middle enters the cascade.
>
> To be honest: this gate is weaker than the confidence signal — zero point six eight today, against
> zero point eight five. It is not there to be more accurate. It is there to be fast, and to avoid
> paying for answers we would throw away.

---

## 6 — Evidence  (2:35 – 3:15)

> These are not plans — these results already exist.
>
> Forty-seven point eight percent of the cost is saved at a five-point accuracy tolerance. Thresholds
> were chosen on training data only; the numbers are measured on held-out data.
>
> With a finite-sample guarantee the saving is thirty-six point four percent, and the guarantee was
> never violated.
>
> The package has forty-four unit tests, and four packaged commands reproduce their tables exactly.
>
> And the ranking matters: ordering by "will it fail" gives thirty-four percent; ordering by gain per
> unit of cost gives forty-seven point eight — thirteen point eight points more on these five-seed
> means. The paired seed-0 difference is fifteen point two, with a 95% interval of ten point one to
> twenty, so the direction is not chance. (If asked why the two numbers differ: five-seed means
> against a paired bootstrap on one fold seed.)

---

## 7 — What we measured ourselves  (3:15 – 3:40)

> I want to be honest about the limits — and these we measured ourselves.
>
> First: at a loose tolerance the task type does most of the work. Knowing only which dataset a query
> comes from already saves forty-seven point nine percent. Our signal adds seven points at a one-point
> tolerance, and inside one task type it reaches fifty-one to fifty-four percent.
>
> Second: a threshold tuned on one task type fails on another — it misses the target by six to eight
> points.
>
> Third: if the small model is not much cheaper, do not cascade. At ten times its price the cascade
> saves only seventeen percent, while deciding before answering keeps thirty-five.

---

## 8 — What we will deliver  (3:40 – 4:15)

> So what do we actually deliver?
>
> Three things. A gate model of about twenty-five megabytes that ships inside the package and runs on
> the CPU. A router library that calibrates, certifies and logs every decision. And a proxy server
> that speaks both the OpenAI and the Anthropic API.
>
> Using it takes three steps: install it; calibrate it on a few hundred of your own queries — twenty
> minutes, automatic; and change one environment variable.
>
> The agent itself does not change at all.
>
> The gate costs about ten milliseconds per request; that is the gate latency, not the end-to-end
> latency. The unsure bucket is bounded by a token cap and a timeout, so it cannot run away.
>
> To be explicit: this is the target interface. The proxy is built in phase two — today the router
> library and the evaluation exist; the install command and the proxy do not yet.

---

## 9 — Plan  (4:15 – 4:45)

> The plan has four phases, each with a success criterion fixed in advance.
>
> **Phase one:** train the gate on fifteen thousand already-labelled queries, and test the signal on a
> second small model. The criteria are fixed now: the gate must reach zero point seven, and the second
> model must reach zero point eight.
>
> **Phase two:** build the proxy server, and run the GEPA pilot suggested by the professor.
>
> **Phase three:** test generalisation on a second benchmark and on a new task type.
>
> **Final phase:** the thesis and the defence.

---

## 10 — Closing  (4:45 – 5:00)

> To conclude.
>
> We are not building a router that says "trust me".
>
> We are building a router that says: here is the number, here is the confidence — and if I cannot
> certify it, I refuse.
>
> Thank you.

---

# Backup slides (show only if asked)

| Question | Slide |
|---|---|
| "How exactly does it work?" / "What are the 13 features?" | **B1** — method reference: the 13 features with their purpose, the ablation that shows why all 13 are needed, and the other four components |
| "What exactly do you guarantee?" | **B2** — the guarantee |
| "Does Claude Code not already do this?" | **B3** — three mechanisms, none cost-aware |
| "How do you differ from RouteLLM / FrugalGPT?" | **B4** — comparison |

## Short answers (no slide needed)

**"Why not always use the small model?"**
> It is wrong on thirty-two percent of queries. Note that the large model fixes only twenty of those
> thirty-two points — on the remaining twelve both models are wrong. The accuracy target would be
> missed either way.

**"Why not always use the large model?"**
> It costs about thirty times more per query, and forty-eight percent of that cost is avoidable.

**"Is this new?"**
> No. The guarantee technique is prior art — BARGAIN, Basu. Our contribution is the application, the
> measured calibration budget, and the honest evaluation.

**"Why is the gate weaker — why include it?"**
> Because the confidence signal is only available after generation, and generation costs time and
> money. The gate is a latency and cost optimisation, not an accuracy improvement.

**"What if a request is hard from the start?"**
> Then it pays for the small model as well — three point four percent extra in money, but the full
> generation time. That is exactly what the gate and the token cap are for.

**"Is the benchmark yours?"**
> No — LLMRouterBench, from Shanghai AI Lab, MIT licence. Ours is the evaluation protocol, the
> token-probability features (not provided by the benchmark), and the 50+ experiments.

**"What is the biggest weakness?"**
> One benchmark, one small model, and no comparison with closed commercial routers.

**"What if both models solve the task, but the large one produces a better answer?"**  *(Backup 5)*
> That is real, and we measured it. On ArenaHard, which is scored 0 / 0.5 / 1 — wrong, partial,
> correct — 400 pairs have both models at 0.5 or above. Among them the large model is fully correct
> while the small one is only partial in 102 cases (25.5%), the reverse holds in 34 (8.5%), and both
> are fully correct in 208 (52%). So the effect is asymmetric, 102 against 34.
>
> We keep the main results binary because the certificate needs a bounded per-query loss, and because
> ArenaHard is the only family with partial scores. Extending the objective to graded quality would
> need a rubric or a judge — that is what RouteLLM already does with preference labels, so it is an
> extension of this work, not a new direction. The betting bound would carry over to any bounded loss.
