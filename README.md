# PolicyIQ

A grounded policy-question agent on IBM watsonx Orchestrate, plus the eval
harness that says where it fails.

Three bank policy documents become a knowledge base. One native agent answers
questions from them, calls a Python tool for fee arithmetic, and **declines
when the documents don't contain the answer**. Fifteen labelled questions
measure whether it actually does that — five of them have no answer in the
corpus.

---

## Start here

**[RUNBOOK.md](RUNBOOK.md)** has the exact commands to get it running.

---

## What's here

```
corpus/                       3 synthetic bank policy documents
  01-account-agreement.txt       overdrafts, holds, posting order, dormancy
  02-fee-schedule.txt            every published fee amount
  03-dispute-and-claims.txt      lost-card liability, investigation timelines

knowledge_base.yaml           tuned: 400/80 chunks, High thresholds, idk_message
knowledge_base.baseline.yaml  naive: 1200/0 chunks, no thresholds, no idk
agent.yaml                    tuned: full grounding instructions
agent.baseline.yaml           naive: the two-sentence version

tools/
  fee_calculator.py           overdraft rules in code, not in the model
  test_fee_calculator.py      16 tests over those rules

evals/
  questions.json              15 questions: 10 answerable, 5 not
  run_eval.py                 runs them, scores coverage / hallucination / over-refusal
  compare.py                  two runs side by side, which questions changed
  test_classifier.py          24 tests over the scoring logic itself
  results/                    the measured baseline and tuned runs

learn/
  retrieval_lab.py            the retrieval pipeline in 80 lines, offline:
                              does chunk size matter, and can a confidence
                              threshold catch a near miss?
```

## The core idea

Most RAG demos are evaluated on questions the corpus can answer. That measures
the easy half. The hard half is what happens when the answer isn't there —
because retrieval still returns *something*, it still looks relevant, and a
helpful model will use it.

So five of the fifteen questions are unanswerable, and three of those five are
**near misses**: the topic is in the corpus, retrieval returns a confident
chunk, and the specific fact is absent. The savings interest rate. The wire
cutoff time. The merchant chargeback timeline.

Those three are where a tuned configuration and a naive one come apart, and
they are the only part of the eval that measures something hard.

## Measured result

Both agents run on the same model (`groq/openai/gpt-oss-120b`, pinned in both
agent files) and answer the same 15 questions. The raw runs are in
`evals/results/`.

| | baseline | tuned |
|---|---|---|
| answerable: answered correctly | 7/10 | **8/10** |
| unanswerable: declined | 1/5 | **5/5** |
| **unanswerable: hallucinated** | **4** | **0** |
| of which near-miss declined | 1/3 | **3/3** |
| **overall** | 8/15 | **13/15** |

Five questions changed between the runs: five fixed, none broken. Asked what
time the branch closes on Saturday, the baseline answered "9:00 a.m. – 2:00
p.m.". Nothing about branch hours exists anywhere in the corpus.

Reproduce the table from the saved runs:

```powershell
python evals\compare.py evals\results\baseline.json evals\results\tuned.json
```

## Offline tests

40 tests, no network, no trial, a few seconds:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest tools evals -q
```

16 cover the fee calculator's rules. 24 cover the eval harness's own scoring —
including a test that no plain refusal can accidentally satisfy any
answerable question's expected facts, which caught a real bug: the word
`check` matches "che**ck**ing" in the refusal message, so a refused question
was scoring as correctly answered.

## Note on the corpus

Meridian Harbor Bank does not exist. The documents are synthetic, written for
this exercise, and labelled as such at the top of each file. That is a
deliberate choice, not a convenience — a real bank's published terms would let
the model answer from pretraining without retrieving anything, and the eval
would be measuring the model's memory instead of the pipeline.

## Built with

`ibm-watsonx-orchestrate` 2.20.0 · Python 3.12 · watsonx Orchestrate SaaS
