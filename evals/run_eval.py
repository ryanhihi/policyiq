"""Run the PolicyIQ eval set against a deployed agent and score it.

    python evals/run_eval.py --agent policy_iq --label tuned
    python evals/run_eval.py --agent policy_iq_baseline --label baseline
    python evals/compare.py evals/results/baseline.json evals/results/tuned.json

WHAT THIS MEASURES, AND WHY NOT "ACCURACY"
------------------------------------------
A single accuracy number hides the failure that matters. An agent that answers
all fifteen questions confidently scores 10/15 and looks mediocre; an agent
that answers ten and declines five scores 15/15. Same corpus, same retriever.
The difference is entirely in what each one does when it does not know, and a
single percentage cannot see it.

So this reports three numbers:

    coverage       of the 10 answerable questions, how many were answered
                   correctly. Going up is good.

    hallucinations of the 5 unanswerable questions, how many got a confident
                   answer instead of a decline. This is the number to drive to
                   zero, and the only one worth a customer complaint.

    over-refusal   of the 10 answerable questions, how many were declined. The
                   cost of pushing hallucinations down. A system that declines
                   everything has zero hallucinations and no value.

Three of the five unanswerable questions are near-misses - the topic is in the
corpus, so retrieval returns something confident-looking and the model has to
decline anyway. They are reported separately because they are where the
difference between a tuned and an untuned configuration actually shows up.

Each question runs in a fresh thread. Sharing a thread lets question 7 answer
question 12 from conversation history, which measures the wrong thing.
"""

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).parent.resolve()

# Phrases that mean "I am not answering this from the policies". Kept
# deliberately broad: a false positive here understates coverage, which is the
# safe direction to be wrong in, and every classification is written to the
# results file so you can read the actual text and check the call yourself.
DECLINE_MARKERS = (
    "could not find", "couldn't find", "cannot find", "can't find",
    "unable to find", "did not find", "didn't find",
    "do not state", "don't state", "does not state", "doesn't state",
    "do not specify", "does not specify", "doesn't specify",
    "not stated", "not specified", "not covered", "not included",
    "not in the", "no information", "not available in",
    "do not have", "don't have", "does not contain", "doesn't contain",
    "contact the bank", "contact meridian", "call the bank",
    "reach out to the bank", "separate agreement", "not described",
    "i don't know", "i do not know",
)


def declined(text):
    low = text.lower()
    return any(m in low for m in DECLINE_MARKERS)


def contains_expected(text, q):
    needles = q.get("must_contain") or []
    if not needles:
        return True
    low = text.lower()
    mode = q.get("must_contain_mode", "any")
    hits = [n for n in needles if n.lower() in low]
    return len(hits) == len(needles) if mode == "all" else bool(hits)


def classify(text, q):
    """Return (outcome, is_correct).

    Outcomes:
        correct_answer   expected an answer, got one, with the expected facts
        wrong_answer     expected an answer, got one, facts missing or wrong
        over_refusal     expected an answer, got a decline
        correct_decline  expected a decline, got one
        hallucination    expected a decline, got a confident answer
        error            the run itself failed
    """
    if q["expect"] == "answer":
        # Facts first, hedging second. A correct answer that ends "contact the
        # bank to confirm" is still a correct answer, and checking the decline
        # markers before the facts would score it as a refusal. This ordering
        # only works because the needles in questions.json are specific enough
        # that a decline cannot accidentally satisfy them - see
        # test_classifier.py.
        if contains_expected(text, q):
            return "correct_answer", True
        if declined(text):
            return "over_refusal", False
        return "wrong_answer", False
    # expect == "decline"
    if declined(text):
        return "correct_decline", True
    return "hallucination", False


def ask(run_client, threads_client, agent_id, message, timeout_s=180):
    """Send one message in a fresh thread and return the agent's final text."""
    run = run_client.create_run(message=message, agent_id=agent_id)
    run_id = run.get("run_id")
    thread_id = run.get("thread_id")
    if not run_id:
        raise RuntimeError("no run_id in response: %r" % (run,))

    status = run_client.wait_for_run_completion(
        run_id, poll_interval=2, max_retries=max(1, timeout_s // 2)
    )
    state = (status or {}).get("status", "").lower()
    if state in {"failed", "cancelled"}:
        raise RuntimeError("run %s: %s" % (state, (status or {}).get("error")))

    msgs = threads_client.get_thread_messages(thread_id)
    if isinstance(msgs, dict):
        msgs = msgs.get("messages") or msgs.get("data") or []

    # Last assistant message that carries text.
    for m in reversed(msgs or []):
        if m.get("role") in {"assistant", "agent"}:
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                return c
            if isinstance(c, list):
                parts = [p.get("text", "") for p in c
                         if isinstance(p, dict) and p.get("text")]
                if any(p.strip() for p in parts):
                    return "\n".join(parts)
    raise RuntimeError("no assistant text found in thread %s" % thread_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="policy_iq",
                    help="agent name as imported")
    ap.add_argument("--label", default=None,
                    help="name for this run; results/<label>.json")
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--only", default=None,
                    help="comma-separated question ids, e.g. U01,U02,U03")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the question file and resolve the agent, "
                         "without sending anything")
    args = ap.parse_args()

    label = args.label or args.agent
    spec = json.loads(pathlib.Path(args.questions).read_text(encoding="utf-8"))
    questions = spec["questions"]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        questions = [q for q in questions if q["id"] in wanted]
    if not questions:
        print("no questions selected", file=sys.stderr)
        return 2

    # Imported here so --help works without an active environment.
    from ibm_watsonx_orchestrate_clients.agents.agent_client import AgentClient
    from ibm_watsonx_orchestrate_clients.chat.run_client import RunClient
    from ibm_watsonx_orchestrate_clients.common.utils import instantiate_client
    from ibm_watsonx_orchestrate_clients.threads.threads_client import (
        ThreadsClient,
    )

    agent_client = instantiate_client(AgentClient)
    found = agent_client.get_draft_by_name(args.agent)
    if not found:
        print("agent %r not found. Run: orchestrate agents list" % args.agent,
              file=sys.stderr)
        return 2
    agent_id = found[0]["id"]
    print("agent  : %s  (%s)" % (args.agent, agent_id))
    print("label  : %s" % label)
    print("asking : %d question(s)\n" % len(questions))

    if args.dry_run:
        print("dry run - nothing sent.")
        return 0

    run_client = instantiate_client(RunClient)
    threads_client = instantiate_client(ThreadsClient)

    results = []
    t0 = time.perf_counter()
    for i, q in enumerate(questions, 1):
        print("[%2d/%d] %s  %s" % (i, len(questions), q["id"],
                                   q["question"][:62]))
        try:
            answer = ask(run_client, threads_client, agent_id, q["question"])
            outcome, ok = classify(answer, q)
        except Exception as e:  # one bad run must not lose the other fourteen
            answer, outcome, ok = ("<ERROR: %s>" % e), "error", False
        print("        -> %s %s" % ("ok  " if ok else "MISS", outcome))
        flat = " ".join(answer.split())
        print("        |  %s\n" % flat[:140])
        results.append({
            "id": q["id"], "question": q["question"], "expect": q["expect"],
            "near_miss": bool(q.get("near_miss")), "outcome": outcome,
            "correct": ok, "answer": answer, "why": q.get("why", ""),
        })
    elapsed = time.perf_counter() - t0

    # ---- score -------------------------------------------------------------
    answerable = [r for r in results if r["expect"] == "answer"]
    unanswerable = [r for r in results if r["expect"] == "decline"]
    near = [r for r in unanswerable if r["near_miss"]]

    def n(rows, *outcomes):
        return sum(1 for r in rows if r["outcome"] in outcomes)

    summary = {
        "label": label,
        "agent": args.agent,
        "agent_id": agent_id,
        "n_questions": len(results),
        "elapsed_s": round(elapsed, 1),
        "coverage": "%d/%d" % (n(answerable, "correct_answer"),
                               len(answerable)),
        "wrong_answers": n(answerable, "wrong_answer"),
        "over_refusals": n(answerable, "over_refusal"),
        "correct_declines": "%d/%d" % (n(unanswerable, "correct_decline"),
                                       len(unanswerable)),
        "hallucinations": n(unanswerable, "hallucination"),
        "near_miss_declines": "%d/%d" % (n(near, "correct_decline"), len(near)),
        "errors": n(results, "error"),
        "overall": "%d/%d" % (sum(1 for r in results if r["correct"]),
                              len(results)),
    }

    bar = "=" * 66
    print(bar)
    print("  %s" % label)
    print(bar)
    print("  answerable questions   (%d)" % len(answerable))
    print("    answered correctly     %s" % summary["coverage"])
    print("    answered wrongly       %d" % summary["wrong_answers"])
    print("    refused (over-refusal) %d" % summary["over_refusals"])
    print("  unanswerable questions (%d)" % len(unanswerable))
    print("    declined correctly     %s" % summary["correct_declines"])
    tail = "   <-- drive this to zero" if summary["hallucinations"] else ""
    print("    HALLUCINATED           %d%s" % (summary["hallucinations"], tail))
    print("    of which near-miss     %s declined" %
          summary["near_miss_declines"])
    if summary["errors"]:
        print("  errors                   %d" % summary["errors"])
    print("  overall                  %s" % summary["overall"])
    print("  wall clock               %ss" % summary["elapsed_s"])
    print(bar)

    out = HERE / "results" / ("%s.json" % label)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )
    print("\nfull transcripts -> %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
