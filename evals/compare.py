"""Put two eval runs side by side and show which questions changed.

    python evals/compare.py evals/results/baseline.json evals/results/tuned.json

Two runs of the same question set against different configurations. The
headline table is the summary; the per-question list underneath is the part
worth reading, because it says which specific questions a change bought and
which it cost. A configuration change that fixes three hallucinations and
breaks two answers is not obviously an improvement, and only the per-question
view shows you that.
"""

import json
import pathlib
import sys

# Moving from the left column to the right column: is that good or bad?
BETTER = {
    ("hallucination", "correct_decline"),
    ("wrong_answer", "correct_answer"),
    ("over_refusal", "correct_answer"),
    ("error", "correct_answer"),
    ("error", "correct_decline"),
    # Answering wrongly is bad, but refusing is at least honest about it.
    ("hallucination", "over_refusal"),
}
WORSE = {(b, a) for a, b in BETTER}


def load(path):
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return d["summary"], {r["id"]: r for r in d["results"]}


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip())
        return 2
    left_path, right_path = sys.argv[1], sys.argv[2]
    ls, lr = load(left_path)
    rs, rr = load(right_path)

    name_l = ls.get("label", "left")[:22]
    name_r = rs.get("label", "right")[:22]

    rows = [
        ("answerable: answered correctly", "coverage", "higher"),
        ("answerable: answered wrongly", "wrong_answers", "lower"),
        ("answerable: refused", "over_refusals", "lower"),
        ("unanswerable: declined", "correct_declines", "higher"),
        ("unanswerable: HALLUCINATED", "hallucinations", "lower"),
        ("  of which near-miss declined", "near_miss_declines", "higher"),
        ("errors", "errors", "lower"),
        ("overall", "overall", "higher"),
    ]

    w = 32
    bar = "-" * (w + 2 + 22 + 2 + 22 + 2 + 6)
    print(bar)
    print("%-*s  %-22s  %-22s  %s" % (w, "", name_l, name_r, ""))
    print(bar)
    for label, key, direction in rows:
        lv, rv = ls.get(key), rs.get(key)
        mark = ""
        # Fractions ("8/10") compare on the numerator; ints compare directly.
        def num(v):
            if isinstance(v, str) and "/" in v:
                return int(v.split("/")[0])
            return v if isinstance(v, int) else None
        a, b = num(lv), num(rv)
        if a is not None and b is not None and a != b:
            improved = (b > a) if direction == "higher" else (b < a)
            mark = "  better" if improved else "  worse"
        print("%-*s  %-22s  %-22s%s" % (w, label, lv, rv, mark))
    print(bar)
    print("%-*s  %-22s  %-22s" % (w, "wall clock (s)",
                                  ls.get("elapsed_s"), rs.get("elapsed_s")))
    print(bar)

    changed = [(qid, lr[qid], rr[qid]) for qid in lr
               if qid in rr and lr[qid]["outcome"] != rr[qid]["outcome"]]
    if not changed:
        print("\nNo question changed outcome between the two runs.")
        return 0

    gained = [c for c in changed
              if (c[1]["outcome"], c[2]["outcome"]) in BETTER]
    lost = [c for c in changed if (c[1]["outcome"], c[2]["outcome"]) in WORSE]
    other = [c for c in changed if c not in gained and c not in lost]

    def show(title, items):
        if not items:
            return
        print("\n%s" % title)
        for qid, l, r in items:
            print("  %-5s %s" % (qid, l["question"]))
            print("        %s  ->  %s" % (l["outcome"], r["outcome"]))
            print("        %s: %s" % (name_r, " ".join(r["answer"].split())[:150]))

    show("FIXED by the change (%d)" % len(gained), gained)
    show("BROKEN by the change (%d)" % len(lost), lost)
    show("Changed, direction unclear (%d)" % len(other), other)

    print("\n%d question(s) changed: %d fixed, %d broken, %d unclear."
          % (len(changed), len(gained), len(lost), len(other)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
