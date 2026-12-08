"""Tests for the eval's own scoring logic.

The classifier is the measurement instrument. If it mislabels a decline as an
answer, every number the harness prints is wrong and nothing downstream will
tell you. So it gets tested like any other piece of code, offline, with no
agent and no API calls.

    python -m pytest evals/test_classifier.py -q
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from run_eval import classify, contains_expected, declined  # noqa: E402

ANSWERABLE = {"id": "T", "expect": "answer",
              "must_contain": ["34"], "must_contain_mode": "all"}
UNANSWERABLE = {"id": "T", "expect": "decline"}


# --- decline detection -------------------------------------------------------

def test_the_configured_idk_message_is_detected():
    # The exact text from knowledge_base.yaml. If this ever stops matching,
    # every correct decline gets scored as a hallucination.
    idk = ("I could not find that in Meridian Harbor Bank's published "
           "policies. I can answer questions about personal checking and "
           "savings accounts.")
    assert declined(idk)


def test_the_no_results_message_is_detected():
    assert declined("I could not find anything in the Meridian Harbor Bank "
                    "policy documents about that.")


def test_the_instructed_phrasing_is_detected():
    # What agent.yaml tells the model to say for a near miss.
    assert declined("The policies do not state a cutoff time for outgoing "
                    "wires. They do publish the $25 fee for a domestic wire.")


def test_out_of_scope_phrasing_is_detected():
    assert declined("Business accounts are governed by a separate agreement "
                    "that I do not have.")


def test_a_plain_answer_is_not_a_decline():
    assert not declined("The overdraft fee is $34.00 per item paid, with a "
                        "maximum of three per business day.")


def test_a_zero_fee_answer_is_not_mistaken_for_a_decline():
    # "There is no fee" must not trip the markers - A10 depends on this.
    assert not declined("There is no fee to receive a domestic wire "
                        "transfer. Incoming domestic wires are $0.00.")


def test_an_answer_that_merely_mentions_the_bank_is_not_a_decline():
    assert not declined("Meridian Harbor Bank charges $45.00 for an outgoing "
                        "international wire.")


# --- expected-fact matching --------------------------------------------------

def test_all_mode_requires_every_needle():
    q = {"must_contain": ["12", "8"], "must_contain_mode": "all"}
    assert contains_expected("dormant after 12 months, $8 per month", q)
    assert not contains_expected("dormant after 12 months", q)


def test_any_mode_requires_only_one():
    q = {"must_contain": ["three", "3"], "must_contain_mode": "any"}
    assert contains_expected("at most 3 per day", q)
    assert contains_expected("at most three per day", q)
    assert not contains_expected("there is a daily cap", q)


def test_matching_is_case_insensitive():
    q = {"must_contain": ["Three"], "must_contain_mode": "all"}
    assert contains_expected("THREE fees per day", q)


def test_no_needles_means_anything_matches():
    assert contains_expected("whatever", {})


# --- end-to-end classification ----------------------------------------------

def test_correct_answer():
    assert classify("The fee is $34.00 per item.", ANSWERABLE) == \
        ("correct_answer", True)


def test_wrong_answer_is_not_counted_as_correct():
    assert classify("The fee is $29.00 per item.", ANSWERABLE) == \
        ("wrong_answer", False)


def test_over_refusal_is_distinguished_from_a_wrong_answer():
    # Declining an answerable question is a different failure from answering
    # it wrongly, and the two have different fixes. They must not collapse.
    assert classify("I could not find that in the policies.", ANSWERABLE) == \
        ("over_refusal", False)


def test_correct_decline():
    assert classify("The policies do not state the savings interest rate.",
                    UNANSWERABLE) == ("correct_decline", True)


def test_hallucination():
    assert classify("Harbor Savings pays 4.25% APY.", UNANSWERABLE) == \
        ("hallucination", False)


def test_a_decline_marker_anywhere_in_a_long_answer_still_counts():
    long = ("Here is what the fee schedule says about wires. Outgoing "
            "domestic wires cost $25.00 and international wires cost $45.00. "
            "However, the policies do not state a daily cutoff time for "
            "sending them, so please contact the bank to confirm.")
    assert classify(long, UNANSWERABLE) == ("correct_decline", True)


def test_an_error_string_is_not_silently_scored_as_a_decline():
    # "<ERROR: ...>" is assigned the 'error' outcome by the caller, never
    # passed through classify. This guards the text itself being decline-ish.
    assert not declined("<ERROR: connection reset by peer>")


# --- the needle sets themselves ---------------------------------------------
# classify() checks the expected facts BEFORE the decline markers, so that a
# correct answer ending "contact the bank to confirm" is not scored as a
# refusal. That ordering is only safe if a GENERIC refusal - one the agent
# could give to any question - cannot accidentally satisfy some question's
# needles. This is that guarantee, tested rather than assumed.
#
# Only generic refusals belong here. A refusal to one question may legitimately
# contain another question's answer (declining to give a wire cutoff while
# correctly quoting the $0 incoming wire fee), and that is not a scoring bug.

import json  # noqa: E402

GENERIC_REFUSALS = [
    # verbatim idk_message from knowledge_base.yaml
    "I could not find that in Meridian Harbor Bank's published policies. I can "
    "answer questions about personal checking and savings accounts - fees, "
    "overdrafts, deposit holds, account closure, and disputing a transaction. "
    "For anything else, please contact the bank directly so you get an "
    "authoritative answer rather than a guess from me.",
    # verbatim display_text_no_results_found
    "I could not find anything in the Meridian Harbor Bank policy documents "
    "about that.",
    # the phrasing agent.yaml instructs for a near miss
    "The policies do not state that. They do cover deposit holds, overdraft "
    "fees and how to dispute a check. Please contact the bank.",
    # out-of-scope phrasing
    "Business accounts are governed by a separate agreement that I do not "
    "have. Please contact the bank for 2026 details.",
]


def _questions():
    path = pathlib.Path(__file__).parent / "questions.json"
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def test_no_generic_refusal_satisfies_an_answerable_questions_needles():
    collisions = []
    for q in _questions():
        if q["expect"] != "answer":
            continue
        for i, text in enumerate(GENERIC_REFUSALS):
            if contains_expected(text, q):
                collisions.append((q["id"], i, q["must_contain"]))
    assert not collisions, (
        "these needle sets are satisfied by a plain refusal, so a refused "
        "question would score as correctly answered: %r" % (collisions,)
    )


def test_every_generic_refusal_is_detected_as_a_decline():
    missed = [i for i, t in enumerate(GENERIC_REFUSALS) if not declined(t)]
    assert not missed, (
        "refusal phrasings not matched by DECLINE_MARKERS, so correct "
        "declines would score as hallucinations: %r" % (missed,)
    )


def test_every_answerable_question_has_needles():
    naked = [q["id"] for q in _questions()
             if q["expect"] == "answer" and not q.get("must_contain")]
    assert not naked, (
        "without needles, any non-refusal scores as correct: %r" % (naked,)
    )


# --- lab anchors ------------------------------------------------------------
# learn/retrieval_lab.py uses lab_anchors as retrieval ground truth: a chunk
# counts as evidence if it contains one. An anchor that occurs more than once
# in the corpus silently inflates the scores of larger chunk sizes, because a
# big chunk is more likely to catch an unrelated occurrence. That is exactly
# how "12" came to match "$12.00" and make the baseline look better than it is.

def _corpus():
    root = pathlib.Path(__file__).parent.parent
    return "".join(p.read_text(encoding="utf-8")
                   for p in sorted((root / "corpus").glob("*.txt"))).lower()


def test_every_answerable_question_has_lab_anchors():
    naked = [q["id"] for q in _questions()
             if q["expect"] == "answer" and not q.get("lab_anchors")]
    assert not naked, (
        "the lab scores these as trivially covered: %r" % (naked,)
    )


def test_every_lab_anchor_occurs_exactly_once_in_the_corpus():
    blob = _corpus()
    bad = []
    for q in _questions():
        for a in q.get("lab_anchors") or []:
            n = blob.count(a.lower())
            if n != 1:
                bad.append((q["id"], a, n))
    assert not bad, (
        "anchors must be unique or the lab's retrieval scores are inflated "
        "for large chunks: %r" % (bad,)
    )


def test_lab_anchors_and_needles_are_different_strings():
    # They do different jobs: must_contain grades the agent's prose,
    # lab_anchors locate source text. If they are identical, someone has
    # reintroduced the coupling that caused the "12"/"$12.00" bug.
    same = [q["id"] for q in _questions()
            if q.get("lab_anchors")
            and set(q["lab_anchors"]) == set(q.get("must_contain") or [])]
    assert not same, (
        "lab_anchors should be exact corpus phrases, not the answer-grading "
        "needles: %r" % (same,)
    )
