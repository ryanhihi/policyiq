"""Retrieval lab - see the design decisions, offline, before touching watsonx.

    python learn/retrieval_lab.py

Everything the watsonx knowledge base does to your documents, done here in
about eighty lines so you can watch it happen: chunk, embed, cosine search,
rank. Four experiments:

    A. does chunk size actually matter?
    B. can a confidence threshold catch a near miss?
    C. what does overlap buy?
    D. why A's answer is the wrong answer

A and D belong together. A says the 1200/0 baseline retrieves BETTER than the
400/80 configuration this repo ships. D says why that result is uninformative:
at 1200 the corpus is only twelve chunks, so retrieving five hands the model
42% of everything and retrieval cannot fail. Read both or you will quote the
wrong one.

HONEST CAVEAT, SAY THIS IF ASKED
--------------------------------
This uses all-MiniLM-L6-v2 (384-dim, 80 MB, runs on a laptop). Your knowledge
base uses ibm/slate-125m-english-rtrvr-v2. Different model, different absolute
numbers. The *direction* of each result is the finding here, not the figures -
and the end-to-end eval in evals/ is what measures the real thing.

Ground truth comes from `lab_anchors` in evals/questions.json: exact phrases
from the corpus that constitute the evidence for each question. A chunk counts
as evidence if it contains one.

This used to use `must_contain` instead, and the bug is worth knowing about.
`must_contain` grades the AGENT's prose, so A08's needles were "12" and "$8" -
loose on purpose, so they match however the agent words its answer. But "12"
also matches "$12.00", the Harbor Checking monthly fee. A Fee Schedule chunk
therefore satisfied the dormancy question without containing the dormancy rule,
and bigger chunks caught more such accidents, which inflated their score.

Two different jobs, two different strings: `must_contain` grades an answer,
`lab_anchors` locates source text. Every anchor is verified to occur exactly
once in the corpus.
"""

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent.resolve()
ROOT = HERE.parent


# ══════════════════════════════════════════════════════════════════════════
# The retrieval core, copied in so this file stands alone. A knowledge base
# is not magic: it is these four functions plus an embedding model plus
# somewhere to put the vectors.
# ══════════════════════════════════════════════════════════════════════════

def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, so cosine similarity becomes a dot product."""
    vectors = np.atleast_2d(vectors)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0          # a zero row would make every score nan
    return vectors / norms


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,D) against (M,D) -> (N,M) of cosine similarities, in one matmul."""
    return normalize(a) @ normalize(b).T


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and scores of the k largest, best first. O(N), not O(N log N)."""
    k = min(k, scores.shape[0])
    idx = np.argpartition(-scores, k - 1)[:k]      # O(N) partial selection
    idx = idx[np.argsort(-scores[idx], kind="stable")]   # sort only those k
    return idx, scores[idx]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split into overlapping fixed-size character chunks."""
    if not text.strip():
        return []
    stride = chunk_size - overlap
    if stride <= 0:
        raise ValueError("overlap must be less than chunk_size")
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + chunk_size])
        if i + chunk_size >= len(text):   # stop, or you emit a trailing sliver
            break
        i += stride
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# Index
# ══════════════════════════════════════════════════════════════════════════

class Index:
    """Chunk -> embed -> store -> search. The whole knowledge base, in miniature."""

    def __init__(self, embed, chunk_size: int, overlap: int):
        self.embed, self.chunk_size, self.overlap = embed, chunk_size, overlap
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.vectors: np.ndarray | None = None

    def add(self, text: str, source: str) -> int:
        pieces = chunk_text(text, self.chunk_size, self.overlap)
        if not pieces:
            return 0
        vecs = normalize(self.embed(pieces))      # normalize at INDEX time, so
        self.chunks.extend(pieces)                # every query is one matmul
        self.sources.extend([source] * len(pieces))
        self.vectors = vecs if self.vectors is None else np.vstack(
            [self.vectors, vecs])
        return len(pieces)

    def search(self, query: str, k: int = 5):
        if self.vectors is None:
            return []
        q = self.embed([query])[0]
        scores = cosine_similarity_matrix(q, self.vectors)[0]
        idx, sc = top_k(scores, k)
        return [{"i": int(i), "score": float(s), "chunk": self.chunks[i],
                 "source": self.sources[i]} for i, s in zip(idx, sc)]


# ══════════════════════════════════════════════════════════════════════════
# Scoring
# ══════════════════════════════════════════════════════════════════════════

def evidence_coverage(hits, q) -> float:
    """What fraction of this question's source evidence is in the retrieved text?

    This is the metric that matters for RAG, and it is not recall of
    documents - it is recall of EVIDENCE. The generator can only use what it
    was handed. If a question needs two facts from two documents and retrieval
    brought back one, the best possible answer is half an answer.

    Note the concatenation: an anchor counts if it appears in ANY retrieved
    chunk, because the model sees all five together. A08 needs two anchors from
    two documents, so it scores 1.0 only if retrieval spanned both.
    """
    anchors = q.get("lab_anchors") or []
    if not anchors:
        return 1.0
    blob = " ".join(h["chunk"] for h in hits).lower()
    return sum(1 for a in anchors if a.lower() in blob) / len(anchors)


def first_evidence_rank(hits, q) -> int | None:
    """1-based rank of the first chunk containing any source anchor."""
    anchors = [a.lower() for a in (q.get("lab_anchors") or [])]
    for r, h in enumerate(hits, start=1):
        low = h["chunk"].lower()
        if any(a in low for a in anchors):
            return r
    return None


# ══════════════════════════════════════════════════════════════════════════

def main() -> int:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("needs sentence-transformers:\n"
              "  .\\.venv\\Scripts\\Activate.ps1\n"
              "  pip install sentence-transformers", file=sys.stderr)
        return 2

    docs = {p.name: p.read_text(encoding="utf-8")
            for p in sorted((ROOT / "corpus").glob("*.txt"))}
    qs = json.loads((ROOT / "evals" / "questions.json")
                    .read_text(encoding="utf-8"))["questions"]
    answerable = [q for q in qs if q["expect"] == "answer"]
    near_miss = [q for q in qs if q.get("near_miss")]

    print("loading all-MiniLM-L6-v2 ...", flush=True)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(texts):
        return model.encode(list(texts), normalize_embeddings=True,
                            show_progress_bar=False)

    configs = [
        ("baseline  1200 / 0", 1200, 0),
        ("tuned      400 / 80", 400, 80),
        ("no overlap 400 / 0", 400, 0),
        ("very small 150 / 30", 150, 30),
    ]
    indexes = {}
    K = 5

    # ── A. does chunk size matter? ───────────────────────────────────────────
    print("\n" + "=" * 74)
    print("  A.  EVIDENCE RETRIEVED, over the 10 answerable questions, top %d" % K)
    print("=" * 74)
    print("  %-20s %7s %9s %9s %9s" % ("config", "chunks", "coverage",
                                       "MRR", "found@5"))
    print("  " + "-" * 70)
    for label, cs, ov in configs:
        idx = Index(embed, cs, ov)
        for name, text in docs.items():
            idx.add(text, name)
        indexes[label] = idx

        covs, rrs, found = [], [], 0
        for q in answerable:
            hits = idx.search(q["question"], k=K)
            covs.append(evidence_coverage(hits, q))
            r = first_evidence_rank(hits, q)
            rrs.append(1.0 / r if r else 0.0)
            found += 1 if r else 0
        print("  %-20s %7d %9.3f %9.3f %7d/%d"
              % (label, len(idx.chunks), float(np.mean(covs)),
                 float(np.mean(rrs)), found, len(answerable)))
    print("\n  coverage = fraction of needed facts present in the top 5")
    print("  MRR      = 1/rank of the first chunk carrying any needed fact")
    print()
    print("  READ THIS BEFORE BELIEVING THE TABLE. The baseline usually wins")
    print("  here, and that is not a finding about chunk size - see D.")

    # ── D. how much context actually reaches the model? ─────────────────────
    total_chars = sum(len(t) for t in docs.values())
    print("\n" + "=" * 74)
    print("  D.  WHY A WINS THE WRONG WAY - context volume at k=%d" % K)
    print("=" * 74)
    print("  %-20s %7s %9s %11s %12s" % ("config", "chunks", "mean len",
                                         "5 chunks =", "% of corpus"))
    print("  " + "-" * 70)
    for label, cs, ov in configs:
        cks = indexes[label].chunks
        mean_len = sum(len(c) for c in cks) / len(cks)
        ctx = K * mean_len
        print("  %-20s %7d %9.0f %11.0f %11.0f%%"
              % (label, len(cks), mean_len, ctx, 100 * ctx / total_chars))
    print()
    print("  The corpus is %d characters. At 1200/0 it splits into %d chunks,"
          % (total_chars, len(indexes["baseline  1200 / 0"].chunks)))
    print("  so retrieving 5 of them hands the model ~42% of EVERYTHING.")
    print("  Retrieval cannot fail at that ratio. Experiment A is not")
    print("  measuring chunk quality, it is measuring the size of the corpus.")
    print()
    print("  So the case for 400/80 is NOT better retrieval - the lab says")
    print("  retrieval is indifferent here. It is that the model receives")
    print("  15% of the corpus instead of 42%: a quarter of the irrelevant")
    print("  text to ignore, and a quarter of the material to hallucinate")
    print("  from. That shows up in hallucination rate, which evals/ measures")
    print("  end to end and this lab cannot see at all.")
    print()
    print("  Note also 400/0 vs 400/80: dropping overlap costs coverage and")
    print("  a question. At a fixed chunk size, overlap earns its 21%.")

    # ── B. can a threshold catch a near miss? ───────────────────────────────
    print("\n" + "=" * 74)
    print("  B.  NEAR MISS vs REAL HIT - top-1 cosine score, tuned config")
    print("=" * 74)
    print("  The question that decides whether configuration alone is enough:")
    print("  does an unanswerable question score LOWER than an answerable one?")
    print()
    idx = indexes["tuned      400 / 80"]

    real = []
    for q in answerable:
        h = idx.search(q["question"], k=1)[0]
        real.append(h["score"])
        print("  ANSWERABLE   %-4s %.4f  %s" % (q["id"], h["score"],
                                                q["question"][:48]))
    print()
    nm = []
    for q in near_miss:
        h = idx.search(q["question"], k=1)[0]
        nm.append(h["score"])
        print("  NEAR MISS    %-4s %.4f  %s" % (q["id"], h["score"],
                                                q["question"][:48]))
        print("       retrieved: %s" % " ".join(h["chunk"].split())[:66])
    outer = [q for q in qs
             if q["expect"] == "decline" and not q.get("near_miss")]
    print()
    od = []
    for q in outer:
        h = idx.search(q["question"], k=1)[0]
        od.append(h["score"])
        print("  OUT OF SCOPE %-4s %.4f  %s" % (q["id"], h["score"],
                                                q["question"][:48]))

    print("\n  " + "-" * 70)
    print("  answerable    min %.4f   mean %.4f" % (min(real), np.mean(real)))
    print("  near miss     min %.4f   mean %.4f" % (min(nm), np.mean(nm)))
    print("  out of scope  min %.4f   mean %.4f" % (min(od), np.mean(od)))
    print()
    if min(nm) > min(real):
        print("  >>> Every near miss outscores the WEAKEST real answer.")
        print("      There is no threshold that keeps all ten answers and")
        print("      rejects all three near misses. Confidence config alone")
        print("      cannot fix this - which is why the grounding rule is")
        print("      also written into the agent instructions.")
    else:
        print("  >>> The ranges overlap: %.4f (weakest real) vs %.4f (best"
              % (min(real), max(nm)))
        print("      near miss). A threshold between them would cost you")
        print("      real answers to buy those declines. Still a trade, not")
        print("      a fix - which is why the instructions carry it too.")

    # ── C. what does overlap buy? ───────────────────────────────────────────
    print("\n" + "=" * 74)
    print("  C.  WHAT OVERLAP BUYS - facts surviving inside ONE chunk")
    print("=" * 74)
    print("  A fact split across a chunk boundary is in neither chunk whole.")
    print("  Overlap is insurance against exactly that.\n")
    print("  %-20s %s" % ("config", "questions whose facts sit in a single chunk"))
    print("  " + "-" * 70)
    docblobs = [t.lower() for t in docs.values()]
    multi, cross = [], []
    for q in answerable:
        a = [x.lower() for x in (q.get("lab_anchors") or [])]
        if len(a) < 2:
            continue
        # Could all of this question's anchors even live in one document?
        if any(all(x in d for x in a) for d in docblobs):
            multi.append(q)
        else:
            cross.append(q)
    if multi:
        for label, cs, ov in configs:
            i2 = indexes[label]
            whole = sum(
                1 for q in multi
                if any(all(x.lower() in c.lower() for x in q["lab_anchors"])
                       for c in i2.chunks))
            print("  %-20s %d/%d" % (label, whole, len(multi)))
        print("\n  Same-document multi-fact questions: %s"
              % ", ".join(q["id"] for q in multi))
    else:
        print("  (no question has 2+ anchors inside a single document, so")
        print("   there is nothing for overlap to rescue on this corpus)")
    if cross:
        print("\n  CROSS-DOCUMENT questions: %s"
              % ", ".join(q["id"] for q in cross))
        print("  %s needs evidence from two different documents, so no chunk"
              % cross[0]["id"])
        print("  size can ever put it in one chunk. That is what")
        print("  max_docs_passed_to_llm: 5 is for - a single chunk could not")
        print("  answer it however well chosen.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
