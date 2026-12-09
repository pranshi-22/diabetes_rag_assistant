"""
Labelled retrieval evaluation (semantic FAISS vs. semantic + CrossEncoder).

Run from the project root (needs the FAISS index and the embedding /
reranker models, so run it on your own machine after build_vector_store):

    python -m evaluation.retrieval_eval_labeled                       (strict gold v1)
    python -m evaluation.retrieval_eval_labeled --gold retrieval_gold_v2   (broader gold v2)

Relevance definition
--------------------
A retrieved chunk is RELEVANT to a question if its text contains at least
one of that question's `relevant_phrases` in evaluation/retrieval_gold.json
(facts that actually answer the question, written by reading the source
documents). This is stricter and more meaningful than query-word overlap,
and it still works if you re-chunk the documents.

Metrics: Hit@k, Precision@k, Recall@k, MRR, for k = 1, 3, 5.
Recall@k = (relevant chunks in top-k) / (all relevant chunks in the corpus).

Limitations: 12 questions, phrase matching is a proxy for human judgement.
"""

import json
import os
import re
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse  # noqa: E402

_parser = argparse.ArgumentParser()
_parser.add_argument(
    "--gold",
    default="retrieval_gold",
    help="gold file in evaluation/ without .json (retrieval_gold or retrieval_gold_v2)",
)
_args, _ = _parser.parse_known_args()

GOLD_NAME = _args.gold
SUFFIX = "" if GOLD_NAME == "retrieval_gold" else "_" + GOLD_NAME.replace("retrieval_gold_", "")
GOLD_PATH = os.path.join(PROJECT_ROOT, "evaluation", GOLD_NAME + ".json")
METADATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "knowledge_base", "vector_store", "metadata.json"
)
OUT_PATH = os.path.join(PROJECT_ROOT, "evaluation", f"retrieval_labeled_results{SUFFIX}.json")
KS = (1, 3, 5)


def norm(text):
    text = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return re.sub(r"\s+", " ", text)


def is_relevant(chunk_text, phrases):
    t = norm(chunk_text)
    return any(norm(p) in t for p in phrases)


def corpus_relevant_count(metadata, phrases):
    return sum(is_relevant(m["text"], phrases) for m in metadata)


def score_ranking(flags, total_relevant, ks=KS):
    """flags: list of booleans (relevance by rank)."""
    out = {}
    for k in ks:
        top = flags[:k]
        out[f"hit@{k}"] = float(any(top))
        out[f"precision@{k}"] = sum(top) / k
        out[f"recall@{k}"] = (sum(top) / total_relevant) if total_relevant else 0.0
    rr = 0.0
    for i, f in enumerate(flags, start=1):
        if f:
            rr = 1.0 / i
            break
    out["rr"] = rr
    return out


def evaluate(gold, metadata, retrieve_fn, rerank_fn):
    rows = {"semantic": [], "reranked": []}
    problems = []

    for item in gold:
        phrases = item["relevant_phrases"]
        total_rel = corpus_relevant_count(metadata, phrases)
        if total_rel == 0:
            problems.append(f"Q{item['id']}: no chunk in the corpus contains a gold phrase")

        retrieved = retrieve_fn(item["question"])
        reranked = rerank_fn(item["question"], [dict(d) for d in retrieved])

        for name, docs in (("semantic", retrieved), ("reranked", reranked)):
            flags = [is_relevant(d["text"], phrases) for d in docs]
            s = score_ranking(flags, total_rel)
            s["id"] = item["id"]
            s["total_relevant_in_corpus"] = total_rel
            rows[name].append(s)

    summary = {}
    for name, lst in rows.items():
        keys = [k for k in lst[0] if k not in ("id", "total_relevant_in_corpus")]
        summary[name] = {k: float(np.mean([r[k] for r in lst])) for k in keys}
        summary[name]["mrr"] = summary[name].pop("rr")
    return rows, summary, problems


def main():
    from src.rag.rag_answer import retrieve, rerank, RETRIEVE_TOP_K

    with open(GOLD_PATH, encoding="utf-8") as f:
        gold = json.load(f)
    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    rows, summary, problems = evaluate(
        gold,
        metadata,
        lambda q: retrieve(q, RETRIEVE_TOP_K),
        lambda q, docs: rerank(q, docs, RETRIEVE_TOP_K),
    )

    print("\n" + "=" * 70)
    print(f"LABELLED RETRIEVAL EVALUATION (n = {len(gold)} questions)")
    print("=" * 70)
    header = f"{'metric':<14}{'semantic':>12}{'reranked':>12}"
    print(header)
    for k in summary["semantic"]:
        print(f"{k:<14}{summary['semantic'][k]:>12.3f}{summary['reranked'][k]:>12.3f}")
    for p in problems:
        print("WARNING:", p)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_question": rows, "warnings": problems}, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
