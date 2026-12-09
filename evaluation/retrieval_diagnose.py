"""
Per-question retrieval diagnosis. Run from the project root:

    python -m evaluation.retrieval_diagnose

For every gold question it prints
  * the rank of the first RELEVANT chunk in the semantic and reranked lists
    ("-" = not among the candidates at all)
  * for failures: what the reranker put at rank 1, and the chunk that
    actually holds the answer, so you can judge by eye whether the metric
    or the retrieval is wrong.

Saves the same text to evaluation/retrieval_diagnosis.txt
"""

import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import evaluation.retrieval_eval_labeled as ev  # noqa: E402

OUT_PATH = os.path.join(PROJECT_ROOT, "evaluation", f"retrieval_diagnosis{ev.SUFFIX}.txt")


def first_relevant_rank(docs, phrases):
    for rank, d in enumerate(docs, start=1):
        if ev.is_relevant(d["text"], phrases):
            return rank
    return None


def short(text, n=230):
    return " ".join(text.split())[:n] + ("..." if len(text.split()) > 0 and len(" ".join(text.split())) > n else "")


def diagnose(gold, metadata, retrieve_fn, rerank_fn):
    lines = []
    sem_ranks, rer_ranks = [], []

    for item in gold:
        phrases = item["relevant_phrases"]
        semantic = retrieve_fn(item["question"])
        reranked = rerank_fn(item["question"], [dict(d) for d in semantic])

        r_sem = first_relevant_rank(semantic, phrases)
        r_rer = first_relevant_rank(reranked, phrases)
        sem_ranks.append(r_sem)
        rer_ranks.append(r_rer)

        fmt = lambda r: "-" if r is None else str(r)
        lines.append(
            f"Q{item['id']:<2} semantic rank: {fmt(r_sem):>2} | reranked rank: {fmt(r_rer):>2} | {item['question']}"
        )

        if r_rer != 1:
            top1 = reranked[0]
            lines.append(f"     reranker's #1  (chunk {top1.get('chunk_id')}): {short(top1['text'])}")
            holder = next((m for m in metadata if ev.is_relevant(m["text"], phrases)), None)
            if holder:
                lines.append(f"     answer is in   (chunk {holder.get('chunk_id')}): {short(holder['text'])}")
            lines.append("")

    pool = len(retrieve_fn(gold[0]["question"]))
    lines.append(f"Candidate pool per question: {pool}")
    lines.append(
        f"Relevant chunk NOT in the candidate pool for "
        f"{sum(r is None for r in sem_ranks)} of {len(gold)} questions"
    )
    lines.append(
        f"Relevant chunk found but not ranked #1 by reranker for "
        f"{sum(1 for r in rer_ranks if r not in (None, 1))} questions"
    )
    return "\n".join(lines)


def main():
    from src.rag.rag_answer import retrieve, rerank, RETRIEVE_TOP_K

    gold = json.load(open(ev.GOLD_PATH, encoding="utf-8"))
    metadata = json.load(open(ev.METADATA_PATH, encoding="utf-8"))

    text = diagnose(
        gold,
        metadata,
        lambda q: retrieve(q, RETRIEVE_TOP_K),
        lambda q, docs: rerank(q, docs, RETRIEVE_TOP_K),
    )

    print("\n" + "=" * 70 + "\nRETRIEVAL DIAGNOSIS\n" + "=" * 70)
    print(text)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
