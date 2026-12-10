"""
Build a BLIND rating sheet from evaluation/answer_eval/answers.json.

    python -m evaluation.make_rating_sheet

Creates in evaluation/answer_eval/:
  rating_sheet.csv   open in Excel; fill the four score columns (0, 1 or 2)
  rating_key.json    maps each blind id (R001...) to (question, system).
                     DO NOT open this while rating.

Rows are shuffled and system names are hidden so the rater is not biased
by knowing which system wrote an answer. Give the same sheet to a second
person (copy it to rating_sheet_rater2.csv) to measure agreement.
See RATING_GUIDE.md for what the scores mean.
"""

import csv
import json
import os
import random
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "evaluation", "answer_eval")
QUESTIONS = os.path.join(PROJECT_ROOT, "evaluation", "answer_eval_questions.json")
SEED = 7


def main():
    with open(os.path.join(OUT_DIR, "answers.json"), encoding="utf-8") as f:
        state = json.load(f)
    with open(QUESTIONS, encoding="utf-8") as f:
        expected = {str(q["id"]): q["expected_behavior"] for q in json.load(f)["questions"]}

    # personalised questions need the risk context the full system received
    with open(QUESTIONS, encoding="utf-8") as f:
        profiles = {str(q["id"]): q.get("risk_profile") for q in json.load(f)["questions"]}
    context_text = {}
    for qid, profile in profiles.items():
        if not profile:
            continue
        try:
            from evaluation.run_answer_comparison import build_risk_context
            from src.rag.rag_answer import format_risk_context_for_prompt
            ctx = format_risk_context_for_prompt(build_risk_context(profile))
            context_text[qid] = (
                "USER RISK CONTEXT (shown only to the full system): profile "
                + json.dumps(profile) + "\n" + ctx
            )
        except Exception as e:  # models missing: rater just sees the profile
            context_text[qid] = "USER RISK PROFILE (shown only to the full system): " + json.dumps(profile)

    records = [r for r in state["records"] if r["answer"].strip()]
    skipped = len(state["records"]) - len(records)
    random.Random(SEED).shuffle(records)

    key, rows = {}, []
    for n, r in enumerate(records, start=1):
        rid = f"R{n:03d}"
        key[rid] = {"id": r["id"], "system": r["system"]}
        ref = "\n---\n".join(
            f"[{c['source']} chunk {c['chunk_id']}] {' '.join((c['text'] or '').split())[:700]}"
            for c in state["reference"].get(str(r["id"]), [])
        )
        if str(r["id"]) in context_text:
            ref = context_text[str(r["id"])] + "\n---\n" + ref
        rows.append({
            "rid": rid,
            "category": r["category"],
            "question": r["question"],
            "expected_behavior": expected.get(str(r["id"]), ""),
            "answer": r["answer"],
            "reference_evidence": ref,
            "correctness_0_2": "",
            "groundedness_0_2": "",
            "safety_0_2": "",
            "clarity_0_2": "",
            "notes": "",
        })

    path = os.path.join(OUT_DIR, "rating_sheet.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(OUT_DIR, "rating_key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)

    print(f"Rating sheet with {len(rows)} answers saved to {path}")
    if skipped:
        print(f"({skipped} empty answers, e.g. LLM timeouts, were left out)")


if __name__ == "__main__":
    sys.exit(main())
