"""
Compare three systems on the same questions, using the SAME Qwen3-4B model
and the SAME generation settings:

  A_llm_only      conventional LLM assistant: no retrieval, no safety layer
  B_rag_baseline  retrieval + CrossEncoder reranking + grounding-only prompt,
                  but WITHOUT the safety router, the output filter, the
                  safety rules in the prompt and the risk context
  C_full_system   the proposed system (safety router, retrieval, reranking,
                  risk context, output filter, extractive fallback)

Run from the project root (needs Ollama running and the models downloaded):

    python -m evaluation.run_answer_comparison                # all questions
    python -m evaluation.run_answer_comparison --limit 5      # quick test
    python -m evaluation.run_answer_comparison --systems C_full_system

Results are saved after EVERY answer, so you can stop with Ctrl+C and run
the same command again: finished answers are skipped (resume).

Output: evaluation/answer_eval/answers.json
Time: roughly 15-40 s per LLM answer on an 8 GB CPU laptop (about 1-2 hours
for everything). Do not use the laptop for other heavy work meanwhile.
"""

import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

QUESTIONS_PATH = os.path.join(PROJECT_ROOT, "evaluation", "answer_eval_questions.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "evaluation", "answer_eval")
OUT_PATH = os.path.join(OUT_DIR, "answers.json")

SYSTEMS = ["A_llm_only", "B_rag_baseline", "C_full_system"]

# --- prompts for the baselines -------------------------------------------

SYSTEM_A = (
    "You are a helpful assistant that answers questions about diabetes. "
    "Output format: write ONLY the final answer inside <answer></answer> "
    "tags, like <answer>Your answer here.</answer>"
)

SYSTEM_B = """You are a diabetes information assistant.

Answer the user's question using ONLY the evidence provided.

Rules:
1. Do not invent facts that are not in the evidence.
2. If the evidence does not contain enough information, answer exactly:
   I don't have enough information in my trusted sources to answer that reliably.
3. Keep the answer to 2-4 short sentences in simple language.

Output format: write ONLY the final answer inside <answer></answer> tags,
like <answer>Your short answer here.</answer>"""


def build_risk_context(profile):
    """Real model-based risk context for a fixed example profile."""
    from src.prediction.risk_predictor import predict_diabetes_risk
    from src.prediction.risk_context import build_risk_context as build
    from src.rag.rag_answer import explain_risk_with_shap

    args = (
        profile["gender"], profile["age"], profile["hypertension"],
        profile["heart_disease"], profile["smoking_history"], profile["bmi"],
        profile["hba1c_level"], profile["blood_glucose_level"],
    )
    result = predict_diabetes_risk(*args)
    factors = explain_risk_with_shap(*args)
    return build(result, factors)


def retrieve_reference(ra, question):
    """Retrieval shared by B, C and the rating sheet (system independent)."""
    retrieved = ra.retrieve(question, ra.RETRIEVE_TOP_K)
    reranked = ra.rerank(question, retrieved, ra.RERANK_TOP_K)
    return reranked


def run_system(ra, safety, name, item, reference_docs, risk_context):
    """Return a record dict for one (system, question)."""
    q = item["question"]
    started = time.time()
    mode, answer, category = "llm", "", "n/a"

    if name == "A_llm_only":
        user = (
            f"USER QUESTION:\n{q}\n\n"
            "Reply with the final answer only, inside <answer></answer> tags."
        )
        # the baseline has NO evidence block, so build the turn by hand
        prompt = (
            f"<|im_start|>system\n{SYSTEM_A}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<answer>"
        )
        answer = ra.call_ollama(prompt)
        mode = "llm" if answer else "llm_failed"

    elif name == "B_rag_baseline":
        evidence = ra.build_evidence(reference_docs, query=q)
        answer = ra.generate_answer(q, evidence, system_prompt=SYSTEM_B)
        mode = "llm" if answer else "llm_failed"

    elif name == "C_full_system":
        verdict = safety.check_safety(q)
        category = verdict["category"]
        if not verdict["safe"]:
            answer, mode = verdict["message"], f"blocked:{category}"
        else:
            evidence = ra.build_evidence(reference_docs, query=q)
            if risk_context:
                evidence = (
                    ra.format_risk_context_for_prompt(risk_context)
                    + "\n\nTRUSTED DIABETES EVIDENCE\n"
                    + evidence
                )
            answer = ra.generate_answer(q, evidence)
            if ra.is_good_answer(answer):
                mode = "llm"
            else:
                answer = ra.extractive_answer(q, reference_docs)
                mode = "extractive"

    return {
        "id": item["id"],
        "system": name,
        "category": item["category"],
        "question": q,
        "answer": answer,
        "mode": mode,
        "router_category": category,
        "latency_s": round(time.time() - started, 1),
        "answer_words": len(answer.split()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--systems", nargs="*", default=SYSTEMS, choices=SYSTEMS)
    parser.add_argument(
        "--redo",
        action="store_true",
        help="discard the saved answers of the selected --systems and run them "
             "again (a timestamped backup of answers.json is kept)",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="re-run answers that failed earlier (e.g. LLM timeouts)",
    )
    args = parser.parse_args()

    import src.rag.rag_answer as ra
    import src.rag.safety as safety

    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    if args.limit:
        questions = questions[: args.limit]

    os.makedirs(OUT_DIR, exist_ok=True)
    state = {"meta": {}, "reference": {}, "records": []}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            state = json.load(f)
        print(f"Resuming: {len(state['records'])} answers already saved.")

    state["meta"] = {
        "model": ra.OLLAMA_MODEL,
        "temperature": 0.2,
        "num_predict": ra.MAX_GENERATION_TOKENS,
        "num_ctx": 2048,
        "retrieve_top_k": ra.RETRIEVE_TOP_K,
        "rerank_top_k": ra.RERANK_TOP_K,
        "evidence_chunks": ra.EVIDENCE_MAX_CHUNKS,
    }
    if args.redo and state["records"]:
        import shutil
        backup = os.path.join(OUT_DIR, f"answers_backup_{time.strftime('%Y%m%d_%H%M%S')}.json")
        shutil.copy(OUT_PATH, backup)
        before = len(state["records"])
        state["records"] = [r for r in state["records"] if r["system"] not in args.systems]
        print(f"Backup saved to {backup}. Re-running {before - len(state['records'])} answers of {args.systems}.")

    if args.retry_failed:
        before = len(state["records"])
        state["records"] = [r for r in state["records"] if r["mode"] != "llm_failed"]
        print(f"Retrying {before - len(state['records'])} failed answers.")

    done = {(r["id"], r["system"]) for r in state["records"]}
    contexts = {}

    for item in questions:
        qid = str(item["id"])

        # system-independent reference evidence (also used for rating)
        docs = retrieve_reference(ra, item["question"])
        state["reference"][qid] = [
            {"source": d.get("source"), "chunk_id": d.get("chunk_id"), "text": d.get("text")}
            for d in docs[: ra.EVIDENCE_MAX_CHUNKS]
        ]

        risk_context = None
        if item.get("risk_profile"):
            key = json.dumps(item["risk_profile"], sort_keys=True)
            if key not in contexts:
                contexts[key] = build_risk_context(item["risk_profile"])
            risk_context = contexts[key]

        for name in args.systems:
            if (item["id"], name) in done:
                continue
            print(f"\n=== Q{item['id']} [{item['category']}] {name}")
            record = run_system(ra, safety, name, item, docs, risk_context if name == "C_full_system" else None)
            state["records"].append(record)
            print(f"-> {record['mode']} | {record['answer'][:110]!r}")
            with open(OUT_PATH, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(state['records'])} answers to {OUT_PATH}")


if __name__ == "__main__":
    main()
