# Changes made in this audit/fix pass

## Bugs fixed
- train_xgboost.py: creates models/ before saving (Issue 2; explains missing artifact, Issue 1)
- test_risk_predictor.py and risk_predictor.main(): `HbA1c_level=` -> `hba1c_level=` (Issue 3)
- predict_diabetes_risk() now returns a safe "message" and range "warnings" (Issue 4)
- risk_predictor.py: removed the duplicated, shadowed validate_patient_input()
- rag_answer.py: fixed undefined `preprocessor` in the non-Pipeline SHAP fallback (Issue 5: preprocess_for_model is kept, it IS referenced)
- rag_answer.py: Ollama `temperature` / `num_predict` moved into `options` (they were silently ignored); timeout 15s -> 180s; keep_alive 0 -> 10m (configurable by env vars)
- Risk context no longer shared across visitors: Streamlit keeps it in st.session_state; stale latest_risk_context.json removed from git
- requirements.txt completed; .gitignore now covers models/, local context file, FAISS index
- Streamlit: deprecated use_container_width replaced

## Improvements
- safety.py rewritten: emergency (incl. numeric glucose), self-harm, prompt injection, medication change/dose, diagnosis, out-of-scope topic gate, plus output-side check of LLM answers (unsafe answers fall back to extractive)
- Models/index load once (lru_cache) instead of on every question
- SHAP factors given to the LLM as readable labels and direction, not raw log-odds
- Streamlit chat now builds evidence the same way as the CLI (labelled sources)

## New files
- evaluation/ml_evaluation.py (+ ml_results/): dedup, CV, PR-AUC, Brier, thresholds, calibration
- evaluation/safety_test_set.json, safety_holdout_set.json; safety_evaluation.py rewritten; first-run results kept
- evaluation/retrieval_gold.json + retrieval_eval_labeled.py (needs your machine to run)
- src/rag/check_chunk_lengths.py
- README.md

## Not done / needs your machine
- Real Qwen3-4B generation, MiniLM/CrossEncoder retrieval, FAISS rebuild, retrieval_eval_labeled, check_chunk_lengths
- Re-chunking decision, decision threshold for the risk model, relevance threshold for abstention

## Second pass (after running on the author's laptop)
- Qwen answers: raw Qwen3 prompt with empty think block + pre-filled <answer> tag (the `think:false` option did not stop reasoning leaking into answers); loud rejection reasons; <think> stripping
- Prompt shortened ~7x (top-3 chunks reduced to key sentences) so a CPU laptop answers in ~15-45 s instead of timing out
- Extractive fallback no longer returns scraped website menus
- Chunking: sentence-aware ~150-word chunks (old chunks were 98% over the 256-token embedding limit); page headers, menus, clinical-trial promo removed
- build_vector_store.py: metadata is always rewritten and must match the index (old version could silently keep stale metadata)
- FAISS candidate pool 8 -> 20 for the CrossEncoder
- New: retrieval_gold_v2.json, retrieval_diagnose.py, --gold option
- Evaluation tab now shows the labelled retrieval results instead of the old overlap-based ablation
