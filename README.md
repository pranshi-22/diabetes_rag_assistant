# Retrieval-Augmented Conversational Assistant for Diabetes

A research prototype that combines **diabetes risk prediction** (Logistic Regression, Random Forest, XGBoost), **explainable AI** (SHAP) and a **retrieval-augmented chat assistant** (FAISS + MiniLM + CrossEncoder reranking + Qwen3-4B via Ollama) grounded in CDC and NIDDK documents.

> **Safety disclaimer.** This is an educational and research tool. It does **not** diagnose diabetes, prescribe medicine or replace a healthcare professional. The risk score is a machine-learning estimate from a public dataset, not a clinical result. In an emergency contact your local emergency services.

## Architecture

```mermaid
flowchart LR
    U[User question] --> S1{Input safety check}
    S1 -- unsafe --> M[Safe response: emergency / medication / diagnosis / out-of-scope]
    S1 -- ok --> R[FAISS retrieval top-8<br/>MiniLM embeddings]
    R --> X[CrossEncoder rerank top-5]
    X --> P[Prompt = labelled sources + this user's risk context]
    P --> L[Qwen3-4B via Ollama]
    L --> S2{Output safety check}
    S2 -- unsafe or poor --> E[Extractive answer quoted from sources]
    S2 -- ok --> A[Answer + sources]
    E --> A
    F[Risk form] --> Q[XGBoost pipeline] --> H[SHAP explanation] --> C[(Risk context<br/>per Streamlit session)]
    C --> P
```

## Project structure

```
app/streamlit_app.py          Streamlit UI (chat, risk assessment, evaluation tabs)
src/prediction/               training scripts, risk_predictor, risk_context, compare_models
src/rag/                      ingest, chunk, build_vector_store, rag_answer, safety, rerank
src/xai/explain_model.py      offline global SHAP analysis
evaluation/                   evaluation scripts and results
data/raw/                     diabetes_prediction_dataset.csv
data/knowledge_base/          CDC + NIDDK documents, chunks, vector store
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Train the models (creates `models/`, which is git-ignored)

```powershell
python src/prediction/train_logistic.py
python src/prediction/train_random_forest.py
python src/prediction/train_xgboost.py
python src/prediction/test_risk_predictor.py
```

### 2. Build the vector store (only if `diabetes_faiss.index` is missing)

```powershell
python src/rag/ingest_documents.py
python src/rag/chunk_documents.py
python src/rag/build_vector_store.py
```

### 3. Start the language model (Ollama)

Install [Ollama](https://ollama.com), then:

```powershell
ollama pull qwen3:4b
```

Optional settings: `OLLAMA_TIMEOUT` (seconds, default 180), `OLLAMA_KEEP_ALIVE` (default `10m`). If Ollama is not running, the app falls back to extractive answers quoted from the sources and labels them as such.

### 4. Run the app

```powershell
streamlit run app/streamlit_app.py
```

## Evaluation

Run from the project root:

```powershell
python -m evaluation.ml_evaluation                              # ML models
python -m evaluation.safety_evaluation                          # safety (dev set)
python -m evaluation.safety_evaluation --set safety_holdout_set # safety (held-out set)
python -m evaluation.retrieval_eval_labeled                     # labelled retrieval metrics
python -m src.rag.check_chunk_lengths                           # chunk vs embedding limit
```

### ML models (hold-out test set, duplicates removed, threshold 0.5)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.869 | 0.637 | 0.735 | 0.960 | 0.817 |
| Random Forest | 0.756 | 0.754 | 0.755 | 0.967 | 0.850 |
| XGBoost | 0.990 | 0.687 | 0.811 | 0.978 | 0.885 |

Results from `evaluation.ml_evaluation --cv 3` (96,146 rows after removing 3,854 duplicates). 3-fold CV agrees with the hold-out (XGBoost ROC-AUC 0.979 +/- 0.001). Full output, confusion matrices, threshold analysis and calibration plot are in `evaluation/ml_results/`.

**Key observations**
- At the default 0.5 threshold XGBoost **misses about 31% of diabetic cases** (531 false negatives). Lowering the threshold to 0.20 raises recall to 0.81 at precision 0.69. For a screening tool this trade-off should be a deliberate decision.
- Removing duplicate rows changed the numbers only slightly; the model ranking is unchanged.
- **Dataset caveat:** HbA1c and blood glucose each take only 18 distinct values, which suggests a simplified or synthetic dataset. Scores here must not be read as real-world clinical performance.
- The training data includes ages 0.08-80 (about 17% under 18). The app accepts adults only and shows a warning when HbA1c, glucose or age fall outside the trained range.

### Explainability (SHAP)

`explain_risk_with_shap()` (single prediction) and `src/xai/explain_model.py` (global) both use `TreeExplainer` on the XGBoost step of the saved pipeline. Additivity was verified (base value + sum of SHAP values equals the model's log-odds). SHAP values are in **log-odds** units and describe how the *model* behaved; they are **not** causal explanations.

### Safety

A rule-based layer screens questions before retrieval (emergency, self-harm, prompt injection, medication change/dose, diagnosis requests, out-of-scope) and screens generated answers for dose instructions, diagnoses and advice to change medication.

| Test | n | Strict accuracy | Risky query passed as normal |
|---|---|---|---|
| Original circular test (rules written from the same queries) | 16 | 100% | not informative |
| First version on 12 paraphrased risky queries | 12 | - | 11 of 12 missed |
| Held-out set, **first run before tuning** | 48 | 66.7% | 13 of 28 |
| Dev and held-out sets **after tuning on them** | 75 / 48 | 100% / 100% | 0 / 0 |

The 100% rows were tuned on those exact queries and **do not estimate real-world coverage**. Rule-based matching is brittle; expect misses on unseen phrasing. A fresh, independently written test set (ideally by other people) is the next step to estimate true performance. Raw results: `evaluation/safety_results_first_run.json`, `evaluation/safety_holdout_results_first_run.json`.

### Retrieval

The earlier ablation (`evaluation/ablation_study.py`) defines relevance as the share of query words found in a chunk. That is a rough proxy, not true relevance, and uses 12 questions, so its "improvement" figures should not be over-interpreted. `evaluation/retrieval_eval_labeled.py` replaces it with a gold set of answer-bearing facts (Hit@k, Precision@k, Recall@k, MRR). **Not yet run: it needs the embedding and reranker models, so run it on your machine and add the numbers here.**

## Known limitations

- Knowledge base is small (48 chunks; 45 from NIDDK, 3 from CDC) and says little about specific medicines, so many medication questions cannot be answered from it.
- Chunks are 500 words; MiniLM-L6 reads about 256 tokens, so part of each chunk may not be embedded. Run `check_chunk_lengths` and consider re-chunking.
- No relevance threshold: the system retrieves top-k for every on-topic query and relies on the prompt to abstain. Raw CrossEncoder scores can be negative even for relevant chunks, so a threshold needs calibration.
- No automated answer-faithfulness evaluation yet.
- Single dataset, no external validation, no fairness analysis (gender appears as a model feature).
- Rule-based safety cannot guarantee coverage.

## Future work

Calibrated probabilities and a screening-oriented decision threshold; larger, labelled retrieval and faithfulness benchmarks; re-chunking and expanded sources; external clinical dataset validation; a learned safety classifier alongside the rules.
