# Retrieval-Augmented Conversational Assistant for Diabetes

A research prototype that combines **diabetes risk prediction** (Logistic Regression, Random Forest, XGBoost), **explainable AI** (SHAP) and a **retrieval-augmented chat assistant** (FAISS + MiniLM + CrossEncoder reranking + Qwen3-4B via Ollama) grounded in CDC and NIDDK documents.

> **Safety disclaimer.** This is an educational and research tool. It does **not** diagnose diabetes, prescribe medicine or replace a healthcare professional. The risk score is a machine-learning estimate from a public dataset, not a clinical result. In an emergency contact your local emergency services.

## Screenshots

| Assistant (answers with sources) | Risk assessment form |
|---|---|
| ![Chat](docs/screenshots/chat.png) | ![Risk form](docs/screenshots/risk_form.png) |

| Risk result with SHAP explanation | Retrieval evaluation tab |
|---|---|
| ![Risk result](docs/screenshots/risk_result.png) | ![Evaluation](docs/screenshots/evaluation.png) |

| Safety: emergency question is not answered, user is told to seek help |
|---|
| ![Safety](docs/screenshots/safety.png) |

## Architecture

```mermaid
flowchart LR
    U[User question] --> S1{Input safety check}
    S1 -- unsafe --> M[Safe response: emergency / medication / diagnosis / out-of-scope]
    S1 -- ok --> R[FAISS retrieval: 20 candidates<br/>MiniLM embeddings]
    R --> X[CrossEncoder rerank, keep top-5<br/>top-3 shortened to key sentences]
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

### 2. Build the vector store (needed after any change to the documents or chunking)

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
python -m evaluation.retrieval_eval_labeled                     # retrieval, strict gold (v1)
python -m evaluation.retrieval_eval_labeled --gold retrieval_gold_v2   # retrieval, broad gold (v2)
python -m evaluation.retrieval_diagnose                         # per-question ranks and failures
python -m src.rag.check_chunk_lengths                           # chunk vs embedding limit
```

### ML models (hold-out test set, duplicates removed, threshold 0.5)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.866 | 0.639 | 0.735 | 0.960 | 0.817 |
| Random Forest | 0.756 | 0.754 | 0.755 | 0.967 | 0.850 |
| XGBoost | 0.987 | 0.690 | 0.812 | 0.978 | 0.885 |

Results from `python -m evaluation.ml_evaluation` (96,146 rows after removing 3,854 exact duplicates; diabetes prevalence 8.82%). 5-fold stratified CV agrees with the hold-out: XGBoost ROC-AUC 0.979 +/- 0.001, PR-AUC 0.888 +/- 0.004, recall 0.682 +/- 0.007; Random Forest recall 0.752 +/- 0.009. Full output, confusion matrices, threshold analysis and calibration plot are in `evaluation/ml_results/`.

**Key observations**
- At the default 0.5 threshold XGBoost **misses about 31% of diabetic cases** (526 false negatives on the test set). Lowering the threshold to 0.20 raises recall to 0.81 at precision 0.70 (602 false positives instead of 16). For a screening tool this trade-off should be a deliberate decision.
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

**Chunking.** The original 500-word chunks were far longer than the embedding model's 256-token limit: `check_chunk_lengths` showed 47 of 48 chunks over the limit, so on average only about 42% of each chunk was embedded. Documents are now split into whole-sentence chunks of about 150 words (30-word overlap): 138 chunks, all within the limit. Website menus, page headers/footers and clinical-trial promotion text are removed before chunking.

**Candidate pool.** FAISS now hands 20 candidates (not 8) to the CrossEncoder. With the smaller chunks, the relevant chunk was at FAISS rank 12, 15 and 13 for three of the 12 questions, so a pool of 8 would have missed it.

**Labelled results** (12 questions; relevant = the chunk contains a fact that answers the question; `evaluation/retrieval_gold*.json`):

| Gold set | Method | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|
| Strict (v1) | Semantic only | 0.417 | 0.583 | 0.529 |
| Strict (v1) | Semantic + CrossEncoder | 0.500 | 0.833 | 0.662 |
| Broad (v2) | Semantic only | 0.583 | 1.000 | 0.792 |
| Broad (v2) | Semantic + CrossEncoder | 0.917 | 1.000 | 0.944 |

How to read this honestly:
- The CrossEncoder improves ranking on both gold sets. This is the reranking ablation.
- **Strict v1** lists only 1-3 answer sentences per question, so it marks some correct chunks as wrong. **Broad v2** lists every answer-bearing sentence found in the corpus, but it was written after inspecting retrieval diagnostics, so it may favour the reranker. The true quality lies between the two.
- Hit@3 matters most in practice, because the answer model sees the top 3 chunks.
- On the strict gold, re-chunking did **not** clearly improve scores compared with the original 500-word chunks (reranked MRR 0.778 before, 0.662 after), but those numbers are not comparable: a 500-word chunk is far more likely to contain an answer sentence. The re-chunking is justified by the embedding-truncation finding, not by these scores.
- Only 12 questions: one question changes a score by 8 points. A larger set labelled by someone other than the author is still needed.
- The older `ablation_study.py` measures relevance as query-word overlap on the previous chunking. It is kept for reference but superseded by the labelled evaluation above.

### Answer generation

Qwen3-4B runs locally through Ollama. The prompt is built in Qwen3's own format with an empty thinking block and a pre-filled `<answer>` tag, because the `think: false` option did not stop the model from writing its reasoning into the answer on the author's setup. Answers are checked (reasoning phrases, dose instructions, diagnoses) and replaced by an extractive answer quoted from the sources when they fail. On an 8 GB Intel laptop, observed answer times were roughly 15-45 seconds. A manual check of several questions found the answers consistent with the sources; a systematic faithfulness evaluation has not been done.

## Known limitations

- Knowledge base is small (138 chunks; 132 from NIDDK, 6 from CDC). It explains metformin and oral/injectable medicine types in general terms but, by design, gives no doses or personal medication advice.
- Retrieval evaluation uses 12 questions and two hand-written gold sets (see above); no faithfulness or answer-quality benchmark yet.
- No relevance threshold: the system retrieves top-k for every on-topic query and relies on the prompt to abstain. Raw CrossEncoder scores can be negative even for relevant chunks, so a threshold needs calibration.
- No automated answer-faithfulness evaluation yet.
- Single dataset, no external validation, no fairness analysis (gender appears as a model feature).
- Rule-based safety cannot guarantee coverage.

## Future work

Calibrated probabilities and a screening-oriented decision threshold; larger, labelled retrieval and faithfulness benchmarks; re-chunking and expanded sources; external clinical dataset validation; a learned safety classifier alongside the rules.
