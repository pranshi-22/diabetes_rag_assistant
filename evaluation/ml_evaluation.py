"""
Reproducible evaluation of the three existing ML models
(Logistic Regression, Random Forest, XGBoost).

Run from the project root:
    python -m evaluation.ml_evaluation            (5-fold CV + hold-out)
    python -m evaluation.ml_evaluation --cv 3     (faster)

What it does differently from the training scripts
--------------------------------------------------
* Removes exact duplicate rows BEFORE splitting, so identical records can
  not appear in both the training and test sets.
* Reports PR-AUC, Brier score and the confusion matrix, not just accuracy.
* Shows what happens to recall at lower decision thresholds
  (false negatives matter in a health-risk screening tool).
* Draws a calibration curve for each model.
* Uses the SAME pipelines / hyperparameters as the training scripts.
  Preprocessing lives inside each Pipeline, so it is fitted on training
  folds only (no leakage).

Outputs (evaluation/ml_results/): metrics.csv, cv_metrics.csv,
threshold_analysis.csv, confusion_matrices.json, calibration.png,
pr_curves.png, report.json

NOTE ON THE DATASET: HbA1c and blood glucose take only 18 distinct values
each, which suggests a simplified or synthetic dataset. High scores here
do NOT imply real-world clinical performance.
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "diabetes_prediction_dataset.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "evaluation", "ml_results")

CATEGORICAL = ["gender", "smoking_history"]
RANDOM_STATE = 42


def make_pipelines(numerical):
    def pre():
        return ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                ("num", "passthrough", numerical),
            ]
        )

    return {
        "Logistic Regression": Pipeline(
            [("pre", pre()), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", pre()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("pre", pre()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=RANDOM_STATE,
                        eval_metric="logloss",
                    ),
                ),
            ]
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", type=int, default=5, help="CV folds (0 to skip)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    raw = pd.read_csv(DATA_PATH)
    df = raw.drop_duplicates().reset_index(drop=True)
    print(f"Rows: {len(raw)} -> {len(df)} after removing {len(raw) - len(df)} exact duplicates")

    X = df.drop(columns="diabetes")
    y = df["diabetes"]
    numerical = [c for c in X.columns if c not in CATEGORICAL]
    print(f"Prevalence of diabetes: {y.mean():.2%}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pipelines = make_pipelines(numerical)
    rows, cms, probs, thr_rows = [], {}, {}, []

    for name, pipe in pipelines.items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        cms[name] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_te, pred),
                "Precision": precision_score(y_te, pred),
                "Recall": recall_score(y_te, pred),
                "F1": f1_score(y_te, pred),
                "ROC-AUC": roc_auc_score(y_te, p),
                "PR-AUC": average_precision_score(y_te, p),
                "Brier": brier_score_loss(y_te, p),
                "Missed cases (FN)": int(fn),
            }
        )
        for t in (0.5, 0.4, 0.3, 0.2, 0.15, 0.10):
            pr = (p >= t).astype(int)
            thr_rows.append(
                {
                    "Model": name,
                    "Threshold": t,
                    "Recall": recall_score(y_te, pr),
                    "Precision": precision_score(y_te, pr, zero_division=0),
                    "F1": f1_score(y_te, pr),
                    "FN": int(((pr == 0) & (y_te.values == 1)).sum()),
                    "FP": int(((pr == 1) & (y_te.values == 0)).sum()),
                }
            )

    metrics = pd.DataFrame(rows).round(4)
    thresholds = pd.DataFrame(thr_rows).round(4)
    metrics.to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)
    thresholds.to_csv(os.path.join(OUT_DIR, "threshold_analysis.csv"), index=False)
    with open(os.path.join(OUT_DIR, "confusion_matrices.json"), "w") as f:
        json.dump(cms, f, indent=2)

    print("\nHOLD-OUT TEST SET (deduplicated, threshold 0.5)")
    print(metrics.to_string(index=False))
    print("\nTHRESHOLD ANALYSIS (recall vs precision)")
    print(thresholds.to_string(index=False))

    # ---------------- cross-validation ----------------
    cv_summary = None
    if args.cv and args.cv > 1:
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=RANDOM_STATE)
        cv_rows = []
        for name, pipe in make_pipelines(numerical).items():
            res = cross_validate(
                pipe,
                X,
                y,
                cv=skf,
                scoring={
                    "recall": "recall",
                    "precision": "precision",
                    "f1": "f1",
                    "roc_auc": "roc_auc",
                    "pr_auc": "average_precision",
                },
                n_jobs=1,
            )
            row = {"Model": name}
            for k in ("recall", "precision", "f1", "roc_auc", "pr_auc"):
                v = res[f"test_{k}"]
                row[k] = f"{v.mean():.4f} +/- {v.std():.4f}"
            cv_rows.append(row)
        cv_summary = pd.DataFrame(cv_rows)
        cv_summary.to_csv(os.path.join(OUT_DIR, "cv_metrics.csv"), index=False)
        print(f"\n{args.cv}-FOLD STRATIFIED CV (mean +/- sd)")
        print(cv_summary.to_string(index=False))

    # ---------------- plots ----------------
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for name, p in probs.items():
        frac, mean_pred = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction with diabetes")
    ax.set_title("Calibration (hold-out test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "calibration.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probs.items():
        pr_, rc_, _ = precision_recall_curve(y_te, p)
        ax.plot(rc_, pr_, label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves (hold-out test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pr_curves.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "report.json"), "w") as f:
        json.dump(
            {
                "rows_raw": int(len(raw)),
                "rows_deduplicated": int(len(df)),
                "duplicates_removed": int(len(raw) - len(df)),
                "prevalence": float(y.mean()),
                "test_size": int(len(X_te)),
                "metrics": metrics.to_dict(orient="records"),
                "cv": None if cv_summary is None else cv_summary.to_dict(orient="records"),
                "note": "Dataset has 18 distinct HbA1c and glucose values; likely simplified/synthetic.",
            },
            f,
            indent=2,
        )
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
