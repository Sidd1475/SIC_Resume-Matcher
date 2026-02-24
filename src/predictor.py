"""
predictor.py
------------
Handles:
  - Loading and preparing the actual resume_data.csv dataset
  - Training a TF-IDF + Logistic Regression scikit-learn Pipeline
  - Saving and loading the trained model as models/classifier.pkl
  - Predicting profession from raw resume text with confidence scores

Dataset reality (resume_data.csv):
  - 9,544 rows, 35 columns
  - 28 unique job_position_name values (raw, messy titles)
  - Key text columns: skills, career_objective, responsibilities, positions
  - Text in skills column is stored as a stringified Python list
"""

import os
import ast
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.preprocessing import clean_text
from src.skill_extractor import map_label

# ── Absolute paths relative to this file ─────────────────────────────────────
_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DATA_PATH = os.path.join(_BASE, "data", "resume_data.csv")
_MODEL_PATH = os.path.join(_BASE, "models", "classifier.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

def _parse_list_column(val) -> str:
    """
    Convert a stringified Python list (e.g. "['Python', 'Java']") to a
    plain space-separated string.  Falls back to returning the raw string
    if parsing fails.
    """
    if isinstance(val, list):
        return " ".join(str(v) for v in val)
    if isinstance(val, str) and val.startswith("["):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return " ".join(str(v) for v in parsed)
        except (ValueError, SyntaxError):
            pass
    return str(val) if pd.notna(val) else ""


def load_and_prepare_data(csv_path: str = _DATA_PATH) -> pd.DataFrame:
    """
    Load resume_data.csv, engineer a combined text feature, and map profession labels.

    Feature engineering:
        combined_text = skills + career_objective + responsibilities + positions

    Label engineering:
        label = LABEL_MAP[job_position_name.lower().strip()]
        Rows with label == 'Other' are dropped for training clarity.

    Returns:
        DataFrame with columns ['text', 'label'], all rows usable for training.
    """
    df = pd.read_csv(csv_path)

    # Fix BOM character in column name that appears when file is saved with UTF-8-BOM
    df.rename(columns={"\ufeffjob_position_name": "job_position_name"}, inplace=True)

    # ── Parse list-format columns ──────────────────────────────────────────────
    for col in ["skills", "career_objective", "responsibilities", "positions"]:
        if col in df.columns:
            df[col] = df[col].apply(_parse_list_column)
        else:
            df[col] = ""

    # ── Combine all text signals into a single document per resume ─────────────
    # Skills column carries the most discriminative signal; listed first for TF-IDF weight
    df["text"] = (
        df["skills"].fillna("") + " " +
        df["career_objective"].fillna("") + " " +
        df["responsibilities"].fillna("") + " " +
        df["positions"].fillna("")
    )

    # ── Apply NLP preprocessing ────────────────────────────────────────────────
    df["text"] = df["text"].apply(clean_text)

    # ── Map raw job titles to canonical profession labels ──────────────────────
    df["label"] = df["job_position_name"].apply(map_label)

    # ── Filter: drop 'Other' rows and very short texts ─────────────────────────
    df = df[df["label"] != "Other"].copy()
    df = df[df["text"].str.len() > 20].copy()

    return df[["text", "label"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(csv_path: str = _DATA_PATH, model_path: str = _MODEL_PATH) -> dict:
    """
    Train and save the TF-IDF → Logistic Regression pipeline.

    Pipeline architecture:
        TfidfVectorizer(max_features=5000, ngram_range=(1,2), sublinear_tf=True)
        → LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')

    Evaluation:
        Accuracy, Precision, Recall, F1-Score (weighted), Confusion Matrix,
        full scikit-learn Classification Report.

    Args:
        csv_path:   Path to resume_data.csv
        model_path: Where to save classifier.pkl

    Returns:
        Dict with all evaluation metrics and the fitted pipeline object.
    """
    print("=" * 55)
    print("  TRAINING: TF-IDF + Logistic Regression Pipeline")
    print("=" * 55)

    df = load_and_prepare_data(csv_path)
    print(f"\n[DATA] Total training samples : {len(df)}")
    print(f"[DATA] Unique classes         : {df['label'].nunique()}")
    print("\n[DATA] Class distribution:")
    print(df["label"].value_counts().to_string())

    X, y = df["text"], df["label"]

    # Stratified split so every class is represented in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Build Pipeline ─────────────────────────────────────────────────────────
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=5000,   # Vocabulary cap — keeps memory manageable
                ngram_range=(1, 2),  # Unigrams + bigrams for better context capture
                sublinear_tf=True,   # Apply log(1+tf) to dampen high-frequency terms
                min_df=2,            # Ignore terms that appear in fewer than 2 documents
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=1.0,           # Regularisation strength (inverse); 1.0 is a safe default
                max_iter=1000,   # Enough iterations for convergence on multi-class problems
                solver="lbfgs",  # Efficient for multi-class with moderate feature count
                random_state=42,
            ),
        ),
    ])

    # ── Train ──────────────────────────────────────────────────────────────────
    print("\n[TRAIN] Fitting pipeline...")
    pipeline.fit(X_train, y_train)
    print("[TRAIN] Done ✅")

    # ── Evaluate ───────────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 55)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print("=" * 55)
    print("\n[EVAL] Full Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)

    # ── Save model ─────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"[SAVE] Model saved → {model_path}")

    return {
        "accuracy":           round(acc,  4),
        "precision":          round(prec, 4),
        "recall":             round(rec,  4),
        "f1_score":           round(f1,   4),
        "report":             classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix":   cm,
        "classes":            pipeline.classes_.tolist(),
        "pipeline":           pipeline,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING & INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def load_model(model_path: str = _MODEL_PATH):
    """
    Load a saved sklearn Pipeline from disk.

    Args:
        model_path: Path to classifier.pkl

    Returns:
        Trained sklearn Pipeline object.

    Raises:
        FileNotFoundError if the .pkl file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'.\n"
            "Run training first:\n"
            "  python -c \"from src.predictor import train_model; train_model()\"\n"
            "or open notebooks/02_model_training.ipynb"
        )
    return joblib.load(model_path)


def predict_profession(raw_text: str, model=None) -> str:
    """
    Predict the profession for a raw resume text string.

    Args:
        raw_text: Unprocessed text extracted from a resume PDF.
        model:    Pre-loaded pipeline. Loads from disk if None.

    Returns:
        Predicted profession label string (e.g. 'Data Scientist').
    """
    if model is None:
        model = load_model()

    cleaned = clean_text(raw_text)
    if not cleaned.strip():
        return "Unknown"

    return model.predict([cleaned])[0]


def predict_with_probabilities(raw_text: str, model=None) -> dict:
    """
    Predict profession and return all class probabilities.

    Args:
        raw_text: Raw resume text.
        model:    Pre-loaded pipeline.

    Returns:
        Dict:
            prediction   → str: top-1 predicted profession
            probabilities → dict: {profession: confidence_score}
    """
    if model is None:
        model = load_model()

    cleaned = clean_text(raw_text)
    if not cleaned.strip():
        return {"prediction": "Unknown", "probabilities": {}}

    probs   = model.predict_proba([cleaned])[0]
    classes = model.classes_

    return {
        "prediction":    classes[np.argmax(probs)],
        "probabilities": {
            cls: round(float(p), 4)
            for cls, p in zip(classes, probs)
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point — run directly to train
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_model()
