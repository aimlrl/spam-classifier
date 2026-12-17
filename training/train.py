import os
import logging
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "spam_dataset.csv"

ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "spam_classifier.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns: {required_columns}"
        )

    df = df[["text", "label"]].copy()

    # Remove missing records
    df.dropna(subset=["text", "label"], inplace=True)

    # Normalize text
    df["text"] = df["text"].astype(str).str.strip()

    # Normalize labels
    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Remove empty messages
    df = df[df["text"] != ""]

    # Remove duplicates
    df.drop_duplicates(subset=["text", "label"], inplace=True)

    valid_labels = {"spam", "ham"}

    invalid_labels = set(df["label"].unique()) - valid_labels

    if invalid_labels:
        raise ValueError(
            f"Invalid labels found: {invalid_labels}"
        )

    if len(df) < 10:
        raise ValueError(
            "Insufficient training records."
        )

    if df["label"].nunique() != 2:
        raise ValueError(
            "Dataset must contain both spam and ham classes."
        )

    logger.info("Dataset loaded successfully.")
    logger.info("Total records: %d", len(df))
    logger.info("\n%s", df["label"].value_counts())

    return df


# --------------------------------------------------
# 2. Train Model
# --------------------------------------------------

def train_model():

    df = load_dataset()

    X = df["text"]
    y = df["label"]

    # Stratified splitting preserves class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    logger.info("Training records: %d", len(X_train))
    logger.info("Testing records: %d", len(X_test))

    # --------------------------------------------------
    # TF-IDF + Logistic Regression Pipeline
    # --------------------------------------------------

    model = Pipeline(
        steps=[

            (
                "tfidf",

                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",

                    stop_words="english",

                    ngram_range=(1, 2),

                    max_features=50000,

                    min_df=2,

                    max_df=0.95,

                    sublinear_tf=True,

                    dtype="float32"
                )
            ),

            (
                "classifier",

                LogisticRegression(
                    C=1.0,

                    max_iter=1000,

                    class_weight="balanced",

                    solver="liblinear",

                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    # --------------------------------------------------
    # Train
    # --------------------------------------------------

    logger.info("Starting model training...")

    model.fit(X_train, y_train)

    logger.info("Model training completed.")

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    logger.info("\nModel Evaluation")
    logger.info("---------------------------")

    logger.info("Accuracy: %.4f", accuracy)
    logger.info("Precision: %.4f", precision)
    logger.info("Recall: %.4f", recall)
    logger.info("F1 Score: %.4f", f1)

    logger.info(
        "\nClassification Report:\n%s",
        classification_report(y_test, y_pred)
    )

    logger.info(
        "\nConfusion Matrix:\n%s",
        confusion_matrix(
            y_test,
            y_pred,
            labels=["ham", "spam"]
        )
    )

    # --------------------------------------------------
    # Save Model
    # --------------------------------------------------

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save to a temporary file first, then atomically replace
    temp_model_path = MODEL_PATH.with_suffix(".tmp")

    joblib.dump(
        model,
        temp_model_path,
        compress=3
    )

    os.replace(
        temp_model_path,
        MODEL_PATH
    )

    logger.info(
        "Model saved successfully: %s",
        MODEL_PATH
    )

    return model


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":

    train_model()
