"""
train_models.py

Purpose: Train Logistic Regression and Random Forest classifiers on the
TF-IDF vectorized training data, evaluate both on the held-out test set,
and compare against the majority-class baseline.

Why class_weight='balanced' instead of undersampling:
- The training set only has 160 rows, with just ~23 "Other" examples
  (14.375% of 160). Undersampling the majority class down to match would
  leave us with a tiny ~46-row training set, throwing away most of the
  data we have. class_weight='balanced' lets us keep every training row
  while penalizing misclassification of the minority class more heavily
  during training -- a better trade-off for a dataset this small.

Why we evaluate both models with the same metrics as the baseline:
- Macro F1 is the primary metric (see baseline.py for why), but we also
  report Precision/Recall for the "Other" class specifically and the full
  confusion matrix, since the task requires showing exactly how well each
  model catches the minority class, not just an aggregate score.
"""

import pandas as pd
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix, classification_report
)


def load_data_and_vectorizer(data_dir: str):
    """
    Load train.csv, test.csv, and the fitted TF-IDF vectorizer.

    Args:
        data_dir: directory containing train.csv, test.csv, tfidf_vectorizer.pkl.

    Returns:
        (train_df, test_df, vectorizer) tuple.

    Raises:
        FileNotFoundError: if any required file is missing.
    """
    try:
        train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
        test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
        with open(os.path.join(data_dir, "tfidf_vectorizer.pkl"), "rb") as f:
            vectorizer = pickle.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Required file missing: {e}. Run split_and_vectorize.py first."
        )
    return train_df, test_df, vectorizer


def vectorize_splits(train_df, test_df, vectorizer):
    """
    Transform train and test narratives into TF-IDF feature matrices using
    the already-fitted vectorizer (fit happened in split_and_vectorize.py).

    Args:
        train_df: training DataFrame with 'narrative_clean' and 'label'.
        test_df: test DataFrame with 'narrative_clean' and 'label'.
        vectorizer: fitted TfidfVectorizer.

    Returns:
        (X_train, y_train, X_test, y_test) tuple.
    """
    X_train = vectorizer.transform(train_df["narrative_clean"])
    X_test = vectorizer.transform(test_df["narrative_clean"])
    y_train = train_df["label"].values
    y_test = test_df["label"].values
    return X_train, y_train, X_test, y_test


def train_logistic_regression(X_train, y_train):
    """
    Train a Logistic Regression classifier with balanced class weights.

    Args:
        X_train: TF-IDF feature matrix for training.
        y_train: training labels.

    Returns:
        Trained LogisticRegression model.
    """
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest classifier with balanced class weights.

    Args:
        X_train: TF-IDF feature matrix for training.
        y_train: training labels.

    Returns:
        Trained RandomForestClassifier model.
    """
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """
    Evaluate a trained model on the test set: Macro F1, Precision/Recall
    for the "Other" (minority, label=0) class, and confusion matrix.

    Args:
        model: trained classifier with a .predict() method.
        X_test: TF-IDF feature matrix for test.
        y_test: true test labels.
        model_name: name used for printed output.

    Returns:
        Dictionary of metrics and the raw predictions (needed later for
        failure analysis).
    """
    y_pred = model.predict(X_test)

    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    precision_other = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
    recall_other = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(
        y_test, y_pred, target_names=["Other", "Debt Collection"], zero_division=0
    )

    print(f"\n=== {model_name} ===")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Precision (Other): {precision_other:.4f}")
    print(f"Recall (Other): {recall_other:.4f}")
    print("Confusion Matrix (rows=true, cols=predicted, order=[Other, Debt Collection]):")
    print(cm)
    print(report)

    return {
        "model_name": model_name,
        "macro_f1": macro_f1,
        "precision_other": precision_other,
        "recall_other": recall_other,
        "confusion_matrix": cm,
        "predictions": y_pred
    }


def compare_to_baseline(results: list, baseline_path: str):
    """
    Compare each model's Macro F1 against the saved baseline Macro F1.

    Args:
        results: list of metric dicts from evaluate_model.
        baseline_path: path to the file containing the baseline Macro F1.
    """
    try:
        with open(baseline_path, "r") as f:
            baseline_f1 = float(f.read().strip())
    except FileNotFoundError:
        print(f"WARNING: Baseline file not found at {baseline_path}. Run baseline.py first.")
        return

    print(f"\n=== Comparison to Baseline (Macro F1 = {baseline_f1:.4f}) ===")
    for r in results:
        beats = "BEATS baseline" if r["macro_f1"] > baseline_f1 else "DOES NOT beat baseline"
        print(f"{r['model_name']}: {r['macro_f1']:.4f} -> {beats}")


if __name__ == "__main__":
    try:
        DATA_DIR = "data/processed"
        train_df, test_df, vectorizer = load_data_and_vectorizer(DATA_DIR)
        X_train, y_train, X_test, y_test = vectorize_splits(train_df, test_df, vectorizer)

        lr_model = train_logistic_regression(X_train, y_train)
        rf_model = train_random_forest(X_train, y_train)

        lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
        rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

        compare_to_baseline([lr_results, rf_results], os.path.join(DATA_DIR, "baseline_macro_f1.txt"))

        # Save trained models for reuse by the FastAPI service later
        os.makedirs("models", exist_ok=True)
        with open("models/logistic_regression.pkl", "wb") as f:
            pickle.dump(lr_model, f)
        with open("models/random_forest.pkl", "wb") as f:
            pickle.dump(rf_model, f)

        # Save predictions alongside test data for failure analysis (Step 5)
        test_df = test_df.copy()
        test_df["lr_pred"] = lr_results["predictions"]
        test_df["rf_pred"] = rf_results["predictions"]
        test_df.to_csv(os.path.join(DATA_DIR, "test_with_predictions.csv"), index=False)

        print("\nSaved trained models to models/ and predictions to data/processed/test_with_predictions.csv")

    except Exception as e:
        print(f"ERROR: Model training pipeline failed: {e}")
        raise