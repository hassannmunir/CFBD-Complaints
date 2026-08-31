"""
baseline.py

Purpose: Compute the majority-class baseline (always predict "Debt
Collection") and report its Macro F1, Precision, Recall (for the minority
"Other" class), and confusion matrix. This is the minimum bar our real
models (Logistic Regression, Random Forest) must beat.

Why Macro F1 and not plain Accuracy:
- The test set is still imbalanced (72.5% Debt Collection). A model that
  always predicts Debt Collection would score ~72.5% accuracy despite
  learning nothing and completely failing on the "Other" class. Macro F1
  averages the F1 score of BOTH classes equally, so it cannot hide behind
  the majority class the way accuracy can.
"""

import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix, classification_report
)


def load_test_data(path: str) -> pd.DataFrame:
    """
    Load the test split produced by split_and_vectorize.py.

    Args:
        path: path to test.csv.

    Returns:
        DataFrame with the test data.

    Raises:
        FileNotFoundError: if test.csv does not exist.
    """
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Test data not found at {path}. Run split_and_vectorize.py first."
        )


def compute_baseline_metrics(test_df: pd.DataFrame) -> dict:
    """
    Simulate the majority-class baseline: predict label=1 (Debt Collection)
    for every row in the test set, then score it against the true labels.

    Args:
        test_df: DataFrame with a 'label' column (ground truth).

    Returns:
        Dictionary of metrics: macro_f1, precision_other, recall_other,
        confusion_matrix (as a nested list), and the full classification report.
    """
    y_true = test_df["label"].values
    y_pred = [1] * len(y_true)  # majority class baseline: always predict Debt Collection

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    # "Other" is class 0 in our label scheme -- this is the minority class we care about
    precision_other = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    recall_other = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(y_true, y_pred, target_names=["Other", "Debt Collection"], zero_division=0)

    return {
        "macro_f1": macro_f1,
        "precision_other": precision_other,
        "recall_other": recall_other,
        "confusion_matrix": cm,
        "report": report
    }


def print_baseline_report(metrics: dict):
    """
    Print the baseline metrics in a readable format.

    Args:
        metrics: dictionary returned by compute_baseline_metrics.
    """
    print("=== Majority-Class Baseline (always predicts 'Debt Collection') ===")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Precision (Other class): {metrics['precision_other']:.4f}")
    print(f"Recall (Other class): {metrics['recall_other']:.4f}")
    print("\nConfusion Matrix (rows=true, cols=predicted, order=[Other, Debt Collection]):")
    print(metrics["confusion_matrix"])
    print("\nFull classification report:")
    print(metrics["report"])


if __name__ == "__main__":
    try:
        test_df = load_test_data("data/processed/test.csv")
        metrics = compute_baseline_metrics(test_df)
        print_baseline_report(metrics)

        # Save the baseline Macro F1 to a file so later scripts (model training)
        # can compare against it directly without re-computing.
        with open("data/processed/baseline_macro_f1.txt", "w") as f:
            f.write(str(metrics["macro_f1"]))
        print("\nSaved baseline Macro F1 to data/processed/baseline_macro_f1.txt")

    except Exception as e:
        print(f"ERROR: Baseline computation failed: {e}")
        raise