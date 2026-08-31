"""
failure_analysis.py

Purpose: Investigate WHY the models fail on the "Other" (minority) class.
Covers three required checks (Section 8 of the task):
  1. Read misclassified "Other" complaints and find common patterns.
  2. Check whether performance differs by narrative length.
  3. Check whether minority-class recall holds steady or degrades within
     the test period (since the test set is itself split across ~2 years).

We use the Random Forest predictions for this analysis since it had the
higher Macro F1 of the two models, but the misclassified rows overlap
heavily with Logistic Regression's errors (both catch only 1/11 "Other"
complaints), so the same patterns apply to both models.
"""

import pandas as pd


def load_predictions(path: str) -> pd.DataFrame:
    """
    Load the test set with model predictions attached.

    Args:
        path: path to test_with_predictions.csv.

    Returns:
        DataFrame with true labels and both models' predictions.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    try:
        df = pd.read_csv(path)
        df["date_received"] = pd.to_datetime(df["date_received"])
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Predictions file not found at {path}. Run train_models.py first."
        )


def show_misclassified_other(df: pd.DataFrame, pred_col: str, n: int = 5):
    """
    Print narratives where the true label was "Other" (0) but the model
    predicted "Debt Collection" (1) -- these are the swallowed complaints.

    Args:
        df: DataFrame with 'label', 'narrative_clean', and a prediction column.
        pred_col: name of the column with model predictions (e.g. 'rf_pred').
        n: number of examples to print.
    """
    missed = df[(df["label"] == 0) & (df[pred_col] == 1)]
    print(f"=== {len(missed)} 'Other' complaints misclassified as 'Debt Collection' ({pred_col}) ===\n")
    for i, row in missed.head(n).iterrows():
        print(f"[Date: {row['date_received'].date()}] {row['narrative_clean'][:300]}")
        print("-" * 80)


def analyze_by_length(df: pd.DataFrame, pred_col: str):
    """
    Compare narrative word-count between correctly and incorrectly
    classified "Other" complaints, to see if length predicts failure.

    Args:
        df: DataFrame with 'label', 'narrative_clean', and a prediction column.
        pred_col: name of the prediction column to analyze.
    """
    other_rows = df[df["label"] == 0].copy()
    other_rows["word_count"] = other_rows["narrative_clean"].str.split().apply(len)
    other_rows["correct"] = other_rows[pred_col] == 0

    print(f"=== Narrative length vs correctness for 'Other' class ({pred_col}) ===")
    print(other_rows.groupby("correct")["word_count"].agg(["mean", "min", "max", "count"]))
    print()


def analyze_recall_over_time(df: pd.DataFrame, pred_col: str):
    """
    Split the test set (which spans ~2 years) into an early half and a
    late half, and compare "Other"-class recall between them, to check
    whether performance degrades over time within the test period.

    Args:
        df: DataFrame with 'label', 'date_received', and a prediction column.
        pred_col: name of the prediction column to analyze.
    """
    df_sorted = df.sort_values("date_received").reset_index(drop=True)
    midpoint = len(df_sorted) // 2
    early = df_sorted.iloc[:midpoint]
    late = df_sorted.iloc[midpoint:]

    def recall_other(subset):
        actual_other = subset[subset["label"] == 0]
        if len(actual_other) == 0:
            return None, 0
        caught = (actual_other[pred_col] == 0).sum()
        return caught / len(actual_other), len(actual_other)

    early_recall, early_n = recall_other(early)
    late_recall, late_n = recall_other(late)

    print(f"=== Recall (Other) over time, within test period ({pred_col}) ===")
    print(f"Early half of test period ({early['date_received'].min().date()} to "
          f"{early['date_received'].max().date()}): "
          f"recall={early_recall}, n_other={early_n}")
    print(f"Late half of test period ({late['date_received'].min().date()} to "
          f"{late['date_received'].max().date()}): "
          f"recall={late_recall}, n_other={late_n}")
    print()


if __name__ == "__main__":
    try:
        df = load_predictions("data/processed/test_with_predictions.csv")

        for pred_col in ["lr_pred", "rf_pred"]:
            print(f"\n{'#'*20} Analysis for {pred_col} {'#'*20}\n")
            show_misclassified_other(df, pred_col, n=5)
            analyze_by_length(df, pred_col)
            analyze_recall_over_time(df, pred_col)

    except Exception as e:
        print(f"ERROR: Failure analysis failed: {e}")
        raise
    