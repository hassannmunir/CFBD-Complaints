"""
data_cleaning.py

Purpose: Load the raw CFPB consumer complaints CSV, keep only the columns
relevant to this task, drop rows with no narrative text, build the binary
target label (Debt Collection vs Other), handle redaction tokens (XXXX),
and save a clean dataset ready for feature engineering.

Why we do it this way (justifications tied to what we observed in the data):
- We keep only 3 columns (date_received, product, consumer_complaint_narrative)
  because the task explicitly requires predicting from narrative text alone;
  every other column is metadata unrelated to the text-classification goal.
- We drop rows with missing narrative because 300 of 500 rows had no
  narrative text at all -- there is nothing for the model to learn from
  those rows, and keeping them would just inject NaNs into training.
- We replace "XXXX" with "<REDACTED>" instead of stripping it, because we
  measured redaction density by class (Debt Collection ~0.067, Other
  ~0.085) and found it does not carry strong class signal; stripping it
  entirely would break sentence structure (e.g. "my account number is XXXX"
  becomes "my account number is"), which is worse for a TF-IDF vectorizer
  than leaving a placeholder token.
"""

import pandas as pd
import re
import os


def load_raw_data(csv_path: str) -> pd.DataFrame:
    """
    Load the raw CFPB complaints CSV from disk.

    Args:
        csv_path: path to the raw CSV file.

    Returns:
        A pandas DataFrame with the raw data.

    Raises:
        FileNotFoundError: if the CSV does not exist at csv_path.
        pd.errors.EmptyDataError: if the CSV is empty/corrupted.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Raw data file not found at: {csv_path}")
    except pd.errors.EmptyDataError:
        raise pd.errors.EmptyDataError(f"Raw data file at {csv_path} is empty or corrupted.")
    return df


def select_relevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only the columns needed for this task: date_received, product,
    and consumer_complaint_narrative. All other columns are metadata not
    used for text-only classification.

    Args:
        df: raw DataFrame.

    Returns:
        DataFrame with only the 3 relevant columns.
    """
    required_cols = ["date_received", "product", "consumer_complaint_narrative"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Expected columns missing from raw data: {missing}")
    return df[required_cols].copy()


def drop_missing_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where consumer_complaint_narrative is null/empty.
    We cannot classify text that does not exist -- this task requires
    predicting from narrative text alone, so rows without it are unusable.

    Args:
        df: DataFrame with a consumer_complaint_narrative column.

    Returns:
        DataFrame with only rows that have narrative text.
    """
    before = len(df)
    df = df[df["consumer_complaint_narrative"].notna()].copy()
    df = df[df["consumer_complaint_narrative"].str.strip() != ""]
    after = len(df)
    print(f"Dropped {before - after} rows with missing/empty narrative "
          f"({before} -> {after} rows).")
    return df


def build_binary_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the multi-value 'product' column into a binary label:
    1 = Debt collection, 0 = Other (all remaining product categories).

    Args:
        df: DataFrame with a 'product' column.

    Returns:
        DataFrame with a new 'label' column (1 = Debt Collection, 0 = Other).
    """
    df["label"] = (df["product"].str.strip().str.lower() == "debt collection").astype(int)
    return df


def handle_redaction(text: str) -> str:
    """
    Replace redaction placeholders (sequences of 2+ 'X' characters, e.g.
    'XXXX' or 'XX/XX/XXXX') with a single '<REDACTED>' token.

    We replace rather than strip so sentence structure stays intact for
    the vectorizer (see module docstring for the justification).

    Args:
        text: a single narrative string.

    Returns:
        The narrative with redaction sequences replaced.
    """
    if not isinstance(text, str):
        return text
    return re.sub(r"X{2,}", "<REDACTED>", text)


def clean_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply redaction handling to every narrative in the DataFrame.

    Args:
        df: DataFrame with a consumer_complaint_narrative column.

    Returns:
        DataFrame with narratives cleaned in place (new column: narrative_clean).
    """
    df["narrative_clean"] = df["consumer_complaint_narrative"].apply(handle_redaction)
    return df


def run_cleaning_pipeline(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Run the full cleaning pipeline end-to-end and save the result to disk.

    Args:
        input_path: path to the raw CSV.
        output_path: path where the cleaned CSV should be saved.

    Returns:
        The cleaned DataFrame.
    """
    try:
        df = load_raw_data(input_path)
        df = select_relevant_columns(df)
        df = drop_missing_narratives(df)
        df = build_binary_label(df)
        df = clean_narratives(df)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved cleaned data to {output_path}")
        print(f"Final shape: {df.shape}")
        print("Label distribution:")
        print(df["label"].value_counts(normalize=True))
        return df
    except Exception as e:
        # Broad catch here is intentional: this is the top-level pipeline
        # entry point, and any failure below should be surfaced clearly
        # rather than crashing with a raw traceback.
        print(f"ERROR: Data cleaning pipeline failed: {e}")
        raise


if __name__ == "__main__":
    RAW_PATH = "data/raw/CFPB_Consumer_Complaints_2024.csv"
    OUTPUT_PATH = "data/processed/cleaned_complaints.csv"
    run_cleaning_pipeline(RAW_PATH, OUTPUT_PATH)