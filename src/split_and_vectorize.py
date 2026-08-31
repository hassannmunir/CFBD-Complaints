"""
split_and_vectorize.py

Purpose: Take the cleaned complaints data and (1) split it by time
(train = earliest 80% of dates, test = latest 20%), then (2) vectorize
the narrative text with TF-IDF, fitting ONLY on the training set.

Why time-based split, not random:
- The task requires simulating a real deployment scenario: a model trained
  on past complaints predicting future ones. A random split would let the
  model "see the future" during training (e.g. train on a complaint filed
  in 2022 while testing on one from 2016), which is not how this model
  would actually be used in production.

Why fit TF-IDF only on train:
- Fitting on the full dataset (train+test) would leak information about
  the test set's vocabulary into training -- the model would effectively
  get a preview of words that only appear in future complaints. Fitting
  only on train and then transforming test keeps the evaluation honest.

Why TF-IDF (word unigrams + bigrams) over bag-of-words or embeddings:
- Dataset size is small (200 rows total). Pretrained embeddings (e.g.
  BERT-style) are built for much larger corpora and would be overkill /
  prone to overfitting or adding noise with so few examples. TF-IDF with
  bigrams is lightweight, interpretable, and captures short negation
  phrases like "not receive" as a single feature, unlike unigram-only
  bag-of-words which would separate "not" and "receive".
"""

import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer


def load_cleaned_data(path: str) -> pd.DataFrame:
    """
    Load the cleaned complaints CSV produced by data_cleaning.py.

    Args:
        path: path to the cleaned CSV.

    Returns:
        DataFrame with the cleaned data.

    Raises:
        FileNotFoundError: if the cleaned CSV does not exist.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Cleaned data not found at {path}. Run data_cleaning.py first."
        )
    return df


def time_based_split(df: pd.DataFrame, date_col: str = "date_received", train_frac: float = 0.8):
    """
    Split the DataFrame by time: the earliest train_frac of the date range
    goes to train, the remaining (most recent) rows go to test.

    Args:
        df: DataFrame containing a date column.
        date_col: name of the date column.
        train_frac: fraction of rows (by date order) to assign to train.

    Returns:
        (train_df, test_df, cutoff_date) tuple.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    split_idx = int(len(df) * train_frac)
    cutoff_date = df.iloc[split_idx - 1][date_col]

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    print(f"Date range: {df[date_col].min().date()} to {df[date_col].max().date()}")
    print(f"Cutoff date (last date in train): {cutoff_date.date()}")
    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")
    print(f"Train label distribution:\n{train_df['label'].value_counts(normalize=True)}")
    print(f"Test label distribution:\n{test_df['label'].value_counts(normalize=True)}")

    return train_df, test_df, cutoff_date


def fit_vectorizer(train_texts: pd.Series) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer on the training narratives only.

    Uses unigrams + bigrams (ngram_range=(1,2)) so short negation phrases
    like "not receive" are captured as a single feature rather than being
    split into separate, less meaningful unigrams.

    A custom stopword handling is NOT used here (i.e. we do not pass
    stop_words='english') because sklearn's default English stopword list
    removes negation words like "not"/"no"/"never", which we found changes
    complaint meaning (e.g. "could not make or receive calls" would become
    "make receive calls"). Keeping all words, combined with bigrams,
    preserves that signal.

    Args:
        train_texts: Series of cleaned narrative text (train set only).

    Returns:
        A fitted TfidfVectorizer.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,          # ignore terms that appear in fewer than 2 train docs (reduces noise)
        max_features=5000  # cap vocabulary size given the small dataset
    )
    vectorizer.fit(train_texts)
    return vectorizer


def run_split_and_vectorize(input_path: str, output_dir: str):
    """
    Run the full split + vectorization pipeline and save all artifacts
    needed by the next step (model training).

    Args:
        input_path: path to the cleaned complaints CSV.
        output_dir: directory to save train/test splits and the vectorizer.
    """
    try:
        df = load_cleaned_data(input_path)
        train_df, test_df, cutoff_date = time_based_split(df)

        vectorizer = fit_vectorizer(train_df["narrative_clean"])

        os.makedirs(output_dir, exist_ok=True)

        # Save the raw train/test DataFrames (still text form, for failure analysis later)
        train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

        # Save the fitted vectorizer so training/serving scripts can reuse it
        with open(os.path.join(output_dir, "tfidf_vectorizer.pkl"), "wb") as f:
            pickle.dump(vectorizer, f)

        # Save metadata (cutoff date, counts) for the report
        with open(os.path.join(output_dir, "split_info.txt"), "w") as f:
            f.write(f"Cutoff date: {cutoff_date.date()}\n")
            f.write(f"Train rows: {len(train_df)}\n")
            f.write(f"Test rows: {len(test_df)}\n")
            f.write(f"Vocabulary size: {len(vectorizer.vocabulary_)}\n")

        print(f"Saved train.csv, test.csv, tfidf_vectorizer.pkl, split_info.txt to {output_dir}")
        print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

    except Exception as e:
        print(f"ERROR: Split and vectorize pipeline failed: {e}")
        raise


if __name__ == "__main__":
    INPUT_PATH = "data/processed/cleaned_complaints.csv"
    OUTPUT_DIR = "data/processed"
    run_split_and_vectorize(INPUT_PATH, OUTPUT_DIR)