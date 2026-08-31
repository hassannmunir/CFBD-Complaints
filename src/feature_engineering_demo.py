"""
feature_engineering_demo.py

Purpose: A short, standalone demonstration of the 4 feature engineering
decisions used in this project (Section 4 of the brief). This script does
NOT redo the pipeline -- it reuses the actual functions from
data_cleaning.py and split_and_vectorize.py so there is only one source of
truth for the logic. This file exists purely so the reasoning behind each
decision can be shown in one place, with a quick before/after example.

Run with: python src/feature_engineering_demo.py
"""

import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(__file__))
from data_cleaning import handle_redaction          # noqa: E402
from split_and_vectorize import fit_vectorizer      # noqa: E402


def demo_redaction():
    """Show a before/after example of redaction handling (Section 4.1)."""
    example = "I contacted XXXX bank about account number XXXX on XX/XX/XXXX."
    print("=== 4.1 Redaction Handling ===")
    print(f"Before: {example}")
    print(f"After:  {handle_redaction(example)}")
    print("Decision: replace XXXX with <REDACTED> (not strip) -- redaction "
          "density was similar across both classes (~0.067 vs ~0.085), so it "
          "carries little class signal, but stripping breaks sentence "
          "structure (e.g. 'account number is' vs 'account number is XXXX').\n")


def demo_negation_handling():
    """Show why negation words are preserved instead of removed (Section 4.2)."""
    example = "I could not make or receive calls at my home address."
    naive_stopword_removed = "could make receive calls home address"
    print("=== 4.2 Stopword / Negation Handling ===")
    print(f"Original: {example}")
    print(f"If 'not' were removed (naive stopword list): {naive_stopword_removed}")
    print("Decision: do NOT remove negation words (not/no/never); use TF-IDF "
          "bigrams instead so 'not receive' is captured as one feature, "
          "preserving the negated meaning.\n")


def demo_vectorization():
    """Show a small TF-IDF example fit on a few sample sentences (Section 4.3)."""
    sample_train_texts = pd.Series([
        "They keep calling me about a debt I already paid",
        "This company is reporting inaccurate information on my credit report",
        "They keep calling me about a debt collection account",
        "This company is reporting my credit report account incorrectly",
    ])
    vectorizer = fit_vectorizer(sample_train_texts)
    print("=== 4.3 Vectorization Method ===")
    print(f"Vectorizer: TF-IDF, ngram_range=(1,2)")
    print(f"Sample vocabulary learned: {list(vectorizer.vocabulary_.keys())[:10]}")
    print("Decision: TF-IDF (not bag-of-words or pretrained embeddings) -- "
          "the full dataset is only 200 rows, too small for embeddings to "
          "add value without overfitting risk.\n")


def demo_class_balance():
    """Show how class_weight='balanced' assigns weights (Section 4.4)."""
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np

    # Roughly matches our real train split: 137 Debt Collection, 23 Other
    y_train_example = np.array([1] * 137 + [0] * 23)
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train_example)
    print("=== 4.4 Class Balance Handling ===")
    print(f"Class weights (balanced): Other={weights[0]:.2f}, Debt Collection={weights[1]:.2f}")
    print("Decision: class_weight='balanced' (not undersampling) -- "
          "undersampling would shrink the ~160-row train set down to ~46 "
          "rows, discarding most available data.\n")


if __name__ == "__main__":
    try:
        demo_redaction()
        demo_negation_handling()
        demo_vectorization()
        demo_class_balance()
    except Exception as e:
        print(f"ERROR: Feature engineering demo failed: {e}")
        raise