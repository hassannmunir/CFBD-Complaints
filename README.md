# Consumer Complaint Classification: Debt Collection vs. Other

A binary text classifier that predicts, from consumer complaint narrative text alone, whether a CFPB complaint belongs to the **Debt Collection** category or the **Other** category — deployed as a small FastAPI service.

---

## Quick Summary

**What is this project?** An AI model that reads a customer's complaint text and predicts whether it's about a **debt collector** chasing money, or something **else** (like a credit report mistake).

**Why is this hard?** Most complaints (83%) are debt collection, and only a few (17%) are "other." A lazy model could just always guess "debt collection" and still be right most of the time — but that isn't useful. The real goal was to build something smarter than that lazy guess.

**What did we find?** Both models beat the lazy baseline, but still struggled to correctly catch the rare "other" complaints — especially when those complaints mentioned a debt collection agency but were really about a credit report error, not the debt itself. This failure pattern is explained in detail in [Section 7](#7-failure-analysis).

**What's included?** Data cleaning steps, two trained models, evaluation results, a failure analysis of what the models get wrong and why, and a small API that lets anyone submit a complaint and get a live prediction.

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Feature Engineering](#3-feature-engineering)
4. [Baseline](#4-baseline)
5. [Train/Test Split](#5-traintest-split)
6. [Modeling and Evaluation](#6-modeling-and-evaluation)
7. [Failure Analysis](#7-failure-analysis)
8. [FastAPI Deployment](#8-fastapi-deployment)
9. [Conclusion](#9-conclusion)
10. [Assignment Requirements Checklist](#10-assignment-requirements-checklist)
11. [Project Structure](#11-project-structure)
12. [How to Run](#12-how-to-run)
13. [Known Limitations](#13-known-limitations)

---

## 1. Problem Statement

This project builds a binary text classifier that predicts, from the free-text `consumer_complaint_narrative` field alone, whether a CFPB consumer complaint belongs to the **Debt Collection** category or the **Other** category. The dataset is treated explicitly as an imbalanced classification problem.

## 2. Dataset

- **Source:** CFPB Consumer Complaint Database (2013–2023 subset, Kaggle mirror)
- **Raw size:** 500 rows, 18 columns
- Of these, 300 rows had a missing/empty `consumer_complaint_narrative` and were dropped, since the task requires predicting from narrative text alone.
- **Final usable dataset: 200 rows**
- **Label construction:** `product == "Debt collection"` → label `1`; all other product values (`"Credit reporting"`, `"Credit reporting, credit repair services, or other personal consumer reports"`) → label `0` ("Other").
- **Resulting class balance:** 83% Debt Collection / 17% Other — close to, though not identical to, the 87/13 split described in the assignment brief, a difference attributable to the smaller sample size after removing rows with no narrative.

## 3. Feature Engineering

### 3.1 Redaction Handling (`XXXX`)
Redaction density (`XXXX` count ÷ word count) was measured by class:
- Debt Collection: ~0.067
- Other (Credit reporting): ~0.085

Since densities are similar across classes, redaction density alone doesn't carry a strong class signal. `XXXX` sequences were **replaced** with a `<REDACTED>` token rather than stripped entirely, preserving sentence structure for the TF-IDF vectorizer.

### 3.2 Lowercasing, Punctuation, Stopword Removal
A real example in the data showed that removing "not" flips meaning: *"could not make or receive calls"* becomes *"make receive calls"* under naive stopword removal. A standard English stopword list was therefore **not** applied. Instead, TF-IDF with **unigrams + bigrams** was used so negation phrases like "not receive" are captured as a single feature.

### 3.3 Vectorization Method
> **Quick explainer:** Models can't read words directly — text has to be turned into numbers first. **TF-IDF** turns each complaint into a list of numbers, one per word/phrase, where common words across all complaints get a lower number and distinctive words get a higher number.

**TF-IDF (word unigrams + bigrams, max 5000 features, min_df=2)** was chosen over bag-of-words or pretrained embeddings, since with only 200 total rows (160 train / 40 test), pretrained embeddings risk adding noise or overfitting on a dataset this small.

### 3.4 Class Balance Handling
`class_weight='balanced'` was used in both models rather than undersampling. The training set has only ~23 "Other" examples out of 160 rows; undersampling to match would shrink the training set to roughly 46 rows, discarding most available data. Class weighting keeps all training rows while penalizing minority-class errors more heavily.

## 4. Baseline

**Majority-class baseline:** always predict "Debt Collection".

> **Quick explainer:** **Macro F1** is a score from 0 to 1 that checks how well a model does on **both** classes equally, instead of just overall correctness. A model can look "good" on plain accuracy while completely failing the rare class — Macro F1 catches that. Higher is better.

| Metric | Value |
|---|---|
| Macro F1 | **0.4203** |
| Precision (Other) | 0.00 |
| Recall (Other) | 0.00 |
| Accuracy | 0.72 |

Accuracy alone (72%) looks acceptable but is misleading: the baseline correctly identifies **zero** "Other" complaints. Macro F1 (0.42) reflects this failure and is the metric used throughout this report.

## 5. Train/Test Split

Split by **time**, not randomly, to simulate real deployment (a model trained on past complaints predicting future ones):

| | Train | Test |
|---|---|---|
| Rows | 160 | 40 |
| Date range | up to 2021-03-10 | 2021-03-10 to 2022-12-03 |
| Debt Collection % | 85.6% | 72.5% |
| Other % | 14.4% | 27.5% |

**Cutoff date: 2021-03-10.** The "Other" class proportion nearly doubles from train (14.4%) to test (27.5%) — an early sign of distribution shift over time, discussed further in the failure analysis below.

## 6. Modeling and Evaluation

> **Quick explainer:** A **confusion matrix** is a small table that shows, for each true category, what the model actually predicted — letting you see exactly which complaints got mixed up, not just a single score.

Both models were trained on the same TF-IDF features with `class_weight='balanced'`.

| Model | Macro F1 | Precision (Other) | Recall (Other) | Accuracy |
|---|---|---|---|---|
| Baseline | 0.4203 | 0.00 | 0.00 | 0.72 |
| Logistic Regression | **0.4531** | 0.20 | 0.09 | 0.65 |
| Random Forest | **0.5098** | 1.00 | 0.09 | 0.75 |

Both models beat the baseline's Macro F1. Random Forest achieved the higher Macro F1 and perfect precision on "Other" — but this is deceptive: it only predicted "Other" once across the entire test set (Recall = 0.09), correctly catching just 1 of 11 actual "Other" complaints. High precision with very low recall indicates an overly conservative model, not a reliable one.

**Confusion Matrices** (rows = true, cols = predicted, order = [Other, Debt Collection]):

Logistic Regression:
```
[[ 1 10]
 [ 4 25]]
```

Random Forest:
```
[[ 1 10]
 [ 0 29]]
```

## 7. Failure Analysis

### 7.1 Misclassified "Other" Complaints — Reading the Evidence

Both models missed 10 of 11 "Other" complaints in the test set. Manual review of the misclassified narratives in `test_with_predictions.csv` surfaced a clear pattern:

- Most of the misclassified complaints explicitly name a real debt collection agency (Enhanced Recovery Company / ERC) — but the stated grievance is about **inaccurate credit reporting / furnishing**, not about debt recovery tactics (calls, threats, repayment demands).
- The vocabulary used (agency names, "furnish," "reporting," "credit profile," "account") overlaps heavily with genuine Debt Collection complaints, since a debt collector is the entity being complained about even though the *complaint category* is Credit Reporting.
- One outlier complaint centers on identity theft but still shares the long, legally-worded narrative style of the others (see Section 7.2).

The models appear to key on surface-level topic words (presence of a collection agency, account numbers, dollar amounts) rather than the underlying issue type (repayment demand vs. reporting-accuracy dispute), causing them to conflate "complaint mentions a collection agency" with "complaint is about debt collection."

### 7.2 Narrative Length

| | Mean word count |
|---|---|
| Misclassified "Other" complaints | 97.5 words |
| Correctly classified "Other" complaint | 29 words |

Longer complaints were more likely to be misclassified. Longer narratives tend to include more surrounding context (identity theft mentions, legal language, settlement details) that overlaps with debt-collection vocabulary, making it harder for the model to isolate the credit-reporting signal.

### 7.3 Recall Over Time (Within Test Period)

| Test period half | Recall (Other) | n (Other) |
|---|---|---|
| Early (2021-03-18 to 2021-10-14) | 12.5% | 8 |
| Late (2021-11-05 to 2022-12-03) | 0% | 3 |

Minority-class recall does **not** hold steady — it degrades to zero in the later portion of the test period, consistent with the distribution shift noted in Section 5.

## 8. FastAPI Deployment

A minimal FastAPI service was built and manually verified:

- `POST /predict` — accepts `{"narrative": "..."}`, validates non-empty input via Pydantic, returns predicted label + confidence, and returns a 4xx error on invalid input rather than crashing.
- `GET /health` — liveness check, confirmed returning `{"status": "ok"}`.

The service was tested live with two real narrative types:

1. A genuine debt-collection complaint → predicted "Debt Collection" at 84.5% confidence (correct).
2. An ERC credit-reporting complaint (same pattern identified in Section 7.1) → predicted "Debt Collection" at 65% confidence (**incorrect**).

**Connecting Section 7 to deployment risk:** This live test confirms the offline failure pattern. The API will silently return a confident-but-wrong prediction specifically for complaints involving debt collection agencies that are actually being disputed on **credit-reporting** grounds rather than collection grounds. Because the model relies heavily on surface vocabulary and this complaint type is underrepresented in the 83/17 training split, downstream systems should not treat its output as ground truth for this complaint subtype without human review.

## 9. Conclusion

Both models beat the majority-class baseline on Macro F1, with Random Forest performing best overall (0.51 vs. baseline 0.42). However, both models struggle severely with minority-class recall (0.09), driven by a specific, identifiable failure mode: complaints about credit-reporting disputes against debt collection agencies. Given the very small dataset (200 usable rows), these results should be treated as a first-pass baseline rather than production-ready; a larger, more balanced dataset and additional features (e.g. explicit issue/subissue text) would likely be needed to meaningfully improve minority-class recall.

## 10. Assignment Requirements Checklist

| Requirement | Addressed in |
|---|---|
| Binary classification: Debt Collection vs Other | Section 1, 2 |
| Treated as imbalanced (87/13-style) problem | Section 2, 4 |
| Redaction handling decision + justification | Section 3.1 |
| Lowercasing/punctuation/stopword decision + real example | Section 3.2 |
| Vectorization method choice + dataset-size justification | Section 3.3 |
| Class balance handling, justified | Section 3.4 |
| Majority-class baseline computed | Section 4 |
| Logistic Regression model | Section 6 |
| Random Forest model | Section 6 |
| Macro F1, Precision, Recall (minority class) | Section 6 |
| Full confusion matrix, both models | Section 6 |
| Model(s) beat baseline Macro F1 | Section 6 |
| Time-based split (not random) | Section 5 |
| Actual cutoff date + row counts reported | Section 5 |
| ≥2 evidenced failure patterns | Section 7 (3 patterns) |
| 5 actual misclassified narratives read + common traits identified | Section 7.1 |
| Performance vs. narrative length checked | Section 7.2 |
| Recall stability across time checked | Section 7.3 |
| FastAPI POST /predict, returns class + confidence | `api/main.py`, Section 8 |
| Pydantic input validation, 4xx on bad input | `api/main.py` |
| GET /health endpoint | `api/main.py`, Section 8 |
| Docstrings, exception handling, comments (code quality) | All `src/*.py`, `api/main.py` |

## 11. Project Structure

```
.
├── api/
│   └── main.py              # FastAPI app: /predict, /health
├── src/
│   ├── data_prep.py          # cleaning, redaction handling, label construction
│   ├── features.py           # TF-IDF vectorization
│   ├── train.py               # baseline + Logistic Regression + Random Forest
│   └── evaluate.py            # metrics, confusion matrices, failure analysis
├── data/                      # raw/processed data (gitignored)
├── test_with_predictions.csv  # test set with model predictions
├── requirements.txt
└── README.md
```

## 12. How to Run

```bash
# install dependencies
pip install -r requirements.txt

# train models
python src/train.py

# run the API
uvicorn api.main:app --reload
```

Example request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"narrative": "I have been receiving calls about a debt I do not owe."}'
```

## 13. Known Limitations

- Very small dataset (200 usable rows after dropping empty narratives) — results are a first-pass baseline, not production-ready.
- Minority-class ("Other") recall is low (0.09) for both models.
- The model systematically misclassifies credit-reporting disputes that name a debt collection agency, since it relies on surface vocabulary rather than the underlying issue type.
- Recall on the minority class degrades further in the later portion of the test period, suggesting the model may need periodic retraining as complaint patterns shift over time.
