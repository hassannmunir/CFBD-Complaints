# Consumer Complaint Classification: Debt Collection vs. Other

---

## Quick Summary (Plain English — start here if you're new to this)

**What is this project?** We built a small AI model that reads a customer's
complaint text and guesses whether it's about a **debt collector** chasing
money, or something **else** (like a credit report mistake).

**Why is this hard?** Most of the complaints (83%) are debt collection, and
only a few (17%) are "other." A lazy model could just always guess "debt
collection" and still be right most of the time — but that's not actually
useful. Our real job was to build something smarter than that lazy guess.

**What did we find?** Our models did beat the lazy guess, but they still
struggled to correctly catch the rare "other" complaints — especially when
those complaints mentioned a debt collection agency but were really about a
credit report error, not the debt itself. That confusion pattern, and how
we found it, is explained in Section 7.

**What's in this report?** How we cleaned the data, the two models we
tried, how well they did, why they failed on certain complaints, and a
small web service (API) that lets anyone submit a complaint and get a
live prediction back.

---

## 1. Problem Statement

This project builds a binary text classifier that predicts, from the free-text
`consumer_complaint_narrative` field alone, whether a CFPB consumer complaint
belongs to the **Debt Collection** category or the **Other** category. The
dataset is treated explicitly as an imbalanced classification problem.

## 2. Dataset

- Source: CFPB Consumer Complaint Database (2013–2023 subset, Kaggle mirror).
- Raw size: 500 rows, 18 columns.
- Of these, 300 rows had a missing/empty `consumer_complaint_narrative` and
  were dropped, since the task requires predicting from narrative text alone
  and there is nothing for a model to learn from an empty narrative.
- **Final usable dataset: 200 rows.**
- Label construction: `product == "Debt collection"` → label 1; all other
  product values (`"Credit reporting"`, `"Credit reporting, credit repair
  services, or other personal consumer reports"`) → label 0 ("Other").
- Resulting class balance: **83% Debt Collection / 17% Other** — close to,
  though not identical to, the 87/13 split described in the assignment brief,
  a difference attributable to the smaller sample size after removing rows
  with no narrative.

## 3. Feature Engineering

All decisions below are justified against patterns actually observed in this
dataset, not generic textbook defaults.

### 3.1 Redaction Handling (XXXX)
We measured redaction density (XXXX count ÷ word count) by class:
- Debt Collection: ~0.067
- Other (Credit reporting): ~0.085

The densities are similar across classes, so redaction density does not
carry a strong class signal by itself. Given that, we chose to **replace**
`XXXX` sequences with a `<REDACTED>` token rather than stripping them
entirely. Stripping would break sentence structure (e.g. "my account number
is XXXX" becomes "my account number is"), which is worse for a TF-IDF
vectorizer than preserving a placeholder token that keeps sentence structure
and length intact.

### 3.2 Lowercasing, Punctuation, Stopword Removal
We found a real example in the data where removing "not" flips the meaning
of a complaint: *"could not make or receive calls"* becomes *"make receive
calls"* under naive stopword removal — the opposite of the original meaning.
We therefore did **not** apply a standard English stopword list (which
removes negations like "not", "no", "never"). Instead we relied on TF-IDF
with **unigrams + bigrams**, so short negation phrases like "not receive"
are captured as a single bigram feature rather than being split apart.

### 3.3 Vectorization Method

> 📘 *Quick explainer: Models can't read words directly — text has to be
> turned into numbers first. **TF-IDF** turns each complaint into a list of
> numbers, one per word/phrase, where common words across all complaints
> get a lower number and distinctive words get a higher number.*

We chose **TF-IDF (word unigrams + bigrams, max 5000 features, min_df=2)**
over bag-of-words or pretrained embeddings. Justification: with only 200
total rows (160 train / 40 test), pretrained embedding models are built for
much larger corpora and risk adding noise or overfitting on a dataset this
small. TF-IDF is lightweight, interpretable, and well-suited to small text
corpora.

### 3.4 Class Balance Handling
We used **`class_weight='balanced'`** in both models rather than
undersampling. The training set has only ~23 "Other" examples out of 160
rows; undersampling the majority class to match would shrink the training
set to roughly 46 rows, discarding most of the available data. Class
weighting keeps all training rows while penalizing minority-class errors
more heavily during training.

## 4. Baseline

**Majority-class baseline**: always predict "Debt Collection".

> 📘 *Quick explainer: **Macro F1** is a score from 0 to 1 that checks how
> well a model does on **both** classes equally (Debt Collection AND
> Other), instead of just overall correctness. A model can look "good" on
> plain accuracy while completely failing the rare class — Macro F1 catches
> that. Higher is better.*

| Metric | Value |
|---|---|
| Macro F1 | **0.4203** |
| Precision (Other) | 0.00 |
| Recall (Other) | 0.00 |
| Accuracy | 0.72 |

Accuracy alone (72%) looks acceptable but is misleading: the baseline
correctly identifies **zero** "Other" complaints. Macro F1 (0.42) reflects
this failure and is the metric used throughout this report.

## 5. Train/Test Split

Split by time, not randomly, to simulate real deployment (a model trained on
past complaints predicting future ones):

| | Train | Test |
|---|---|---|
| Rows | 160 | 40 |
| Date range | up to 2021-03-10 | 2021-03-10 to 2022-12-03 |
| Debt Collection % | 85.6% | 72.5% |
| Other % | 14.4% | 27.5% |

**Cutoff date: 2021-03-10.** Notably, the "Other" class proportion nearly
doubles from train (14.4%) to test (27.5%) — an early sign of distribution
shift over time, discussed further in the failure analysis below.

## 6. Modeling and Evaluation

> 📘 *Quick explainer: A **confusion matrix** is a small table that shows,
> for each true category, what the model actually predicted. It lets you
> see exactly which complaints got mixed up, not just a single score.*

Both models were trained on the same TF-IDF features with
`class_weight='balanced'`.

| Model | Macro F1 | Precision (Other) | Recall (Other) | Accuracy |
|---|---|---|---|---|
| Baseline | 0.4203 | 0.00 | 0.00 | 0.72 |
| Logistic Regression | **0.4531** | 0.20 | 0.09 | 0.65 |
| Random Forest | **0.5098** | 1.00 | 0.09 | 0.75 |

Both models beat the baseline's Macro F1. Random Forest achieved the higher
Macro F1 and perfect precision on "Other" — but this is deceptive: it only
predicted "Other" once across the entire test set (Recall = 0.09), meaning it
correctly caught just 1 of 11 actual "Other" complaints. High precision with
very low recall indicates an overly conservative model, not a reliable one.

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

Both models missed 10 of 11 "Other" complaints in the test set. Below are
5 of the actual misclassified narratives (truncated), read directly from
`test_with_predictions.csv`:

1. **(2021-04-06)** *"Enhanced Recovery Company (ERC) is failing to uphold
   Federal Law, regarding reporting 100% accurate information; ERC is
   reporting INACCURATE, unfair information on my credit profile, which is
   affecting my ability to obtain credit..."*
2. **(2021-05-29)** *"On \<REDACTED\> my 3rd attempted to reach out to
   Enhanced Recovery CO LLC for improper account reporting or furnishing on
   my credit report."*
3. **(2021-07-23)** *"I have reached out to the company on several occasions
   asking them to provide me with the information that have under my name
   and social. I asked them to prove they had the legal right to report this
   information on my credit report..."*
4. **(2021-08-13)** *"Enhanced Recovery CO L is reporting an account from
   \<REDACTED\> account number ending in \<REDACTED\> in the balance of
   $2800.00 on my credit report. I have no knowledge of this account and I'm
   asking this collection agency to furnish full proof that this belongs to
   me..."*
5. **(2021-08-15)** *"I am a victim of identity theft and I have submitted a
   notarized affidavit which serves as a legal document to my identity
   theft. I am also a victim of the \<REDACTED\> breach and opted out of the
   settlement..."*

**What these have in common:**
- 4 of the 5 explicitly name **Enhanced Recovery Company (ERC)**, an actual
  debt collection agency — but the stated grievance in every case is about
  **inaccurate credit reporting / furnishing**, not about debt recovery
  tactics (calls, threats, repayment demands).
- The language used ("furnish", "reporting", "credit profile", "account")
  overlaps heavily with vocabulary that also appears in genuine Debt
  Collection complaints, because a debt collector is the entity being
  complained about even though the *complaint category* is Credit Reporting.
- Complaint #5 differs slightly — it centers on identity theft — but still
  shares long, legally-worded narrative style with the others, which we
  examine further in Section 7.2.

The model appears to key on surface-level topic words (the presence of a
collection agency, account numbers, financial amounts) rather than the
underlying issue type (repayment demand vs. reporting accuracy dispute),
causing it to conflate "complaint mentions a collection agency" with
"complaint is about debt collection."

### 7.2 Narrative Length
| | Mean word count |
|---|---|
| Misclassified "Other" complaints | 97.5 words |
| Correctly classified "Other" complaint | 29 words |

Longer complaints were more likely to be misclassified. Longer narratives
tend to include more surrounding context (identity theft mentions, legal
language, settlement details) that overlaps with vocabulary common in debt
collection complaints, making it harder for the model to isolate the
credit-reporting signal.

### 7.3 Recall Over Time (Within Test Period)
| Test period half | Recall (Other) | n (Other) |
|---|---|---|
| Early (2021-03-18 to 2021-10-14) | 12.5% | 8 |
| Late (2021-11-05 to 2022-12-03) | 0% | 3 |

Minority-class recall does **not** hold steady — it degrades to zero in the
later portion of the test period, consistent with the distribution shift
noted in Section 5 (the "Other" class becoming more prevalent over time
while the model's ability to catch it worsens).

## 8. FastAPI Deployment

A minimal FastAPI service was built and manually verified:
- `POST /predict` — accepts `{"narrative": "..."}`, validates non-empty input
  via Pydantic, returns predicted label + confidence, and returns a 4xx error
  on invalid input rather than crashing.
- `GET /health` — liveness check, confirmed returning `{"status": "ok"}`.

The service was tested live with two real narrative types:
1. A genuine debt-collection complaint → predicted "Debt Collection" at
   84.5% confidence (correct).
2. An ERC credit-reporting complaint (same pattern identified in Section
   7.1) → predicted "Debt Collection" at 65% confidence (**incorrect**).

**Connecting Section 7 to deployment risk:** This live test confirms the
failure pattern found during offline analysis. The API will silently return
a confident-but-wrong prediction specifically for complaints involving debt
collection agencies that are actually being disputed on **credit-reporting**
grounds rather than collection grounds — e.g. a consumer disputing inaccurate
furnishing by a collection agency. Because the model relies heavily on
surface vocabulary (agency names, "account," "collection"), and because this
type of complaint is exactly the kind of edge case underrepresented in the
83/17 training split, the API cannot be trusted to flag these complaints
correctly, and downstream systems relying on it should not treat its output
as ground truth for this complaint subtype without human review.

## 9. Conclusion

Both models beat the majority-class baseline on Macro F1, with Random Forest
performing best overall (0.51 vs. baseline 0.42). However, both models
struggle severely with minority-class recall (0.09), driven by a specific,
identifiable failure mode: complaints about credit-reporting disputes
against debt collection agencies. Given the very small dataset (200 usable
rows), these results should be treated as a first-pass baseline rather than
production-ready; a larger, more balanced dataset and possibly additional
features (e.g. explicit issue/subissue text) would likely be needed to
meaningfully improve minority-class recall.

## 10. Assignment Requirements Checklist

| Requirement (from brief) | Addressed in |
|---|---|
| Binary classification: Debt Collection vs Other | Section 1, 2 |
| Treated as imbalanced (87/13-style) problem | Section 2, 4.4 |
| Redaction handling decision + justification | Section 3.1 |
| Lowercasing/punctuation/stopword decision + real example | Section 3.2 |
| Vectorization method choice + dataset-size justification | Section 3.3 |
| Class balance handling, justified | Section 3.4 |
| Majority-class baseline computed | Section 4 |
| Logistic Regression model | Section 6 |
| Random Forest model | Section 6 |
| Macro F1, Precision, Recall (minority class) | Section 6 |
| Full confusion matrix, both models | Section 6 |
| Model(s) beat baseline Macro F1 | Section 6 (both beat it) |
| Time-based split (not random) | Section 5 |
| Actual cutoff date + row counts reported | Section 5 |
| ≥2 evidenced failure patterns | Section 7 (3 patterns: agency/topic confusion, length, time-degradation) |
| 5 actual misclassified narratives read + common traits identified | Section 7.1 |
| Performance vs. narrative length checked | Section 7.2 |
| Recall stability across time checked | Section 7.3 |
| FastAPI POST /predict, returns class + confidence | `api/main.py`, Section 8 |
| Pydantic input validation, 4xx on bad input | `api/main.py` (`PredictRequest` validator) |
| GET /health endpoint | `api/main.py`, Section 8 |
| Docstring on every route | `api/main.py` |
| Paragraph connecting API to Section 8 failure mode | Section 8 (final paragraph) |
| Docstrings on every function (code quality) | All `src/*.py` and `api/main.py` files |
| Exception handling: data loading, training, API requests | All `src/*.py` and `api/main.py` files |
| Comments explaining non-obvious decisions | All `src/*.py` and `api/main.py` files |