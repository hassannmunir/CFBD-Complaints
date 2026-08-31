"""
api/main.py

Purpose: Serve the trained Random Forest model (best Macro F1 of the two
models we trained) behind a small FastAPI service with two endpoints:

  POST /predict  - accepts {"narrative": "..."} and returns the predicted
                   class ("Debt Collection" or "Other") plus a confidence
                   score. Returns a clear 4xx error on missing/empty input.
  GET  /health    - simple liveness check.

Why Random Forest and not Logistic Regression:
- Random Forest had the higher Macro F1 on our test set (0.51 vs 0.45),
  so it's the better-performing model of the two to serve.

Run locally with:
    uvicorn api.main:app --reload

Then test with:
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"narrative\": \"They keep calling me about a debt I already paid\"}"
"""

import pickle
import re
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

app = FastAPI(title="CFPB Debt Collection Classifier API")

MODEL_PATH = os.path.join("models", "random_forest.pkl")
VECTORIZER_PATH = os.path.join("data", "processed", "tfidf_vectorizer.pkl")

# Load model and vectorizer once at startup, not on every request, so the
# API stays fast. If either file is missing, fail loudly at startup rather
# than on the first request.
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
except FileNotFoundError as e:
    raise RuntimeError(
        f"Could not load model or vectorizer: {e}. "
        f"Run split_and_vectorize.py and train_models.py before starting the API."
    )


class PredictRequest(BaseModel):
    """
    Request body for POST /predict.

    Attributes:
        narrative: the free-text consumer complaint narrative to classify.
    """
    narrative: str

    @field_validator("narrative")
    @classmethod
    def narrative_must_not_be_empty(cls, value: str) -> str:
        """
        Reject empty or whitespace-only narratives with a validation error,
        which FastAPI/Pydantic automatically turns into a 422 response.
        """
        if value is None or value.strip() == "":
            raise ValueError("narrative must not be empty")
        return value


class PredictResponse(BaseModel):
    """
    Response body for POST /predict.

    Attributes:
        label: predicted class, either "Debt Collection" or "Other".
        confidence: model's confidence (probability) in the predicted class.
    """
    label: str
    confidence: float


def clean_text_for_inference(text: str) -> str:
    """
    Apply the same redaction handling used during training (replace XXXX
    sequences with <REDACTED>) so inference-time text is preprocessed
    identically to training-time text.

    Args:
        text: raw narrative text from the request.

    Returns:
        Cleaned narrative text.
    """
    return re.sub(r"X{2,}", "<REDACTED>", text)


@app.get("/health")
def health_check():
    """
    GET /health

    Simple liveness check endpoint. Returns a static OK response so callers
    (e.g. load balancers, monitoring tools) can confirm the service is up.
    """
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    POST /predict

    Accepts a consumer complaint narrative and returns the predicted class
    ("Debt Collection" or "Other") along with the model's confidence score.

    Args:
        request: PredictRequest containing the narrative field.

    Returns:
        PredictResponse with the predicted label and confidence.

    Raises:
        HTTPException(400): if vectorization or prediction fails unexpectedly
        (e.g. corrupted input that survives Pydantic validation).
    """
    try:
        cleaned = clean_text_for_inference(request.narrative)
        features = vectorizer.transform([cleaned])

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities))

        label = "Debt Collection" if prediction == 1 else "Other"

        return PredictResponse(label=label, confidence=confidence)

    except Exception as e:
        # Any unexpected failure during inference should return a clean
        # 400 error to the caller instead of crashing the service with a
        # raw 500 traceback.
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")