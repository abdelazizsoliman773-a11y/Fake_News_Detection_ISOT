"""FastAPI service for the saved fake-news classifiers."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DebertaV2Tokenizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("FAKENEWS_MODELS_DIR", PROJECT_DIR / "models"))
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_MODEL = "electra-small"
MAX_LENGTH = 256

MODEL_FOLDERS = {
    "distilbert": "model_1_distilbert_base_uncased",
    "bert": "model_2_bert_base_uncased",
    "roberta": "model_3_roberta_base",
    "albert": "model_4_albert_base_v2",
    "electra-small": "model_5_electra_small_discriminator",
    "deberta-v3-small": "model_6_deberta_v3_small",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_loaded: dict[str, tuple[AutoTokenizer, AutoModelForSequenceClassification]] = {}
_load_lock = RLock()


def load_model(model_key: str):
    if model_key not in MODEL_FOLDERS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model '{model_key}'. Choose one of: {', '.join(MODEL_FOLDERS)}",
        )
    with _load_lock:
        if model_key not in _loaded:
            model_path = MODELS_DIR / MODEL_FOLDERS[model_key]
            if not model_path.is_dir() or not (model_path / "config.json").exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Saved files for '{model_key}' were not found at {model_path}",
                )
            try:
                if model_key == "deberta-v3-small":
                    tokenizer = DebertaV2Tokenizer(
                        vocab_file=str(model_path / "spm.model"),
                        do_lower_case=False,
                    )
                else:
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_path, local_files_only=True
                    )
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_path, local_files_only=True
                ).to(DEVICE)
                model.eval()
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Could not load '{model_key}' from the saved model folder: {exc}",
                ) from exc
            _loaded[model_key] = (tokenizer, model)
    return _loaded[model_key]


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the best practical model once when the service starts.
    load_model(DEFAULT_MODEL)
    yield


app = FastAPI(
    title="Fake News Detection API",
    description="Predict FAKE or REAL for an English news article using one of the six fine-tuned models.",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000, description="News article text")
    model: str = Field(default=DEFAULT_MODEL, description="Model key returned by /models")


class PredictionResponse(BaseModel):
    label: Literal["FAKE", "REAL"]
    confidence: float
    fake_probability: float
    real_probability: float
    model: str


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "favicon.ico", media_type="image/x-icon")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "default_model": DEFAULT_MODEL,
        "loaded_models": sorted(_loaded),
    }


@app.get("/models")
def models():
    return {"models": list(MODEL_FOLDERS), "default": DEFAULT_MODEL}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text must contain at least one non-space character.")
    tokenizer, model = load_model(request.model)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(DEVICE)
    if request.model == "distilbert":
        inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()
    fake_probability, real_probability = float(probabilities[0]), float(probabilities[1])
    predicted_index = 0 if fake_probability >= real_probability else 1
    return PredictionResponse(
        label="FAKE" if predicted_index == 0 else "REAL",
        confidence=max(fake_probability, real_probability),
        fake_probability=fake_probability,
        real_probability=real_probability,
        model=request.model,
    )
