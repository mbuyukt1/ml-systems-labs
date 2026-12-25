from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException
import numpy as np
import torch

from app.model_utils import load_model, predict_probs, validate_normalized_tensor_input
from app.schemas import FASHION_CLASSES, PredictRequest, PredictResponse

DEFAULT_CKPT = Path(os.getenv("MODEL_CHECKPOINT", "checkpoints/fashion_cnn_fp32.pt"))
LOG_PATH = Path(os.getenv("REQUEST_LOG_PATH", "logs/requests.jsonl"))


def append_request_log(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = load_model(DEFAULT_CKPT, device=device)
    app.state.device = device
    app.state.model = model
    app.state.checkpoint_path = str(DEFAULT_CKPT)
    yield


app = FastAPI(title="Fashion-MNIST Inference Service (Lab 10)", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    model_loaded = getattr(app.state, "model", None) is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "checkpoint": getattr(app.state, "checkpoint_path", str(DEFAULT_CKPT)),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        x = validate_normalized_tensor_input(payload.image).to(app.state.device)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    probs = predict_probs(app.state.model, x)
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_bytes = x.numpy().tobytes()
    input_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]

    append_request_log(
        {
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": input_hash,
            "prediction": pred_idx,
            "confidence": round(confidence, 6),
            "latency_ms": round(latency_ms, 5),
        }
    )

    return PredictResponse(
        predicted_class=pred_idx,
        class_name=FASHION_CLASSES[pred_idx],
        confidence=round(confidence, 6),
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=round(latency_ms, 5),
    )