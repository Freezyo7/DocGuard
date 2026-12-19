"""FastAPI + Uvicorn triage service for DocGuard KYC ONNX model.

Run:
    uvicorn app.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

DEFAULT_MODEL_PATH = Path(os.getenv("DOCGUARD_MODEL_PATH", "artifacts/docguard_mobilenetv3.onnx"))
DEFAULT_LABELS_PATH = Path(os.getenv("DOCGUARD_LABELS_PATH", "artifacts/labels.json"))
ACCEPT_THRESHOLD = float(os.getenv("DOCGUARD_ACCEPT_THRESHOLD", "0.80"))

TriageStatus = Literal["ACCEPT", "REJECT", "MANUAL_REVIEW"]

ACTIONABLE_MESSAGES: Dict[str, str] = {
    "blur": "Image is too blurry. Hold the camera steady, tap to focus on the text, and retake the photo.",
    "glare": "Bright glare detected on the card. Move away from direct light or tilt the document slightly and retake.",
    "cropped": "Part of the document is cut off. Pull the camera back so all four corners fit inside the frame and retake.",
    "rotated": "Document is tilted or sideways. Align the card horizontally inside the frame and retake.",
}


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    classes: List[str]
    accept_threshold: float


class TriageResponse(BaseModel):
    label: str = Field(..., description="Predicted document quality class.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Softmax probability of predicted label.")
    status: TriageStatus = Field(..., description="Triage decision: ACCEPT, REJECT, or MANUAL_REVIEW.")
    user_message: str = Field(..., description="Actionable guidance for the end user.")
    latency_ms: float = Field(..., ge=0.0, description="ONNX Runtime inference latency in milliseconds.")
    probabilities: Dict[str, float] = Field(..., description="Per-class softmax probabilities.")


class _ModelState:
    session: Optional[ort.InferenceSession] = None
    input_name: str = ""
    output_name: str = ""
    classes: List[str] = []
    image_size: int = 224
    mean: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    model_path: Path = DEFAULT_MODEL_PATH


state = _ModelState()


def _load_model(model_path: Path, labels_path: Path) -> None:
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    if "classes" in meta:
        state.classes = list(meta["classes"])
    else:
        idx_map: Dict[str, str] = meta["idx_to_class"]
        state.classes = [idx_map[str(i)] for i in range(len(idx_map))]

    state.image_size = int(meta.get("image_size", 224))
    state.mean = np.array(meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
    state.std = np.array(meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    state.session = session
    state.input_name = session.get_inputs()[0].name
    state.output_name = session.get_outputs()[0].name
    state.model_path = model_path


def _preprocess_bytes(raw: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img = img.convert("RGB").resize(
                (state.image_size, state.image_size), Image.Resampling.BILINEAR
            )
            arr = np.asarray(img, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unreadable image file: {exc}") from exc

    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    arr = (arr - state.mean) / state.std
    return np.ascontiguousarray(arr, dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _decide_triage(label: str, confidence: float) -> tuple[TriageStatus, str]:
    if label == "valid" and confidence >= ACCEPT_THRESHOLD:
        return (
            "ACCEPT",
            "Document looks clear and properly framed. Proceeding to verification.",
        )
    if label == "valid":
        return (
            "MANUAL_REVIEW",
            "Document appears valid, but confidence is below the auto-accept threshold. "
            "Routed for manual review or retake in even lighting.",
        )
    if confidence >= ACCEPT_THRESHOLD:
        return (
            "REJECT",
            ACTIONABLE_MESSAGES.get(
                label,
                f"Document failed quality check ({label}). Please retake a clear photo.",
            ),
        )
    return (
        "MANUAL_REVIEW",
        f"Possible {label} issue detected with moderate confidence. "
        "Please retake a clearer photo or wait for manual review.",
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_model(DEFAULT_MODEL_PATH, DEFAULT_LABELS_PATH)
    yield
    state.session = None


app = FastAPI(
    title="DocGuard KYC Triage API",
    description="Real-time KYC document quality screening served via ONNX Runtime.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Return service and ONNX model readiness status."""
    return HealthResponse(
        status="ok" if state.session is not None else "unavailable",
        model_loaded=state.session is not None,
        model_path=state.model_path.as_posix(),
        classes=state.classes,
        accept_threshold=ACCEPT_THRESHOLD,
    )


@app.post("/triage", response_model=TriageResponse, tags=["triage"])
async def triage(file: UploadFile = File(..., description="ID document image to evaluate.")) -> TriageResponse:
    """Classify an uploaded document image and return an actionable triage decision."""
    if state.session is None:
        raise HTTPException(status_code=503, detail="ONNX model is not loaded.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    tensor = _preprocess_bytes(raw)

    t0 = time.perf_counter()
    logits = state.session.run([state.output_name], {state.input_name: tensor})[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = _softmax(logits)
    pred_idx = int(np.argmax(probs))
    label = state.classes[pred_idx]
    confidence = float(probs[pred_idx])
    status, user_message = _decide_triage(label, confidence)

    return TriageResponse(
        label=label,
        confidence=round(confidence, 6),
        status=status,
        user_message=user_message,
        latency_ms=round(latency_ms, 2),
        probabilities={state.classes[i]: round(float(probs[i]), 6) for i in range(len(state.classes))},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False)
