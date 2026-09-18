"""ONNX Runtime model loader — no torch, no transformers at runtime.

The ONNX model is exported once (scripts/export_onnx.py, also run in the
Docker builder stage). At startup we load model.onnx + tokenizer.json with
plain onnxruntime + tokenizers, which keeps the runtime image small.
"""

import json
import logging
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

# Written by scripts/export_onnx.py (Dockerfile WORKDIR is /app → /app/onnx_model)
MODEL_DIR = os.getenv("MODEL_DIR", "onnx_model")

_session: ort.InferenceSession | None = None
_tokenizer: Tokenizer | None = None
_labels: dict[str, str] = {}
_is_loaded = False


def load_model() -> None:
    """Load the ONNX session, tokenizer and label map from MODEL_DIR.

    Called once at app startup via FastAPI lifespan.
    """
    global _session, _tokenizer, _labels, _is_loaded

    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(
            f"{MODEL_DIR} not found. Run `python scripts/export_onnx.py` first."
        )

    _tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    _tokenizer.enable_truncation(max_length=512)
    _tokenizer.enable_padding()
    _session = ort.InferenceSession(
        os.path.join(MODEL_DIR, "model.onnx"), providers=["CPUExecutionProvider"]
    )
    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        _labels = json.load(f)["id2label"]
    _is_loaded = True
    logger.info("Model loaded from %s via ONNX Runtime.", MODEL_DIR)


def is_loaded() -> bool:
    """Check if the model has been loaded."""
    return _is_loaded


def predict_batch(texts: list[str]) -> list[dict]:
    """Run inference on a batch of texts.

    Args:
        texts: List of input strings for sentiment analysis.

    Returns:
        List of dicts, each containing 'label' and 'score' keys.

    Raises:
        RuntimeError: If the model has not been loaded yet.
    """
    if _session is None or _tokenizer is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    encodings = _tokenizer.encode_batch(texts)
    inputs = {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
    }
    logits = _session.run(None, inputs)[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    best = probs.argmax(axis=1)
    return [
        {"label": _labels[str(i)], "score": float(probs[row, i])}
        for row, i in enumerate(best)
    ]
