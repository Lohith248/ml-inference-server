"""HuggingFace model loader and batch inference function.

Uses distilbert-base-uncased-finetuned-sst-2-english for sentiment analysis.
The model is loaded once at startup and shared across all requests.
"""

import logging

import torch
from transformers import pipeline

logger = logging.getLogger(__name__)

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

_pipeline = None
_is_loaded = False


def load_model() -> None:
    """Load the sentiment analysis pipeline. Called once at app startup."""
    global _pipeline, _is_loaded
    device = 0 if torch.cuda.is_available() else -1
    device_name = "CUDA" if device == 0 else "CPU"
    logger.info("Loading model '%s' on %s...", MODEL_NAME, device_name)

    _pipeline = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        device=device,
        truncation=True,
        max_length=512,
    )
    _is_loaded = True
    logger.info("Model loaded successfully.")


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
    if _pipeline is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    with torch.no_grad():
        results = _pipeline(texts, batch_size=len(texts))

    return results
