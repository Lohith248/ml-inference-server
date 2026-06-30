"""HuggingFace model loader — ONNX Runtime inference only.

The ONNX model is pre-exported during the Docker build stage (no torch at
runtime). At startup we load the .onnx weights directly via ORTModel, which
keeps peak memory well under 200MB — safe for Render's 512MB free tier.
"""

import logging
import os

from transformers import AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

# Path written by the Docker builder stage
ONNX_MODEL_PATH = "/app/onnx_model"
# Fallback model name (used in local dev without Docker)
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

_pipeline = None
_is_loaded = False


def load_model() -> None:
    """Load the sentiment pipeline from the pre-exported ONNX model.

    Prefers /app/onnx_model (Docker image) and falls back to downloading
    the ONNX model on the fly when running outside Docker (local dev).
    Called once at app startup via FastAPI lifespan.
    """
    global _pipeline, _is_loaded

    from optimum.onnxruntime import ORTModelForSequenceClassification

    if os.path.exists(ONNX_MODEL_PATH):
        model_path = ONNX_MODEL_PATH
        export = False
        logger.info("Loading pre-exported ONNX model from %s", model_path)
    else:
        # Local dev fallback — export on the fly (requires torch)
        model_path = MODEL_NAME
        export = True
        logger.info("ONNX model not found locally, exporting from HuggingFace (dev mode)")

    model = ORTModelForSequenceClassification.from_pretrained(model_path, export=export)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    _pipeline = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        truncation=True,
        max_length=512,
    )
    _is_loaded = True
    logger.info("Model loaded successfully via ONNX Runtime.")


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

    results = _pipeline(texts, batch_size=len(texts))
    return results
