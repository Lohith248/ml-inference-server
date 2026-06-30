# ─── Stage 1: Builder ───────────────────────────────────────────────────────
# Install torch + optimum, export model to ONNX, then discard torch entirely.
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install build-only deps (torch + optimum for ONNX export)
COPY requirements-build.txt .
RUN pip install --no-cache-dir -r requirements-build.txt

# Export model to ONNX and save to disk — torch is used here and discarded
RUN python -c "\
from optimum.onnxruntime import ORTModelForSequenceClassification; \
from transformers import AutoTokenizer; \
model = ORTModelForSequenceClassification.from_pretrained( \
    'distilbert-base-uncased-finetuned-sst-2-english', export=True); \
model.save_pretrained('/onnx_model'); \
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased-finetuned-sst-2-english'); \
tokenizer.save_pretrained('/onnx_model')"

# ─── Stage 2: Runtime ───────────────────────────────────────────────────────
# Lean image with NO torch — only onnxruntime + FastAPI. Fits in 512MB.
FROM python:3.11-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install lean runtime deps only (no torch, no locust, no pytest)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app/ ./app/

# Copy pre-exported ONNX model from builder stage
COPY --from=builder /onnx_model /app/onnx_model

EXPOSE 8000
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
