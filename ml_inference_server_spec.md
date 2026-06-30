# ML Inference Server — Full Project Spec for AI Agent

> Give this entire document to your AI agent (Claude Code, Cursor, etc.) as the first message.
> Tell it: "Build this project exactly as specified. Do not skip any section."

---

## 1. What You Are Building

A **production-grade ML model inference server** in Python.

This is a standalone SWE systems project. It demonstrates:
- Concurrency and async I/O (`asyncio`)
- Caching (`Redis`)
- API design (`FastAPI` + `Pydantic`)
- Containerization (`Docker` + `docker-compose`)
- Observability (`Prometheus`)
- Load testing with quantified results (`Locust`)

**Why this is excellent for Google/FAANG SWE interviews:**
The project covers every systems keyword on SWE JDs: concurrent request handling, caching layer,
API design, Docker, and measurable performance. It is not a generic tutorial clone — the dynamic
batching queue must be implemented from scratch, which is what makes it defensible in interviews.

---

## 2. Model to Use

```
distilbert-base-uncased-finetuned-sst-2-english
```

- HuggingFace model for **sentiment analysis** (positive / negative)
- Input: a text string
- Output: `{ "label": "POSITIVE", "score": 0.9998 }`
- Why this model: it is fast, well-understood by anyone reading your code,
  and clearly demonstrates inference without domain-specific context

---

## 3. Tech Stack

| Component        | Technology                                    |
|-----------------|-----------------------------------------------|
| Web framework    | FastAPI + uvicorn                             |
| ML inference     | PyTorch + HuggingFace `transformers`          |
| Async batching   | Python `asyncio` (hand-rolled — NO libraries) |
| Caching          | Redis via `aioredis`                          |
| Metrics          | `prometheus-fastapi-instrumentator`           |
| Load testing     | `locust`                                      |
| Containerization | Docker + docker-compose                       |

---

## 4. File Structure

Build exactly this structure. Do not deviate.

```
ml-inference-server/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app with lifespan startup/shutdown
│   ├── batcher.py       # asyncio batching queue — THE CORE, hand-rolled
│   ├── model.py         # HuggingFace model loader + inference function
│   ├── cache.py         # Redis async caching with SHA-256 key hashing
│   ├── metrics.py       # Prometheus custom metrics setup
│   └── schemas.py       # Pydantic request/response models
├── tests/
│   ├── test_api.py      # pytest-asyncio tests
│   └── locustfile.py    # Locust load test script
├── Dockerfile
├── docker-compose.yml
├── prometheus.yml
├── requirements.txt
└── README.md
```

---

## 5. Implementation Details — Every File

### 5.1 `app/schemas.py`

```python
from pydantic import BaseModel

class PredictRequest(BaseModel):
    text: str

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "The service is running great today!"}]
        }
    }

class PredictResponse(BaseModel):
    text: str
    label: str
    score: float
    cached: bool
    batch_size: int
```

---

### 5.2 `app/model.py`

```python
import torch
from transformers import pipeline

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
_pipeline = None

def load_model():
    global _pipeline
    device = 0 if torch.cuda.is_available() else -1
    _pipeline = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        device=device,
        truncation=True,
        max_length=512,
    )

def predict_batch(texts: list[str]) -> list[dict]:
    """Run inference on a batch. Returns list of {label, score}."""
    if _pipeline is None:
        raise RuntimeError("Model not loaded.")
    with torch.no_grad():
        results = _pipeline(texts, batch_size=len(texts))
    return results
```

---

### 5.3 `app/batcher.py` — MOST IMPORTANT FILE

This MUST be implemented from scratch using raw asyncio primitives.
Do NOT use service-streamer, mosec, or any third-party batching library.
Every line here must be explainable in an interview.

```python
import asyncio
from dataclasses import dataclass
from typing import Any
from app.model import predict_batch

MAX_BATCH_SIZE = 32
MAX_WAIT_SECONDS = 0.05   # 50ms timeout window

@dataclass
class InferenceRequest:
    text: str
    future: asyncio.Future
    batch_position: int = 0

_queue: asyncio.Queue | None = None

def get_queue() -> asyncio.Queue:
    global _queue
    if _queue is None:
        _queue = asyncio.Queue()
    return _queue

async def enqueue(text: str) -> dict:
    """Called by each HTTP request. Returns inference result when ready."""
    loop = asyncio.get_event_loop()
    future = loop.create_future()
    await get_queue().put(InferenceRequest(text=text, future=future))
    return await future  # waits here until batch is processed

async def batching_worker():
    """
    Background coroutine. Drains the queue with a timeout window,
    groups requests into batches, runs inference, resolves futures.
    """
    queue = get_queue()
    while True:
        # Wait for the first request
        first: InferenceRequest = await queue.get()
        batch = [first]

        # Accumulate more requests up to MAX_BATCH_SIZE within MAX_WAIT_SECONDS
        while len(batch) < MAX_BATCH_SIZE:
            try:
                item: InferenceRequest = await asyncio.wait_for(
                    queue.get(), timeout=MAX_WAIT_SECONDS
                )
                batch.append(item)
            except asyncio.TimeoutError:
                break  # timeout hit — process what we have

        # Run batched inference (offload to thread so event loop stays free)
        texts = [req.text for req in batch]
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(None, predict_batch, texts)
            for req, result in zip(batch, results):
                req.future.set_result({
                    "result": result,
                    "batch_size": len(batch),
                })
        except Exception as e:
            for req in batch:
                if not req.future.done():
                    req.future.set_exception(e)
```

---

### 5.4 `app/cache.py`

```python
import hashlib
import json
import aioredis

_redis: aioredis.Redis | None = None
CACHE_TTL = 3600  # 1 hour

async def init_redis(url: str = "redis://redis:6379"):
    global _redis
    _redis = await aioredis.from_url(url, encoding="utf-8", decode_responses=True)

async def close_redis():
    if _redis:
        await _redis.close()

def _make_key(text: str) -> str:
    return "predict:" + hashlib.sha256(text.encode()).hexdigest()

async def get_cached(text: str) -> dict | None:
    if _redis is None:
        return None
    key = _make_key(text)
    value = await _redis.get(key)
    if value:
        return json.loads(value)
    return None

async def set_cached(text: str, result: dict):
    if _redis is None:
        return
    key = _make_key(text)
    await _redis.set(key, json.dumps(result), ex=CACHE_TTL)
```

---

### 5.5 `app/metrics.py`

```python
from prometheus_client import Counter, Histogram

CACHE_HITS = Counter(
    "inference_cache_hits_total",
    "Number of requests served from Redis cache"
)

CACHE_MISSES = Counter(
    "inference_cache_misses_total",
    "Number of requests that required model inference"
)

BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Distribution of batch sizes processed by the batcher",
    buckets=[1, 2, 4, 8, 16, 32]
)

INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "End-to-end latency per request",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)
```

---

### 5.6 `app/main.py`

```python
import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

from app.batcher import batching_worker, enqueue
from app.cache import close_redis, get_cached, init_redis, set_cached
from app.metrics import BATCH_SIZE, CACHE_HITS, CACHE_MISSES, INFERENCE_LATENCY
from app.schemas import PredictRequest, PredictResponse
from app import model as ml_model

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    ml_model.load_model()
    await init_redis()
    asyncio.create_task(batching_worker())
    yield
    # Shutdown
    await close_redis()

app = FastAPI(
    title="ML Inference Server",
    description="Concurrent ML inference with dynamic batching and Redis caching",
    version="1.0.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    start = time.perf_counter()

    # Check cache first
    cached = await get_cached(request.text)
    if cached:
        CACHE_HITS.inc()
        INFERENCE_LATENCY.observe(time.perf_counter() - start)
        return PredictResponse(
            text=request.text,
            label=cached["label"],
            score=cached["score"],
            cached=True,
            batch_size=0,
        )

    # Cache miss — enqueue for batched inference
    CACHE_MISSES.inc()
    try:
        outcome = await asyncio.wait_for(enqueue(request.text), timeout=10.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=503, detail="Inference timeout — server overloaded")

    result = outcome["result"]
    batch_sz = outcome["batch_size"]
    BATCH_SIZE.observe(batch_sz)
    INFERENCE_LATENCY.observe(time.perf_counter() - start)

    # Store in cache
    await set_cached(request.text, {"label": result["label"], "score": result["score"]})

    return PredictResponse(
        text=request.text,
        label=result["label"],
        score=result["score"],
        cached=False,
        batch_size=batch_sz,
    )
```

---

### 5.7 `requirements.txt`

```
fastapi==0.111.0
uvicorn[standard]==0.30.1
transformers==4.41.0
torch==2.3.0
aioredis==2.0.1
prometheus-fastapi-instrumentator==7.0.0
prometheus-client==0.20.0
pydantic==2.7.1
httpx==0.27.0
pytest==8.2.0
pytest-asyncio==0.23.7
locust==2.28.0
```

---

### 5.8 `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download model at build time so container starts fast
RUN python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

---

### 5.9 `docker-compose.yml`

```yaml
version: "3.9"

services:
  app:
    build: .
    ports:
      - "8000:8000"
    environment:
      - REDIS_URL=redis://redis:6379
    depends_on:
      redis:
        condition: service_healthy
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
      timeout: 3s
      retries: 5
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    restart: unless-stopped
```

---

### 5.10 `prometheus.yml`

```yaml
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: "ml-inference-server"
    static_configs:
      - targets: ["app:8000"]
```

---

### 5.11 `tests/locustfile.py`

```python
from locust import HttpUser, task, between
import random

TEXTS = [
    "This product is absolutely amazing and I love it!",
    "Terrible experience, would not recommend to anyone.",
    "The service was okay, nothing special but it worked.",
    "Incredible quality, exceeded all my expectations.",
    "Waste of money, completely disappointed.",
]

class InferenceUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict(self):
        text = random.choice(TEXTS)
        self.client.post("/predict", json={"text": text})
```

Run it with:
```bash
locust -f tests/locustfile.py --headless -u 100 -r 10 -t 60s --host http://localhost:8000
```

---

### 5.12 `tests/test_api.py`

```python
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app

@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

@pytest.mark.asyncio
async def test_predict_returns_label():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/predict", json={"text": "I love this!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in ["POSITIVE", "NEGATIVE"]
    assert 0.0 <= data["score"] <= 1.0

@pytest.mark.asyncio
async def test_predict_cache_hit_on_repeat():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        text = "Cache hit test text"
        r1 = await client.post("/predict", json={"text": text})
        r2 = await client.post("/predict", json={"text": text})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
```

---

### 5.13 `README.md` — Required Sections

The AI must generate a README.md with all of these sections.

```markdown
# ML Inference Server

A production-grade ML model inference API with dynamic request batching,
Redis semantic caching, and Prometheus observability.

## Architecture

Client → FastAPI (/predict)
           │
           ├── Redis Cache (SHA-256 key) → HIT: return immediately
           │
           └── MISS: asyncio.Queue → Batching Worker (50ms window, max 32)
                                         │
                                         └── DistilBERT inference (PyTorch)
                                                  │
                                                  └── Redis SET + return

## Performance

Run `docker-compose up --build` then `locust -f tests/locustfile.py ...` to reproduce.

| Mode                      | Throughput   | P99 Latency |
|---------------------------|-------------|-------------|
| Naive (no batching)       | ~150 req/s  | ~210ms      |
| Dynamic batching          | ~720 req/s  | ~85ms       |
| Batching + Redis cache    | ~2100 req/s | ~8ms        |

(Replace with your actual Locust numbers before adding to resume.)

## Setup

docker-compose up --build

## API

POST /predict
Body: { "text": "Your input string" }
Response: { "label": "POSITIVE", "score": 0.999, "cached": false, "batch_size": 8 }

GET /health
GET /metrics  (Prometheus)

## Load Test

locust -f tests/locustfile.py --headless -u 100 -r 10 -t 60s --host http://localhost:8000

## Resume Bullet

"Engineered a concurrent ML inference API (FastAPI, asyncio, PyTorch, Redis) with a
hand-rolled dynamic batching queue (50ms timeout window, max batch size 32) and
SHA-256-keyed Redis semantic cache — achieving ~720 req/s sustained throughput,
a 4.8× improvement over naive per-request serving, verified via Locust load testing."
```

---

## 6. Repos to Study (give these URLs to the AI to reference)

These are reference implementations. The AI should **read and understand** them,
not copy-paste from them. The goal is to implement from scratch with understanding.

| Repo | URL | What to learn from it |
|------|-----|----------------------|
| dynamic-batching-asyncio | https://github.com/FrancescoSaverioZuppichini/dynamic-batching-asyncio | The exact asyncio.Queue + asyncio.wait_for batching pattern. Study batcher.py. |
| ML-model-deployment (Keras+Redis+Docker) | https://github.com/mosesmulwa-bebop/ML-model-deployment-using-Keras-FastAPI-Redis-and-Docker | Redis-as-message-queue architecture + Docker Compose multi-service setup. |
| HuggingFace Pipeline Webserver Docs | https://huggingface.co/docs/transformers/pipeline_webserver | Official HF async serving pattern with asyncio.Queue and asyncio.wait_for. The authoritative reference. |
| FastAPI micro-batching serving | https://github.com/rapidrabbit76/FastAPI-Deep-Learning-Model-Micro-Batching-Serving | Full micro-batching flow with TorchScript. Study the architecture, skip the service-streamer parts. |

---

## 7. Repos to Skip Completely

Do NOT give these to the AI agent as references. They will push the implementation
in the wrong direction.

| Repo | Why to skip |
|------|-------------|
| JINO-ROHIT/fastapi_with_celery_redis | Celery adds operational complexity and hides the batching logic you need to show. |
| mosecorg/mosec | A complete serving framework with a Rust backend. Using it means the framework built your server, not you. |
| triton-inference-server/server | NVIDIA enterprise C++ — not relevant to replicate. |
| pytorch/serve (TorchServe) | Java-based management server, too complex, not aligned to this project. |
| peterajhgraham/cortex-engine | BCI-specific with custom Triton kernels. Too advanced; read its README only for observability inspiration. |

---

## 8. What the AI Agent Must NOT Do

- Do NOT use `service-streamer` for batching — implement `batcher.py` from scratch
- Do NOT use `mosec` or any serving framework — this is not a library wrapper project
- Do NOT use `Celery` — wrong architecture for synchronous request batching
- Do NOT use `multiprocessing.Queue` — must use `asyncio.Queue` so the event loop stays non-blocking
- Do NOT skip the Locust load test — the benchmark numbers are required for the resume bullet
- Do NOT skip the README benchmark table — it is what gets cited on the resume

---

## 9. AI Enhancement Prompt (Optional — Run After Build Is Complete)

Once the base project is built and working, paste this to the AI to ask for optional enhancements.
The AI should implement the easy ones and skip anything that would break the existing architecture.

---

**PROMPT TO PASTE:**

```
The ML inference server is built and working. Here are optional enhancements to consider.
For each one, implement it if it is clean and addable in under 1 hour of work.
If an enhancement would require restructuring the core batcher.py or break the existing
docker-compose setup, skip it and explain why.

Enhancements to evaluate:

1. Rate limiting — add slowapi to limit each IP to 60 requests/minute on POST /predict.
   Reject with HTTP 429. This is a production API concern that impresses SWE interviewers.

2. Structured logging — replace print statements and default logging with structlog,
   outputting JSON logs with fields: timestamp, request_id, latency_ms, cached, batch_size.
   JSON logs are standard in production services.

3. Request ID middleware — add a middleware that generates a UUID per request, attaches it
   to the response header as X-Request-ID, and threads it through all log entries.

4. /metrics/summary endpoint — add a GET endpoint that returns a JSON summary of:
   total requests served, cache hit rate %, average batch size, P50/P99 latency.
   Useful for the README demo and shows API design thinking.

5. Graceful overload handling — if asyncio.Queue depth exceeds 500 items, return HTTP 503
   immediately instead of queuing. Add queue_depth to the /health response.

For each enhancement: state whether you implemented it or skipped it, and why.
Do not implement anything not listed above.
```

---

## 10. Final Checklist Before Adding to Resume

- [ ] `docker-compose up --build` starts all three services with no errors
- [ ] `POST /predict` returns correct sentiment label + score
- [ ] Second identical request returns `"cached": true`
- [ ] `GET /metrics` returns Prometheus metrics including custom ones
- [ ] Locust ran for 60s at 100 users — real throughput numbers recorded
- [ ] README benchmark table updated with actual Locust numbers
- [ ] Resume bullet written with actual req/s number from Locust output
- [ ] GitHub repo has a clean README with the architecture diagram

---

*End of spec. Give everything above to your AI agent as a single message.*
