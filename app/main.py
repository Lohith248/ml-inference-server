import asyncio
import collections
import os
import statistics
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app import model as ml_model
from app.batcher import batching_worker, enqueue, get_queue_depth
from app.cache import close_redis, get_cached, init_redis, is_connected, set_cached
from app.metrics import BATCH_SIZE, CACHE_HITS, CACHE_MISSES, INFERENCE_LATENCY
from app.schemas import (
    HealthResponse,
    MetricsSummaryResponse,
    PredictRequest,
    PredictResponse,
)

# Setup structured logging (JSON format for production)
structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ],
)
logger = structlog.get_logger(__name__)

# Setup rate limiting (default 60/minute per IP, env RATE_LIMIT, "off" disables)
RATE_LIMIT = os.getenv("RATE_LIMIT", "60/minute")
limiter = Limiter(key_func=get_remote_address, enabled=RATE_LIMIT != "off")

# Small rolling window to calculate approximate P50/P99 latency in-memory
_recent_latencies = collections.deque(maxlen=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up ML Inference Server")
    ml_model.load_model()
    await init_redis()
    asyncio.create_task(batching_worker())
    yield
    # Shutdown
    logger.info("Shutting down ML Inference Server")
    await close_redis()


app = FastAPI(
    title="ML Inference Server",
    description="Concurrent ML inference with dynamic batching and Redis caching",
    version="1.0.0",
    lifespan=lifespan,
)

# Attach rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Setup Prometheus instrumentation
Instrumentator().instrument(app).expose(app)


@app.middleware("http")
async def add_request_id_middleware(request: Request, call_next):
    """Generates a UUID per request and attaches it to logs and response headers."""
    request_id = str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=ml_model.is_loaded(),
        redis_connected=is_connected(),
        queue_depth=get_queue_depth(),
    )


@app.get("/metrics/summary", response_model=MetricsSummaryResponse)
async def metrics_summary():
    """Returns a JSON summary of key metrics for easy viewing."""
    hits = CACHE_HITS._value.get()
    misses = CACHE_MISSES._value.get()
    total = hits + misses
    hit_rate = (hits / total * 100.0) if total > 0 else 0.0

    batch_sum = BATCH_SIZE._sum.get()
    batch_count = BATCH_SIZE._count.get()
    avg_batch = batch_sum / batch_count if batch_count > 0 else 0.0

    # Calculate P50 and P99 from recent rolling window
    latencies = list(_recent_latencies)
    if len(latencies) >= 2:
        quantiles = statistics.quantiles(latencies, n=100)
        p50 = quantiles[49]  # 50th percentile
        p99 = quantiles[98]  # 99th percentile
    elif len(latencies) == 1:
        p50 = p99 = latencies[0]
    else:
        p50 = p99 = 0.0

    return MetricsSummaryResponse(
        total_requests=total,
        cache_hit_rate_percent=hit_rate,
        average_batch_size=avg_batch,
        p50_latency_ms=p50,
        p99_latency_ms=p99,
    )


@app.post("/predict", response_model=PredictResponse)
@limiter.limit(RATE_LIMIT if RATE_LIMIT != "off" else "1000000/minute")
async def predict(request: Request, body: PredictRequest):
    start = time.perf_counter()
    text = body.text

    # 1. Check cache first
    cached = await get_cached(text)
    if cached:
        CACHE_HITS.inc()
        latency_s = time.perf_counter() - start
        INFERENCE_LATENCY.observe(latency_s)
        _recent_latencies.append(latency_s * 1000)
        
        logger.info(
            "predict_success",
            latency_ms=round(latency_s * 1000, 2),
            cached=True,
            batch_size=0,
        )
        return PredictResponse(
            text=text,
            label=cached["label"],
            score=cached["score"],
            cached=True,
            batch_size=0,
        )

    # 2. Cache miss — enqueue for batched inference
    CACHE_MISSES.inc()
    try:
        # Enqueue will raise RuntimeError if queue is full (overload)
        outcome = await asyncio.wait_for(enqueue(text), timeout=10.0)
    except asyncio.TimeoutError:
        logger.error("Inference timeout — server overloaded")
        raise HTTPException(status_code=503, detail="Inference timeout — server overloaded")
    except RuntimeError as e:
        logger.error("Server overloaded", error=str(e))
        raise HTTPException(status_code=503, detail=str(e))

    result = outcome["result"]
    batch_sz = outcome["batch_size"]
    
    # 3. Record metrics
    BATCH_SIZE.observe(batch_sz)
    latency_s = time.perf_counter() - start
    INFERENCE_LATENCY.observe(latency_s)
    _recent_latencies.append(latency_s * 1000)

    logger.info(
        "predict_success",
        latency_ms=round(latency_s * 1000, 2),
        cached=False,
        batch_size=batch_sz,
    )

    # 4. Store in cache for future requests
    await set_cached(text, {"label": result["label"], "score": result["score"]})

    return PredictResponse(
        text=text,
        label=result["label"],
        score=result["score"],
        cached=False,
        batch_size=batch_sz,
    )
