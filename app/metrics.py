"""Prometheus custom metrics for the inference server.

Exposes four custom metrics beyond what prometheus-fastapi-instrumentator
provides out of the box:
  - inference_cache_hits_total: Counter of requests served from Redis cache
  - inference_cache_misses_total: Counter of requests requiring model inference
  - inference_batch_size: Histogram of batch sizes processed by the batcher
  - inference_latency_seconds: Histogram of end-to-end per-request latency
"""

from prometheus_client import Counter, Histogram

CACHE_HITS = Counter(
    "inference_cache_hits_total",
    "Number of requests served from Redis cache",
)

CACHE_MISSES = Counter(
    "inference_cache_misses_total",
    "Number of requests that required model inference",
)

BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Distribution of batch sizes processed by the batcher",
    buckets=[1, 2, 4, 8, 16, 32],
)

INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "End-to-end latency per request (including cache lookup and inference)",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
