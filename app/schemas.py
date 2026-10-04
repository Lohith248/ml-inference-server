"""Pydantic request/response models for the inference API."""

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Request body for the /predict endpoint."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Input text for sentiment analysis",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "The service is running great today!"}]
        }
    }


class PredictResponse(BaseModel):
    """Response body from the /predict endpoint."""

    text: str = Field(..., description="The original input text")
    label: str = Field(..., description="Predicted sentiment label (POSITIVE/NEGATIVE)")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    cached: bool = Field(..., description="Whether result was served from Redis cache")
    batch_size: int = Field(
        ..., ge=0, description="Number of requests in the inference batch (0 if cached)"
    )


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    redis_connected: bool
    queue_depth: int


class MetricsSummaryResponse(BaseModel):
    """Response body for the /metrics/summary endpoint."""

    total_requests: int
    cache_hit_rate_percent: float
    average_batch_size: float
    p50_latency_ms: float
    p99_latency_ms: float
