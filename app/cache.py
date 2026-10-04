"""Redis async caching layer with SHA-256 key hashing.

Provides a simple get/set interface for caching inference results.
Keys are SHA-256 hashes of input text, prefixed with "predict:" for
namespace isolation. Results are stored as JSON with a configurable TTL.

Uses redis.asyncio (the official async Redis client, successor to aioredis).
"""

import hashlib
import json
import logging
import os

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

_redis: aioredis.Redis | None = None
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))  # Default: 1 hour


async def init_redis(url: str | None = None) -> None:
    """Initialize the Redis connection.

    Args:
        url: Redis connection URL. Defaults to REDIS_URL env var or
             redis://localhost:6379.
    """
    global _redis
    if url is None:
        url = os.getenv("REDIS_URL", "redis://localhost:6379")
    if not url:
        logger.info("REDIS_URL empty — caching disabled")
        return
    try:
        _redis = aioredis.from_url(url, encoding="utf-8", decode_responses=True)
        # Verify connection
        await _redis.ping()
        logger.info("Redis connected at %s (TTL=%ds)", url, CACHE_TTL)
    except Exception as e:
        logger.warning("Redis connection failed: %s — caching disabled", e)
        _redis = None


async def close_redis() -> None:
    """Close the Redis connection gracefully."""
    if _redis:
        await _redis.aclose()
        logger.info("Redis connection closed.")


def is_connected() -> bool:
    """Check if Redis is connected and available."""
    return _redis is not None


def _make_key(text: str) -> str:
    """Generate a cache key from input text using SHA-256.

    Format: "predict:<sha256_hex>"
    This ensures consistent key length regardless of text size and avoids
    issues with special characters in Redis keys.
    """
    return "predict:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


async def get_cached(text: str) -> dict | None:
    """Look up a cached inference result.

    Args:
        text: The original input text.

    Returns:
        Cached result dict with 'label' and 'score' keys, or None on miss.
    """
    if _redis is None:
        return None
    try:
        key = _make_key(text)
        value = await _redis.get(key)
        if value:
            return json.loads(value)
    except Exception as e:
        logger.warning("Redis GET failed: %s", e)
    return None


async def set_cached(text: str, result: dict) -> None:
    """Store an inference result in the cache.

    Args:
        text: The original input text (used to generate the cache key).
        result: Dict with 'label' and 'score' keys from model inference.
    """
    if _redis is None:
        return
    try:
        key = _make_key(text)
        await _redis.set(key, json.dumps(result), ex=CACHE_TTL)
    except Exception as e:
        logger.warning("Redis SET failed: %s", e)
