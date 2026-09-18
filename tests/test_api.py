import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

os.environ.setdefault("RATE_LIMIT", "off")

from fastapi.testclient import TestClient  # noqa: E402

from app import cache  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture
def client():
    # Context manager runs the lifespan: loads the model, connects Redis, starts the batcher
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_returns_label(client):
    response = client.post("/predict", json={"text": "I love this!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in ["POSITIVE", "NEGATIVE"]
    assert 0.0 <= data["score"] <= 1.0


def test_predict_cache_hit_on_repeat(client):
    text = f"Cache hit test {uuid.uuid4().hex}"
    r1 = client.post("/predict", json={"text": text})
    assert r1.status_code == 200
    if not cache.is_connected():
        pytest.skip("Redis not available")
    r2 = client.post("/predict", json={"text": text})
    assert r2.status_code == 200
    assert r2.json()["cached"] is True


def test_concurrent_requests_are_batched(client):
    texts = [f"Batch test {uuid.uuid4().hex}" for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda t: client.post("/predict", json={"text": t}), texts))
    assert all(r.status_code == 200 for r in responses)
    assert max(r.json()["batch_size"] for r in responses) > 1
