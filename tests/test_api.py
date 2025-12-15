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
