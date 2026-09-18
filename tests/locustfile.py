"""Locust load test.

BENCH_MODE=miss  -> every request has a unique text (forces model inference; measures batching)
BENCH_MODE=hit   -> 5 fixed texts (after warm-up every request is a Redis cache hit)
BENCH_MODE=mixed -> 50/50 (default)
"""

import os
import random
import uuid

from locust import HttpUser, constant, task

TEXTS = [
    "This product is absolutely amazing and I love it!",
    "Terrible experience, would not recommend to anyone.",
    "The service was okay, nothing special but it worked.",
    "Incredible quality, exceeded all my expectations.",
    "Waste of money, completely disappointed.",
]
MODE = os.getenv("BENCH_MODE", "mixed")


class InferenceUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        text = random.choice(TEXTS)
        if MODE == "miss" or (MODE == "mixed" and random.random() < 0.5):
            text = f"{text} {uuid.uuid4().hex}"
        self.client.post("/predict", json={"text": text}, name=f"/predict[{MODE}]")
