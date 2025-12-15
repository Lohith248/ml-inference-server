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
