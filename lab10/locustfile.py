import numpy as np
from locust import HttpUser, between, task


class FashionInferenceUser(HttpUser):
    wait_time = between(0.01, 0.05)

    def on_start(self) -> None:
        rng = np.random.default_rng(42)
        self.sample_image = rng.uniform(-0.8, 1.5, size=(28, 28)).astype(np.float32).tolist()

    @task
    def predict(self) -> None:
        self.client.post("/predict", json={"image": self.sample_image}, name="/predict")