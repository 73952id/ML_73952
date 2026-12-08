"""One normalized real test image, shared by every load-test user."""
import json
from pathlib import Path
from locust import HttpUser, between, task

PAYLOAD = json.loads((Path(__file__).resolve().parents[1]/'results/example_request.json').read_text())


class InferenceUser(HttpUser):
    wait_time = between(.01, .05)

    @task
    def predict(self):
        with self.client.post('/predict', json=PAYLOAD, name='/predict', catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f'HTTP {response.status_code}')
            else:
                values = response.json().get('probabilities', [])
                if len(values) != 10 or abs(sum(values)-1) > 1e-5:
                    response.failure('Invalid probability response')
