"""Send normal and shifted images through the instrumented real API."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from .preprocessing import UPPER, normalize_uint8
from .service import app

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT/'logs'
    os.environ['LAB10_LOG_DIR'] = str(directory)
    directory.mkdir(exist_ok=True)
    logfile = directory/'requests.jsonl'
    before = len(logfile.read_text().splitlines()) if logfile.exists() else 0
    fixture = np.load(ROOT/'tests/fixtures/fashion_mnist_1000.npz', allow_pickle=False)
    examples = fixture['images'][:100]
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        assert client.post('/predict', json={'image': [[0]]}).status_code == 400
        for shifted in [False, True]:
            for image in examples:
                normalized = normalize_uint8(image)
                if shifted:
                    normalized = np.minimum(normalized + np.float32(.5), np.float32(UPPER))
                response = client.post('/predict', json={'image': normalized.tolist()})
                assert response.status_code == 200
    records = [json.loads(line) for line in logfile.read_text().splitlines()][before:]
    assert len(records) == 202
    checks = [row['drift'] for row in records if row['drift'] is not None]
    assert len(checks) == 2
    assert not checks[0]['alert'], 'Normal held-out window unexpectedly raised an alert; inspect rather than hide it.'
    assert checks[1]['alert'] and checks[1]['p_value'] < .01
    for event, scenario in zip(checks, ['normal test images', 'same images shifted +0.5 and clipped']):
        event['scenario'] = scenario
    pd.DataFrame(checks).to_csv(ROOT/'results/drift_checks.csv', index=False)
    summary = {'logged_requests_this_run': len(records), 'health_requests': 1, 'invalid_requests': 1,
               'valid_predictions': 200, 'normal_window_p': checks[0]['p_value'],
               'shifted_window_p': checks[1]['p_value'], 'shifted_alert': checks[1]['alert'],
               'log_file': 'logs/requests.jsonl', 'alert_file': 'logs/alerts.jsonl',
               'reference_file': 'results/training_reference.npz', 'shift': .5,
               'note': 'One real simulated window, not three days of observed production drift.'}
    (ROOT/'results/monitoring_demo.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
