import json
from pathlib import Path
import os

import numpy as np
from fastapi.testclient import TestClient

from lab10.src.monitoring import RequestMonitor
from lab10.src.service import app


def test_ks_normal_window_and_shift_alert(tmp_path):
    reference = np.linspace(-.5, .5, 1000)
    monitor = RequestMonitor(tmp_path, reference, window_size=100)
    normal = None
    for value in np.linspace(-.5, .5, 100):
        normal = monitor.observe(value)
    assert normal is not None and not normal['alert']
    shifted = None
    for value in np.linspace(.5, 1.5, 100):
        shifted = monitor.observe(value)
    assert shifted['alert'] and shifted['p_value'] < .01
    events = [json.loads(line) for line in (tmp_path/'alerts.jsonl').read_text().splitlines()]
    assert len(events) == 1 and events[0]['window_end_request'] == 200


def test_health_prediction_and_invalid_requests_logged():
    with TestClient(app) as client:
        client.get('/health')
        client.post('/predict', json={'image': np.zeros((28,28)).tolist()})
        client.post('/predict', json={'image': [[0]]})
    rows = [json.loads(line) for line in (Path(os.environ['LAB10_LOG_DIR'])/'requests.jsonl').read_text().splitlines()][-3:]
    assert [row['status'] for row in rows] == [200, 200, 400]
    for row in rows:
        assert {'time','input_hash','prediction','confidence','latency_ms'} <= row.keys()
        assert len(row['input_hash']) == 64 and row['latency_ms'] >= 0
    assert rows[0]['prediction'] is None and rows[2]['prediction'] is None
    assert isinstance(rows[1]['prediction'], int) and 0 <= rows[1]['confidence'] <= 1
