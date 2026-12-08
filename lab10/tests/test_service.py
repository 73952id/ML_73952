"""Preprocessing, API, fixed-data accuracy and deliberate CI demonstration."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lab10.src.preprocessing import LOWER, UPPER, normalize_uint8, validate_normalized
from lab10.src.service import MODEL_PATH, app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as instance:
        yield instance


def test_normalization_endpoints_and_dtype():
    raw = np.zeros((28, 28), dtype=np.uint8)
    raw[0, 0] = 255
    normalized = normalize_uint8(raw)
    assert normalized.dtype == np.float32
    assert normalized[0, 0] == pytest.approx(UPPER)
    assert normalized[1, 1] == pytest.approx(LOWER)
    tensor = validate_normalized(normalized)
    assert tensor.shape == (1, 1, 28, 28) and tensor.flags['C_CONTIGUOUS']


@pytest.mark.parametrize('bad', [np.zeros((27,28)), np.full((28,28),-1),
                                np.full((28,28),256), np.full((28,28),.5)])
def test_bad_raw_pixels(bad):
    with pytest.raises(ValueError):
        normalize_uint8(bad)


def test_health(client):
    assert client.get('/health').json() == {'status': 'ok'}


def test_prediction_and_session_reuse(client):
    session = app.state.model
    payload = {'image': np.zeros((28,28)).tolist()}
    for _ in range(2):
        response = client.post('/predict', json=payload)
        assert response.status_code == 200
        values = np.asarray(response.json()['probabilities'])
        assert values.shape == (10,) and np.isfinite(values).all()
        assert (values >= 0).all() and (values <= 1).all()
        assert values.sum() == pytest.approx(1, abs=1e-6)
    assert app.state.model is session


@pytest.mark.parametrize('payload', [
    {}, {'image': []}, {'image': [[0]*28]*27}, {'image': [[0]*27]*28},
    {'image': [[0]*28]*28, 'extra': 1}, {'image': [[3.0]*28]*28},
    {'image': [[-2.0]*28]*28}, {'image': [['zero']*28]*28},
    {'image': [[True]*28]*28}, {'image': [[0]*28, [0]]},
])
def test_invalid_requests_are_clear_400(client, payload):
    response = client.post('/predict', json=payload)
    assert response.status_code == 400
    assert response.json()['detail']


def test_nonfinite_input_returns_400(client):
    values = [[0.0]*28 for _ in range(28)]
    values[0][0] = float('nan')
    response = client.post('/predict', content=json.dumps({'image': values}),
                           headers={'Content-Type':'application/json'})
    assert response.status_code == 400


def test_malformed_json_returns_400(client):
    assert client.post('/predict', content='{broken',
                       headers={'Content-Type':'application/json'}).status_code == 400


def test_accuracy_on_fixed_1000_via_api(client, record_testsuite_property):
    metadata = json.loads((ROOT/'model_config.json').read_text())
    assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == metadata['model_sha256']
    fixture_path = ROOT/'tests/fixtures/fashion_mnist_1000.npz'
    assert hashlib.sha256(fixture_path.read_bytes()).hexdigest() == metadata['fixture_sha256']
    fixture = np.load(fixture_path, allow_pickle=False)
    assert fixture['ids'].tolist() == list(range(1000))
    correct = 0
    for image, label in zip(fixture['images'], fixture['labels']):
        response = client.post('/predict', json={'image': normalize_uint8(image).tolist()})
        assert response.status_code == 200
        correct += int(np.argmax(response.json()['probabilities']) == label)
    accuracy = correct/1000
    record_testsuite_property('regression_accuracy', accuracy)
    record_testsuite_property('regression_threshold', metadata['regression_threshold'])
    print(f'Fixed-1000 accuracy={accuracy:.4f}; required >= {metadata["regression_threshold"]:.4f}')
    assert accuracy >= metadata['regression_threshold']


def test_deliberate_ci_demonstration():
    assert os.environ.get('LAB10_DELIBERATE_FAILURE', 'false').lower() != 'true', \
        'Intentional failure requested for the Lab 10 manual demonstration; normal pushes disable it.'
