# Lab 10: Deployment and MLOps

Fashion-MNIST FastAPI service, preprocessing/API/accuracy/monitoring tests, actual Locust load tests, GitHub Actions CI, request logging, KS drift demonstration and a local individual-project deployment. The selected artifact is the Lab 08 FP32 ONNX teacher; previous laboratory artifacts are read-only inputs.

![Lab 10 tests](https://github.com/73952id/ML_73952/actions/workflows/lab10.yml/badge.svg?branch=main)

## Local commands

From the repository root in an environment with `lab10/requirements.txt`:

```powershell
.\lab01\.venv\Scripts\python.exe -m uvicorn lab10.src.service:app --host 127.0.0.1 --port 8010
.\lab01\.venv\Scripts\python.exe -m pytest lab10/tests -v -s
```

The API is at `http://127.0.0.1:8010`. GET `/health` returns readiness. POST `/predict` accepts `{"image": [[...], ...]}`: exactly 28 rows of 28 normalized grayscale values. Normalization is `(raw_pixel / 255 - 0.2860) / 0.3530`; permitted float32-equivalent values are approximately -0.810198 to 2.022663. JSON has numbers, not a binary float32 dtype; the service converts valid numbers to contiguous float32. Output is `{"probabilities": [...]}` with ten probabilities in Fashion-MNIST class order. Invalid shape, range, missing fields, strings, booleans and nonfinite values return clear HTTP 400 responses.

An actual request payload is in `results/example_request.json`. To reproduce load testing, stop any manually launched server on port 8010, install `lab10/requirements-load.txt`, then run `python -m lab10.src.load_test`. It starts and stops its own single-worker server. Each target concurrency (1,10,50,100) uses a 20-second Locust run setting and resets stats after spawning; client wait time is 10-50 ms. Client and server share the laptop, so these are local loopback results rather than production capacity claims.

## Tests and CI

The fixed fixture contains official test IDs 0-999, stored as raw uint8 with labels and IDs. Its SHA256 and the selected artifact's SHA256 are recorded in model_config.json. The accuracy threshold was fixed at **0.8737 - 0.02 = 0.8537** before running the regression test. The regression test sends all 1,000 images through the API. No data downloads or model training occur in CI.

`.github/workflows/lab10.yml` installs the small service/test dependency set and runs pytest on **every push**, without path filters. It also supports manual workflow_dispatch. The boolean `deliberate_failure` deliberately fails exactly one pytest assertion when true; default false keeps ordinary pushes testing normally. The test job does not ignore failures. GitHub run evidence is stored in results/ci_runs.json after execution.

## Files

| File | Purpose |
|---|---|
| `deployment.ipynb` | Seven manual sections and executed evidence |
| `model_config.json` | Selected artifact, input transformation, hashes and regression threshold |
| `src/preprocessing.py` | Raw-image normalization and normalized-input validation |
| `src/service.py` | One session per lifespan, /predict and /health |
| `tests/test_service.py` | Unit, API, fixed-1000 accuracy and intentional-failure tests |
| `tests/fixtures/fashion_mnist_1000.npz` | Deterministic regression inputs, labels and source row IDs |
| `src/locustfile.py`, `src/load_test.py` | HTTP workload and controlled concurrency runs |
| `results/load_*_stats.csv`, `load_summary.csv` | Actual Locust measurements |
| `results/pytest.xml` | Local pytest result |
| `results/ci_runs.json` | Direct links to actual passing/failing GitHub runs |

## Monitoring and project milestone

Every request is logged to `logs/requests.jsonl`; unsuccessful requests have null prediction/confidence. Drift compares one mean-brightness feature per image in nonoverlapping windows of 100 predictions with a train-only reference. A two-sided KS p < 0.01 records an alert in `logs/alerts.jsonl`. Run `python -m lab10.src.drift_demo` to send normal and shifted images through the API and refresh `results/drift_checks.csv` and `monitoring_demo.json`. The demonstration appends to existing logs. Tests and load tests use separate temporary log directories.

`retraining_policy.md` defines the three-consecutive-days or >5-percentage-point accuracy-drop trigger and two hidden-debt sources. This is a written policy, not a claim that three days were observed. Mean-brightness drift can miss other distribution changes and can be affected by correlated traffic.

`../project/deployment.md` gives the local musical-project startup and verification commands. `../project/results/project_deployment.json` records actual HTTP verification. The local deployment needs a running process; no public host is claimed. Docker is optional. All seven manual sections are covered.
