# Lab 01: Environment and first system measurements

## 1. Task and method

Breast Cancer Wisconsin contains 569 samples and 30 numeric features. A stratified 70/30 split with random_state=42 gives 398 training and 171 test samples. The prescribed models are LogisticRegression(max_iter=1000, random_state=42) and RandomForestClassifier(n_estimators=100, random_state=42). Inputs are left unscaled as in the original experiment. Python and NumPy seeds are 42; both estimators also receive random_state=42.

Training timing uses one untimed warm-up, then five fresh-model fits. Model construction and garbage collection are outside the timer. The reported value is their median. Inference uses one prepared sample, one warm-up and exactly 100 timed predictions; its median is reported. Timing includes the fit/predict call and convergence-warning handling, but no RSS sampler or serialization.

Memory is measured separately: one additional fresh-model fit and a separate loop of 100 predictions, each called exactly once. A psutil thread samples main-process RSS with a requested 1 ms interval, including samples before and after the operation. Short spikes can be missed; the OS does not guarantee 1 ms scheduling. RSS includes Python, loaded libraries, data and resident models, rather than model-only allocation. No Torch import is needed for these sklearn experiments. KB and RSS MB use powers of 1024.

## 2. Measured results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Test accuracy | 0.9415 | 0.9357 |
| Training median ms | 627.8220 | 422.6914 |
| Inference median ms | 0.167700 | 8.411300 |
| Model bytes | 1055 | 290889 |
| Model KB | 1.030 | 284.071 |
| Training peak RSS MB | 104.363 | 105.820 |
| Inference peak RSS MB | 104.371 | 105.863 |

Logistic Regression reached the prescribed iteration limit and emitted a convergence warning. Its result is retained and flagged rather than silently increasing max_iter or changing preprocessing. Random Forest did not emit that warning. Timings are local single-session measurements and can vary with CPU/background load. Accuracy differences on 171 examples do not establish general superiority.

The saved models are logisticregression_model.joblib and randomforest_model.joblib. Their serialized sizes are measured directly. training_runs.csv contains five timings per model; inference_runs.csv contains 100 per model. The same saved final models provide the recorded test accuracy.

## 3. Resource budgets and deployment fit

| Target | Available RAM | Latency limit | File-size limit |
|---|---|---|---|
| Cloud | >=1 GB | <=100 ms | <=500 MB |
| Edge | 256–1024 MB | <=50 ms | <=50 MB |
| Mobile | 64–256 MB | <=20 ms | <=10 MB |
| TinyML | <=256 KB | <=10 ms | <=100 KB |

Available RAM is device capacity, not a minimum amount a process must consume. The table below evaluates Cloud at its minimum 1 GB, Edge at its minimum 256 MB, Mobile at its maximum 256 MB, and TinyML at its maximum 256 KB. A pass at 256 MB does not show that the process fits a 64 MB phone. See deployment_fit.csv for the individual checks.

| Model | Target | Latency pass | File pass | RSS pass at capacity | Capacity MB |
|---|---|---|---|---|---:|
| LogisticRegression | Cloud | True | True | True | 1024 |
| LogisticRegression | Edge | True | True | True | 256 |
| LogisticRegression | Mobile | True | True | True | 256 |
| LogisticRegression | TinyML | True | True | False | 0.25 |
| RandomForest | Cloud | True | True | True | 1024 |
| RandomForest | Edge | True | True | True | 256 |
| RandomForest | Mobile | True | True | True | 256 |
| RandomForest | TinyML | True | False | False | 0.25 |

These are preliminary budget comparisons using laptop latency and sampled process RSS, not measurements on Cloud, Edge, Mobile or MCU hardware. A suitably provisioned Cloud/Edge device is a candidate when all checks pass. Mobile needs a capacity within the stated range that exceeds observed RSS and still leaves room for the OS/application. Neither model is a demonstrated TinyML deployment: Python RSS exceeds the budget, and the forest file also exceeds 100 KB. Peak training RSS is included conservatively even though inference-only deployment may not need training.

## 4. Environment and reproduction

results/versions.txt records actual package versions against root requirements. Lab 01 scripts use the local psutil 5.9.8 override in .runtime, leaving the shared environment used by other labs unchanged. The notebook runs measurement scripts in subprocesses, so the override does not replace the notebook kernel's dependencies. Install the local override using requirements-local.txt.

The existing documented PyArrow exception remains: the manual's pyarrow 16.1.0 conflicts with mlflow 2.14.1 (requires pyarrow<16), so root requirements use 15.0.2. Instructor approval of that course-environment exception is external. No dependency versions used by other labs were changed. Package version spellings such as THOP's legacy distribution version can differ from normalized requirement notation.

README.md gives commands. src/experiment.py is the single measurement implementation; experiment.ipynb invokes it and displays saved results. src/report.py rebuilds this report from the CSVs, avoiding stale copied timing values. The saved notebook contains real outputs. results/protocol.json defines counts, split, units and measurement boundaries.
