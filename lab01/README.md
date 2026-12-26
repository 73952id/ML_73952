# Lab 01: Environment and first system measurements

The notebook and standalone scripts share one measurement implementation. Training and inference timings are separate from RSS sampling. All generated evidence belongs to lab01/results.

## Run

From the repository root:

```powershell
.\lab01\.venv\Scripts\python.exe -m pip install --target lab01/.runtime -r lab01/requirements-local.txt
.\lab01\.venv\Scripts\python.exe lab01/src/print_versions.py
.\lab01\.venv\Scripts\python.exe lab01/src/experiment.py
.\lab01\.venv\Scripts\python.exe lab01/src/report.py
```

Alternatively run all cells of experiment.ipynb and save. It invokes these scripts in subprocesses and displays the actual results. The local psutil override affects only these scripts; no other laboratory environment is modified. Rerunning regenerates measured results and the report.

## Files

- experiment.ipynb: executed steps, tables, budgets and limitations.
- src/experiment.py: prescribed models and separate timing/RSS measurements.
- src/print_versions.py: prints and saves actual dependency versions.
- src/report.py: regenerates report.md and deployment_fit.csv from measurements.
- report.md: method, measured results, budget interpretation and limitations.
- results/: accuracy, measurement table, raw repetitions, protocol, versions and serialized models.

The manual's incompatible PyArrow/MLflow version requirement remains the documented environment exception; it cannot be resolved by installing both conflicting versions in one environment.
