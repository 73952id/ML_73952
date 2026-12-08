# Lab 09: Benchmarking and acceleration concepts

`benchmarking.ipynb` follows the seven manual sections and displays recorded measurements and plots. `protocol.md` was written before collection. All new code and outputs are under lab09; earlier labs supply read-only model/data inputs.

## Run

Connect AC power and close unnecessary apps. From the repository root, using the existing course environment:

```powershell
.\lab01\.venv\Scripts\python.exe -m lab09.src.benchmark --apps-closed
.\lab01\.venv\Scripts\python.exe -m lab09.src.report
.\lab01\.venv\Scripts\python.exe lab09/src/run_notebook.py
```

The benchmark checks Windows AC status before timing. `--stage inference`, `cold`, `roofline`, `energy` or `runtimes` repeats an individual section; reruns replace that section's files. Keep old results separately for comparisons. The full command executes all measurements, including a real one-epoch 55,000-image training run and 30-second inference energy run. The notebook reads results and does not silently repeat training.

Dependencies are the pinned root requirements plus the existing torchvision dataset cache. Required input artifacts are `lab07/results/models/teacher.pt` and `lab08/results/models/baseline.onnx`. CodeCarbon 2.4.2 needs `pkg_resources`; the isolated ignored `.runtime` contains setuptools 80.9.0. In a fresh checkout install it with `python -m pip install --target lab09/.runtime setuptools==80.9.0 --no-deps`. Other laboratory environments are not modified.

## Files and results

| File | Meaning |
|---|---|
| `protocol.md` | Measurement boundaries, controls and statistics planned before measurement |
| `src/benchmark.py` | Latency, batches, threads, roofline, CodeCarbon and runtime experiments |
| `src/report.py` | Report from measured outputs |
| `src/run_notebook.py` | Execute the result-inspection notebook and embed outputs |
| `results/config.json`, `conditions.json` | Seeds, repetitions, hashes, environment and power state |
| `results/inference_raw.csv` | Every timed call for batch/thread scaling |
| `results/latency.json`, `cold_start.csv` | Warm percentiles and three fresh-process observations |
| `results/throughput.csv`, `threads.csv` | Scaling summaries |
| `results/roofline.csv`, `*_raw.csv` | Arithmetic-intensity evidence and kernel measurements |
| `results/energy.json`, `codecarbon_*.csv` | Estimated kWh, emissions and estimator metadata |
| `results/runtime_raw.csv`, `runtime_rounds.csv` | Runtime call timings and paired round medians |
| `results/runtime_comparison.json` | Output agreement, observed gap and variation |
| `results/*.png` | Percentile distribution, scaling and comparison plots |

The Intel export table's 272 GFLOPS entry has unspecified precision. It is cited as published, not relabeled as an FP32 ceiling. Roofline classification uses an explicitly empirical guide. CodeCarbon estimates are not wall-plug measurements. App closure is operator-reported rather than programmatically verified; hybrid cores and missing clock/thermal controls remain limitations. Use --apps-closed only after actually closing unnecessary applications.
