# Lab 06: Training pipeline

The full experiment uses the best-accuracy architecture from Lab 03 (CNN), 55,000 training, 5,000 validation and 10,000 test Fashion-MNIST images. All eight manual sections are represented in training_pipeline.ipynb and report.md. Previous labs are read-only inputs.

## Reproduce

Use the course environment. MLflow 2.14.1 requires the local compatibility dependency in requirements.txt; notebook execution also requires jupyter_client and ipykernel in the selected Python environment.

```powershell
.\lab01\.venv\Scripts\python.exe -m pip install --target lab06/.runtime -r lab06/requirements.txt
.\lab01\.venv\Scripts\python.exe lab06/src/run_studies.py
.\lab01\.venv\Scripts\python.exe -m lab06.src.report
.\lab01\.venv\Scripts\python.exe lab06/src/run_notebook.py
```

The full studies take time. Completed runs with matching saved configurations are reused. The dataset must already exist in the root data/FashionMNIST cache; the code does not modify another lab or download replacement data. To execute one run:

```powershell
.\lab01\.venv\Scripts\python.exe lab06/src/train.py --config lab06/config.yaml
```

config.yaml is the canonical configuration. full_config.yaml retains a matching full-data reference. The study runner saves derived YAML configurations in results/configs before launching training. The notebook reads saved evidence rather than retraining when opened.

## Evidence

- results/runs/: per-run configuration, history, complete checkpoint, metrics and MLflow run ID.
- results/mlruns/: actual local MLflow parameters, metrics, tags and artifact copies.
- results/profile_breakdown.csv and profile_breakdown.png: one full profiled epoch.
- results/workers.csv and workers.png: workers 0, 1, 2, 4, 8.
- results/batch_sizes.csv and batch_sizes.png: batches 32, 64, 128, 256, 512, five epochs each.
- results/optimizers_schedulers.csv and schedulers.png: SGD+momentum and Adam with StepLR, CosineAnnealingLR and ReduceLROnPlateau, ten epochs each.
- results/accumulation*: direct batch 256 versus batch 64 accumulated four times, including a partial-group gradient check.
- results/resume*: interruption after epoch 3, independent-process resume to epoch 5, uninterrupted-reference comparison.
- project_proposal.md: one-page proposal content, Mariia Liutenko / 73952, metrics, deployment limits and planned optimization. Instructor approval is external.

MLflow metadata contains local absolute file-store paths. Portable copies of all run evidence are retained in results/runs, and new checkouts can regenerate the tracking store. The old quick_demo folder is historical evidence, not the basis for the full-study tables.

Memory uses sampled main RSS and worker-reported high-water snapshots; shared pages may be counted multiple times, brief peaks may be missed, and interpreter/data overhead is included. Throughput includes iterator startup and the training loop, excluding validation, checkpointing and MLflow. Profiling adds overhead. No frequency lock or isolated system-load claim is made.
