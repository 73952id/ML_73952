# A Local Tool for Organizing Music by Genre

Mariia Liutenko, 73952

The local tool suggests one of eight genres. It exports confirmed tags to CSV and leaves uncertain predictions for a person to review. Original audio files are unchanged.

## Current model: three segments, INT8

The app loads `results/multisegment/int8.pt`. It analyzes three five-second segments and averages their eight-class probability vectors. The model, aggregation and threshold were selected on validation.

| Current test metric | Result |
|---|---:|
| Accuracy | 50.875% |
| Macro-F1 | 0.4953 |
| Automatic-tag accuracy | 75.32% |
| Automatic-tag coverage | 29.375% |
| Model size | 204,584 bytes |
| Local prediction p95, three ready spectrograms | 25.30 ms |

The 80% accepted-accuracy / 50% coverage target is **not met**. The official test has been inspected in earlier experiments; this is not a fresh holdout. Prediction timing excludes audio loading and spectrogram preparation.

## Show the project

Open [baseline.ipynb](baseline.ipynb): current test results, validation choices, current training curve, local latency and an actual genre-tag example come first. The last section is explicitly historical.

Start the local app from the repository root:

```powershell
.\project\start.ps1
```

Open http://127.0.0.1:8765 and select local files. Stop with Ctrl+C. For a terminal example:

```powershell
.\lab01\.venv\Scripts\python.exe -m project.src.predict project/data/audio/013706.mp3
```

Fresh installation: create `project/.venv`, install `project/requirements.txt`, then use start.ps1. The launcher otherwise uses the existing course environment. The ignored `.runtime` folder holds local compatibility dependencies in this checkout.

## Where each experiment lives

| Experiment | Status | Evidence |
|---|---|---|
| Three segments, full data | **Current app model** | [results/multisegment](results/multisegment/README.md) |
| One center segment, full data | Historical | [results/single_segment](results/single_segment/README.md) |
| 560-track pilot | Historical; different test sample size | [results/pilot](results/pilot/README.md) |
| Corruption audit and optional RMS mode | Separate limited local audit | [hardening.md](hardening.md) |

The results root holds current app configuration and current-result aliases, plus shared track manifests and download metadata. [results/README.md](results/README.md) explains every root file. Historical histories, timing tables and FP32/INT8 comparisons stay inside their experiment folders.

See [model_card.md](model_card.md), [data_card.md](data_card.md), [deployment.md](deployment.md) and [cloud_training.md](cloud_training.md). The optional `--hardening` mode requires human review and is not included in the current full-test metrics above.
