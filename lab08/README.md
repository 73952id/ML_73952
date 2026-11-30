# Lab 08: Quantization and export

`quantization.ipynb` contains completed experiments for manual sections 1-5, with saved outputs and plots. It uses the trained models from Lab 07 without changing or retraining them.

## Run

Use the shared course environment from the repository's `requirements.txt`. From the repository root:

```powershell
.\lab01\.venv\Scripts\python.exe lab08/src/run_notebook.py
```

The notebook also runs from the repository root or `lab08/`. It requires the teacher, structured_25 and student_distilled checkpoints under `lab07/results/models/` and the Fashion-MNIST cache. Source hashes are recorded in config.json. CPU inference uses two PyTorch threads and fbgemm on the recorded Intel machine. ONNX Runtime uses CPUExecutionProvider.

## Files

- `src/experiment.py`: explicit tensor quantization, dynamic/static conversion, calibration, ONNX and timing.
- `src/run_notebook.py`: notebook execution and output saving.
- `src/report.py`: report generated from measured results.
- `report.md`: methods, results and platform choices.
- `data_card.md` and `model_card.md`: data provenance, models and limits.

## Results

| File | Contents |
|---|---|
| `manual_errors.csv` | 8/4/2-bit MSE and maximum error, per-tensor versus per-channel |
| `manual_examples.csv` | Worked quantization/reconstruction calculations from real weights |
| `manual_tensors.npz` | Original weights, integer codes, scales and reconstructed tensors |
| `calibration_rows.csv` | The 500 original training row IDs and labels used for calibration |
| `variants.csv` | Accuracy, actual file bytes, latency and backends |
| `latency_repetitions.csv` | Three timing rounds per variant |
| `onnx_validation.csv` | Absolute output errors over all 10,000 test images and extra batch sizes |
| `*_modules.json`, `*_graph.txt` | Converted modules and static FX graph inspection |
| `config.json`, `versions.json` | Settings, source hashes, hardware and backend versions |
| `accuracy_tradeoffs.png` | Accuracy versus latency and file size |
| `models/*.pt` | Reloadable TorchScript models, including quantized operators |
| `models/baseline.onnx` | FP32 ONNX teacher with dynamic batch size |

Four- and two-bit calculations are numerical simulations, not packed low-bit execution. All actual PyTorch quantized variants use INT8 weights. Timing excludes image preparation and loading, and uses the saved/reloaded deployment objects. Rerunning recomputes the quantization experiments and replaces their outputs. Report generation can be run separately with `python -m lab08.src.report` from the repository root.
