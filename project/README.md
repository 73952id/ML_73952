# A Local Tool for Organizing Music by Genre

Mariia Liutenko Â· 73952

This prototype suggests a genre for local music files. Confident suggestions become tags in an exported CSV. Uncertain suggestions wait for a person to choose the final tag. Audio is processed on this computer.

## Start

From the repository root in PowerShell:

```powershell
.\project\start.ps1
```

Open <http://127.0.0.1:8765>. Select one or more MP3, WAV, FLAC or OGG files, click **Suggest genres**, review uncertain suggestions, and save the CSV. The original audio files are unchanged. Stop the server with Ctrl+C.

The launcher uses `project/.venv` if present, otherwise the repository's existing `lab01/.venv`. It does not change the laboratory environment. This checkout has the additional audio reader installed in the ignored `project/.runtime` folder.

For a fresh installation:

```powershell
python -m venv project/.venv
.\project\.venv\Scripts\python.exe -m pip install -r project/requirements.txt
.\project\start.ps1
```

## Full-data version

The full experiment finished successfully in [GitHub Actions](https://github.com/73952id/ML_73952/actions/runs/49411706551). The local app now loads its INT8 model. See model_card.md, data_card.md and cloud_training.md.

7,994 clips were usable; six decode failures are recorded. Test accuracy is 48%, macro-F1 0.4694. Automatic tags have 72.68% accuracy at 24.25% coverage: the proposed quality/coverage target is not yet met. The model is 205 KB and local warm forward p95 is 4.85 ms, excluding preprocessing.

`results/comparison.csv` compares FP32 and INT8 on the runner; `results/local_latency.json` measures this laptop. `results/pilot` preserves the old experiment. `baseline.ipynb` displays the completed experiment and saved evidence. Full raw audio stays off the laptop; eight validation spectrograms are saved for local speed checks.
