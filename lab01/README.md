# lab01: Environment and first system measurements

## Files

- `experiment.ipynb`: original notebook, preserved unchanged.
- `src/experiment.py`: standalone Python copy of the notebook experiment.
- `src/print_versions.py`: installed dependency versions compared with root requirements.
- `report.md`: method, recorded results and limitations.
- `results/`: saved measurements and artifacts.

## Run

From the repository root with the course Python environment:

```powershell
.\lab01\.venv\Scripts\python.exe lab01/src/experiment.py
.\lab01\.venv\Scripts\python.exe lab01/src/print_versions.py
```

The experiment writes to `lab01/results` regardless of the working directory. Running it regenerates results and timings. Existing notebook outputs are not changed by the script. The notebook and script use the same numerical method and settings; this structural change does not revise the experiment.
