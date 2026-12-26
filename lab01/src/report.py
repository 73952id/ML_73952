"""Generate the report and deployment-fit table from Lab 01 measurements."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'


def main():
    with (OUT/'measurements.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    with (OUT/'baseline_accuracy.csv').open() as stream:
        accuracies = {r['model']:r['test_accuracy'] for r in csv.DictReader(stream)}
    lr, rf = rows
    lines = ['| Metric | Logistic Regression | Random Forest |', '|---|---:|---:|',
             f"| Test accuracy | {accuracies[lr['model']]} | {accuracies[rf['model']]} |"]
    for label, key in [('Training median ms','training_median_ms'),('Inference median ms','inference_median_ms'),
                       ('Model bytes','model_bytes'),('Model KB','model_kb'),
                       ('Training peak RSS MB','training_sampled_peak_rss_mb'),('Inference peak RSS MB','inference_sampled_peak_rss_mb')]:
        lines.append(f"| {label} | {lr[key]} | {rf[key]} |")
    budgets = [('Cloud',1024,100,500*2**20),('Edge',256,50,50*2**20),
               ('Mobile',64,20,10*2**20),('TinyML',.25,10,100*1024)]
    fits=[]
    for row in rows:
        memory=max(float(row['training_sampled_peak_rss_mb']),float(row['inference_sampled_peak_rss_mb']))
        for target,lower,latency,size in budgets:
            capacity=256 if target=='Mobile' else lower
            fits.append(dict(model=row['model'],target=target,
                             latency_pass=float(row['inference_median_ms'])<=latency,
                             model_size_pass=int(row['model_bytes'])<=size,
                             memory_pass_at_stated_capacity=memory<=capacity,
                             capacity_tested_mb=capacity,
                             all_measured_budgets_pass=(float(row['inference_median_ms'])<=latency and int(row['model_bytes'])<=size and memory<=capacity)))
    with (OUT/'deployment_fit.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fits[0].keys());writer.writeheader();writer.writerows(fits)
    fit_table=['| Model | Target | Latency pass | File pass | RSS pass at capacity | Capacity MB |', '|---|---|---|---|---|---:|']
    for r in fits:
        fit_table.append(f"| {r['model']} | {r['target']} | {r['latency_pass']} | {r['model_size_pass']} | {r['memory_pass_at_stated_capacity']} | {r['capacity_tested_mb']} |")
    text='''# Lab 01: Environment and first system measurements

## 1. Task and method

Breast Cancer Wisconsin contains 569 samples and 30 numeric features. A stratified 70/30 split with random_state=42 gives 398 training and 171 test samples. The prescribed models are LogisticRegression(max_iter=1000, random_state=42) and RandomForestClassifier(n_estimators=100, random_state=42). Inputs are left unscaled as in the original experiment. Python and NumPy seeds are 42; both estimators also receive random_state=42.

Training timing uses one untimed warm-up, then five fresh-model fits. Model construction and garbage collection are outside the timer. The reported value is their median. Inference uses one prepared sample, one warm-up and exactly 100 timed predictions; its median is reported. Timing includes the fit/predict call and convergence-warning handling, but no RSS sampler or serialization.

Memory is measured separately: one additional fresh-model fit and a separate loop of 100 predictions, each called exactly once. A psutil thread samples main-process RSS with a requested 1 ms interval, including samples before and after the operation. Short spikes can be missed; the OS does not guarantee 1 ms scheduling. RSS includes Python, loaded libraries, data and resident models, rather than model-only allocation. No Torch import is needed for these sklearn experiments. KB and RSS MB use powers of 1024.

## 2. Measured results

'''+ '\n'.join(lines)+'''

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

'''+ '\n'.join(fit_table)+'''

These are preliminary budget comparisons using laptop latency and sampled process RSS, not measurements on Cloud, Edge, Mobile or MCU hardware. A suitably provisioned Cloud/Edge device is a candidate when all checks pass. Mobile needs a capacity within the stated range that exceeds observed RSS and still leaves room for the OS/application. Neither model is a demonstrated TinyML deployment: Python RSS exceeds the budget, and the forest file also exceeds 100 KB. Peak training RSS is included conservatively even though inference-only deployment may not need training.

## 4. Environment and reproduction

results/versions.txt records actual package versions against root requirements. Lab 01 scripts use the local psutil 5.9.8 override in .runtime, leaving the shared environment used by other labs unchanged. The notebook runs measurement scripts in subprocesses, so the override does not replace the notebook kernel's dependencies. Install the local override using requirements-local.txt.

The existing documented PyArrow exception remains: the manual's pyarrow 16.1.0 conflicts with mlflow 2.14.1 (requires pyarrow<16), so root requirements use 15.0.2. Instructor approval of that course-environment exception is external. No dependency versions used by other labs were changed. Package version spellings such as THOP's legacy distribution version can differ from normalized requirement notation.

README.md gives commands. src/experiment.py is the single measurement implementation; experiment.ipynb invokes it and displays saved results. src/report.py rebuilds this report from the CSVs, avoiding stale copied timing values. The saved notebook contains real outputs. results/protocol.json defines counts, split, units and measurement boundaries.
'''
    (ROOT/'report.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
