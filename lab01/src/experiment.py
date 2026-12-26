"""Prescribed Lab 01 models with separate latency and RSS measurements."""
import csv
import gc
import json
import random
import statistics
import threading
import time
import warnings
import sys
from pathlib import Path

LOCAL_RUNTIME = Path(__file__).resolve().parents[1] / '.runtime'
if LOCAL_RUNTIME.exists():
    sys.path.insert(0, str(LOCAL_RUNTIME))

import joblib
import numpy as np
import psutil
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def write_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def fit_once(model, x, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y)
    return any(issubclass(w.category, ConvergenceWarning) for w in caught)


def sample_peak(function):
    """Call exactly once while a separate thread samples main-process RSS."""
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()
    def monitor():
        while not stop.wait(.001):
            peak[0] = max(peak[0], process.memory_info().rss)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        value = function()
        peak[0] = max(peak[0], process.memory_info().rss)
    finally:
        stop.set(); thread.join()
    return peak[0] / 2**20, value


def main():
    random.seed(42); np.random.seed(42)
    OUT.mkdir(parents=True, exist_ok=True)
    x, y = load_breast_cancer(return_X_y=True)
    tx, vx, ty, vy = train_test_split(x, y, test_size=.3, stratify=y, random_state=42)
    factories = {
        'LogisticRegression': lambda: LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': lambda: RandomForestClassifier(n_estimators=100, random_state=42)}
    rows, accuracies, raw_training, raw_inference = [], [], [], []
    for name, factory in factories.items():
        print('Measuring', name, flush=True)
        fit_once(factory(), tx, ty)  # One untimed warm-up fit.
        times = []; warned = False
        for repetition in range(5):
            gc.collect(); model = factory()
            start = time.perf_counter_ns()
            warning = fit_once(model, tx, ty)
            elapsed = (time.perf_counter_ns()-start)/1e6
            times.append(elapsed); warned |= warning
            raw_training.append(dict(model=name, repetition=repetition+1, training_ms=elapsed))
        accuracy = model.score(vx, vy)
        sample = vx[:1]; model.predict(sample)  # One untimed warm-up prediction.
        inference = []
        for repetition in range(100):
            start = time.perf_counter_ns(); model.predict(sample)
            elapsed = (time.perf_counter_ns()-start)/1e6
            inference.append(elapsed)
            raw_inference.append(dict(model=name, repetition=repetition+1, inference_ms=elapsed))
        # RSS sampling and its overhead never enter the latency timings above.
        gc.collect(); memory_model = factory()
        training_peak, memory_warning = sample_peak(lambda: fit_once(memory_model, tx, ty))
        warned |= memory_warning
        def predictions():
            for _ in range(100): model.predict(sample)
        inference_peak, _ = sample_peak(predictions)
        filename = OUT / (name.lower()+'_model.joblib')
        joblib.dump(model, filename)
        rows.append(dict(model=name, training_median_ms=f'{statistics.median(times):.4f}',
                         inference_median_ms=f'{statistics.median(inference):.6f}',
                         model_bytes=filename.stat().st_size, model_kb=f'{filename.stat().st_size/1024:.3f}',
                         training_sampled_peak_rss_mb=f'{training_peak:.3f}',
                         inference_sampled_peak_rss_mb=f'{inference_peak:.3f}', convergence_warning=warned))
        accuracies.append(dict(model=name, test_accuracy=f'{accuracy:.4f}'))
    write_csv('baseline_accuracy.csv', accuracies); write_csv('measurements.csv', rows)
    write_csv('training_runs.csv', raw_training); write_csv('inference_runs.csv', raw_inference)
    protocol = dict(seed=42, train_rows=len(tx), test_rows=len(vx), training_warmups=1,
                    training_repetitions=5, inference_warmups=1, inference_repetitions=100,
                    memory='separate one-fit and 100-prediction calls, psutil RSS sampler thread, requested interval 1 ms',
                    latency_excludes='RSS sampler, model construction, garbage collection, serialization and test evaluation',
                    units='ms, bytes; KB and RSS MB use powers of 1024',
                    warning='RSS includes interpreter, libraries and resident models/data; sampling can miss brief peaks; no hardware isolation')
    (OUT/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    for row in rows: print(row)
    return rows


if __name__ == '__main__':
    main()
