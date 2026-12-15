"""Follow-up whole-laptop battery-energy estimate; not CPU/process energy."""
import csv
import hashlib
import json
import random
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import FashionMNIST

from .models import CNN

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
VARIANTS = ['teacher', 'global_75', 'structured_50', 'student_distilled']
DURATION = 20
ROUNDS = 2
BATCH = 128

# WinRT reports explicitly named milliwatt units, avoiding a guess about the
# relative-capacity flag of the older WMI battery interface.
COLLECTOR = r'''
$ErrorActionPreference = 'Stop'
$battery = [Windows.Devices.Power.Battery, Windows.Devices.Power, ContentType=WindowsRuntime]::AggregateBattery
while ($true) {
    $r = $battery.GetReport()
    [pscustomobject]@{
        epoch_ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        state = $r.Status.ToString()
        rate_mw = $r.ChargeRateInMilliwatts
        capacity_mwh = $r.RemainingCapacityInMilliwattHours
    } | ConvertTo-Json -Compress
    Start-Sleep -Milliseconds 1000
}
'''


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    data = FashionMNIST(str(ROOT.parent / 'data'), train=False, download=False)
    x = (data.data[:BATCH].unsqueeze(1).float() / 255 - .2860) / .3530
    models, hashes = {}, {}
    for name in VARIANTS:
        path = OUT / 'models' / f'{name}.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = CNN(channels=saved['channels'], hidden=saved['hidden'])
        model.load_state_dict(saved['state_dict'])
        models[name] = model.eval()
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    collector = subprocess.Popen([
        'C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe',
        '-NoProfile', '-Command', COLLECTOR,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
       creationflags=subprocess.CREATE_NO_WINDOW)
    samples = []
    phases = []

    def read_sensor():
        for line in collector.stdout:
            samples.append(json.loads(line))

    reader = threading.Thread(target=read_sensor, daemon=True)
    reader.start()

    def check_sensor():
        deadline = time.monotonic() + 10
        while (not samples or time.time() - samples[-1]['epoch_ms'] / 1000 > 3) and time.monotonic() < deadline:
            if collector.poll() is not None:
                raise RuntimeError('Battery reader stopped: ' + collector.stderr.read())
            time.sleep(.2)
        if not samples or time.time() - samples[-1]['epoch_ms'] / 1000 > 3:
            raise RuntimeError('No recent battery sample; energy cannot be integrated.')
        r = samples[-1]
        if r['state'] != 'Discharging' or r['rate_mw'] is None or r['rate_mw'] >= 0:
            raise RuntimeError('Battery must remain discharging; AC/invalid sensor invalidates this run.')

    def idle(name):
        check_sensor()
        start = time.time()
        time.sleep(15)
        end = time.time()
        check_sensor()
        phases.append(dict(variant=name, round=0, start=start, end=end, images=0))
        print(f'{name}: idle reference collected', flush=True)

    try:
        deadline = time.time() + 15
        while len(samples) < 2 and time.time() < deadline:
            time.sleep(.2)
        check_sensor()
        idle('idle_before')
        generator = random.Random(42)
        with torch.inference_mode():
            for round_id in range(1, ROUNDS + 1):
                order = VARIANTS.copy()
                generator.shuffle(order)
                for name in order:
                    check_sensor()
                    model = models[name]
                    warm_until = time.perf_counter() + 3
                    while time.perf_counter() < warm_until:
                        model(x)
                    images = 0
                    start = time.time()
                    until = time.perf_counter() + DURATION
                    while time.perf_counter() < until:
                        model(x)
                        images += BATCH
                    end = time.time()
                    check_sensor()
                    phases.append(dict(variant=name, round=round_id, start=start,
                                       end=end, images=images))
                    print(f'{name}, round {round_id}: {images} images in {end-start:.2f}s', flush=True)
                    # A short no-load interval limits immediate carry-over.
                    time.sleep(3)
        idle('idle_after')
        time.sleep(2)
    finally:
        collector.terminate()
        collector.wait(timeout=10)
        reader.join(timeout=2)
        with (OUT / 'battery_power_samples.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch_ms', 'state', 'rate_mw', 'capacity_mwh'])
            writer.writeheader()
            writer.writerows(samples)
        (OUT / 'battery_phase_boundaries.json').write_text(json.dumps(phases, indent=2), encoding='utf-8')

    timestamps = np.array([s['epoch_ms'] / 1000 for s in samples])
    watts = np.array([-float(s['rate_mw']) / 1000 if s['rate_mw'] is not None else np.nan for s in samples])
    rows = []
    for phase in phases:
        a, b = phase['start'], phase['end']
        relevant = [s for s in samples if a - 2 <= s['epoch_ms'] / 1000 <= b + 2]
        if any(s['state'] != 'Discharging' or s['rate_mw'] is None or s['rate_mw'] >= 0 for s in relevant):
            raise RuntimeError('Invalid/charging battery sample inside a phase; no energy result written.')
        # Interpolation is explicitly approximate; reject gaps over five seconds.
        if a < timestamps[0] or b > timestamps[-1] or np.max(np.diff(timestamps)) > 5:
            raise RuntimeError('Missing sensor coverage; no energy result written.')
        interior = timestamps[(timestamps > a) & (timestamps < b)]
        t = np.concatenate(([a], interior, [b]))
        p = np.interp(t, timestamps, watts)
        joules = float(np.trapz(p, t))
        rows.append({**phase, 'seconds': b - a, 'battery_energy_estimate_j': joules,
                     'average_battery_w': joules / (b-a),
                     'battery_j_per_image': joules / phase['images'] if phase['images'] else None})
    with (OUT / 'battery_energy_runs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'measured_at_utc': datetime.now(timezone.utc).isoformat(),
        'manual_item': 'Lab 7, item 5: data/model/compute/energy comparison',
        'scope': 'whole-laptop battery discharge; not CPU-only or process-isolated energy',
        'source': 'Windows.Devices.Power.Battery.GetReport().ChargeRateInMilliwatts',
        'method': 'Trapezoidal integration of battery-reported discharge watts over elapsed seconds',
        'maximum_observed_sampling_gap_seconds': float(np.max(np.diff(timestamps))),
        'protocol': {'device': 'cpu', 'threads': 2, 'batch_size': BATCH, 'rounds': ROUNDS,
                     'phase_seconds': DURATION, 'warmup_seconds': 3, 'sampling_interval_seconds': 1,
                     'input': 'same first 128 official Fashion-MNIST test images; repeated throughput workload',
                     'order_seed': 42, 'weights_sha256': hashes},
        'limitations': ['Battery telemetry has unknown accuracy, smoothing and update latency.',
                       'Screen, browser, other processes and monitoring overhead are included.',
                       'Two short rounds are exploratory; no causal claim about model-only energy savings.',
                       'No idle-power subtraction: all reported Joules are gross whole-laptop estimates.',
                       'Idle references do not mean all other software on the laptop was stopped.'],
        'idle_reference_w': {r['variant']: r['average_battery_w'] for r in rows if not r['images']},
        'results': [],
    }
    for name in VARIANTS:
        r = [row for row in rows if row['variant'] == name]
        values = [row['battery_j_per_image'] for row in r]
        summary['results'].append(dict(variant=name, median_battery_j_per_image=float(np.median(values)),
                                       min_battery_j_per_image=min(values), max_battery_j_per_image=max(values),
                                       mean_battery_w=float(np.mean([row['average_battery_w'] for row in r]))))
    (OUT / 'battery_energy_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary['results'], indent=2), flush=True)


if __name__ == '__main__':
    main()
