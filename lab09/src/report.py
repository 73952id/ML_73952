"""Build the report from measured artifacts; do not infer missing results."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'


def main():
    latency=json.loads((OUT/'latency.json').read_text())
    cold=pd.read_csv(OUT/'cold_start.csv')
    throughput=pd.read_csv(OUT/'throughput.csv')
    threads=pd.read_csv(OUT/'threads.csv')
    roof=pd.read_csv(OUT/'roofline.csv')
    energy=json.loads((OUT/'energy.json').read_text())
    comparison=json.loads((OUT/'runtime_comparison.json').read_text())
    conditions=json.loads((OUT/'conditions.json').read_text())
    rounds=pd.read_csv(OUT/'runtime_rounds.csv')
    best=throughput.loc[throughput['median'].idxmax()]
    flat=throughput[(throughput.batch>1)&(throughput.adjacent_gain<.05)]
    tail_saturation=[i for i in range(1,len(throughput)) if (throughput.iloc[i:].adjacent_gain<.05).all()]
    plateau=(f'A sustained less-than-5% gain tail begins at batch {int(throughput.iloc[tail_saturation[0]].batch)}.'
             if tail_saturation else 'No sustained plateau was observed through batch 128. The small gain at batch 2 is followed by larger gains, so it is not a lasting saturation point.')
    speed=threads.loc[threads.speedup.idxmax()]
    energy_table='| Run | Duration s | Calls / batches | kWh estimate | Joules estimate | kgCO2e estimate |\n|---|---:|---:|---:|---:|---:|\n'
    for r in energy:
        energy_table+=f"| {r['run']} | {r['duration']:.2f} | {r['calls']} | {r['energy_consumed']:.8f} | {r['energy_consumed']*3.6e6:.2f} | {r['emissions']:.8f} |\n"
    roof_table='| Workload | n / N | Median ms | GFLOP/s | Effective GB/s | Interpretation |\n|---|---:|---:|---:|---:|---|\n'
    for r in roof.to_dict('records'):
        roof_table+=f"| {r['workload']} | {r['n']} | {r['median_ms']:.4f} | {r['gflops']:.2f} | {r['effective_gb_s']:.2f} | {r['classification']} |\n"
    text=f'''# Lab 09: Benchmarking and acceleration concepts

## 1. Protocol and conditions

I wrote protocol.md before collecting measurements. The workload is the Lab 07 Fashion-MNIST teacher CNN on CPU, float32, with fixed normalized inputs and seed 42. Every configuration has 10 warmups and 100 measured calls per round. Three rounds use shuffled configuration order. Warm timing excludes loading, preprocessing and file conversion. The raw per-call times are saved.

Windows reported AC power at the beginning: **{conditions['power_start']['ac_connected']}**. Closing other apps is **{conditions['apps_closed']}**; Background applications and OS activity remain. CPU: {conditions['cpu']}; {conditions['physical_cores']} physical cores and {conditions['logical_cpus']} logical CPUs. These are hybrid cores, so ideal thread scaling is only a comparison line. There is no frequency lock, CPU affinity or thermal control. These limits prevent a claim of perfectly isolated hardware measurements.

## 2. Single-sample latency and cold starts

Across 300 warmed calls: **p50={latency['p50_ms']:.4f} ms, p95={latency['p95_ms']:.4f} ms, p99={latency['p99_ms']:.4f} ms**. Percentiles summarize a distribution rather than one lucky timing.

![Warm latency histogram](results/latency_histogram.png)

Three fresh Python processes measured imports, model loading and the first forward separately. Their median first forward was **{cold.first_forward_ms.median():.4f} ms**, versus warm p50 **{latency['p50_ms']:.4f} ms**. Median import time was {cold.import_ms.median():.2f} ms and model-load time {cold.load_ms.median():.2f} ms. Cold forwards use a zero tensor of the same shape; warm forwards use a real image, so this is not an exactly input-matched cold/warm pair. Both execute the same dense architecture. A fresh process still benefits from OS file caches, so these are process-start observations, not cold-boot storage measurements. First-use setup and imports should not be mixed into steady-state latency.

## 3. Throughput versus batch size

Throughput is batch size / median call time. The best tested batch was **{int(best.batch)}**, at **{best['median']:.1f} samples/s**. {plateau} A small local gain or decline can reflect variation and does not prove a universal saturation point. The shaded plot range shows the three round values.

![Throughput](results/throughput.png)

## 4. CPU thread scaling

The tested counts were {threads.threads.tolist()}. The best batch-one speedup was **{speed.speedup:.3f}x at {int(speed.threads)} threads**. The baseline is one thread. More threads introduce scheduling/synchronization overhead; this small batch-one network may not have enough parallel work to benefit. Logical hardware threads and P/E cores are not interchangeable compute units.

![Thread scaling](results/thread_speedup.png)

## 5. Roofline-style experiment

{roof_table}

GEMM FLOPs = 2*n^3. An optimistic byte lower bound is 3*4*n^2, so intensity is n/6 FLOP/byte. Addition FLOPs=N, minimum bytes=3*4*N and intensity=1/12 FLOP/byte. Inputs and outputs are preallocated. The addition working set is 192 MiB, larger than the processor's 12 MiB last-level cache.

Large GEMMs reuse data and move toward the compute side; small GEMMs can be dominated by kernel setup, cache and threading overhead. Large elementwise addition does very little computation per byte and is a memory-bandwidth candidate. Effective bandwidth is a byte-count estimate, not hardware-measured DRAM traffic. Cache reuse, packing and write allocation are omitted. These are evidence-based candidates, not definitive hardware-counter classifications.

Intel's published i7-1355U export table lists **272 GFLOPS**, page 2, Revision 8. The table does not specify floating-point precision, so I do not label it as a guaranteed FP32 ceiling or compute a misleading percentage of peak. The plot uses an **empirical guide** from the highest measured GEMM rate and large-add bandwidth, not a separately certified hardware roof. This is a roofline-style interpretation, not a calibrated roofline model.

![Roofline-style plot](results/roofline.png)

Sources: [Intel export metrics](https://www.intel.com/content/www/us/en/support/articles/000005755/processors.html), [Intel processor GFLOPS table, page 2](https://cdrdv2-public.intel.com/841556/APP-for-Intel-Core-Processors.pdf), [Intel i7-1355U specifications](https://www.intel.com/content/www/us/en/products/sku/232160/intel-core-i71355u-processor-12m-cache-up-to-5-00-ghz/specifications.html).

## 6. Energy and carbon estimates

I used CodeCarbon OfflineEmissionsTracker, country POL and process tracking. POL is an explicit location assumption based on the local deployment; there is no geolocation request or uploaded measurement. Training is one real full epoch over 55,000 images with Adam, lr=0.001 and batch 512. Initialization and data preparation are outside the tracked interval. This is not an estimate of the original five-epoch Lab 07 run. Inference is a separate warmed batch-one loop lasting at least 30 seconds. Per-run raw CodeCarbon files record the model of CPU/RAM energy and grid factors.

{energy_table}

Joules = kWh * 3,600,000. CodeCarbon reported the same **42.5 W modeled CPU power** for both runs; this is a fixed fallback estimate, not the processor's measured power. It cannot reveal real training-versus-inference power changes. CPU fallback models, RAM heuristics, background activity, sampling granularity and average country carbon intensity do not provide wall-plug energy or time-specific electricity emissions. No physical power meter was used. The result excludes embodied hardware carbon, and the two runs have different amounts of work. Process tracking does not make fallback estimates perfectly process-specific. No unmeasured idle power was subtracted.

## 7. PyTorch versus ONNX Runtime

Same FP32 weights, batch-one input, 10 warmups, 100 calls per round, three shuffled rounds, two intra-op threads and one inter-op thread. ONNX uses CPUExecutionProvider and sequential execution. The maximum absolute logit difference for the checked input was **{comparison['max_logit_error']:.3g}**, below 1e-4; the full Lab 08 ONNX validation also remains available.

The paired per-round PyTorch-minus-ONNX median differences were **{[round(v,5) for v in comparison['paired_differences_ms']]} ms**. Median gap: **{comparison['median_gap_ms']:.5f} ms**. Within-backend round ranges: **{comparison['within_backend_round_range_ms']}**. All three differences had the same sign: **{comparison['all_rounds_same_direction']}**. The median gap exceeded the largest within-backend round range: **{comparison['gap_exceeds_largest_round_range']}**.

![Runtime comparison](results/runtime_comparison.png)

With only three rounds, this is a descriptive local comparison. A consistent large gap is evidence on this computer; an overlapping/noisy gap is inconclusive. The 300 calls are not 300 independent system-level trials, so I do not claim population-level statistical significance. Different runtime optimizations are part of the measured deployment stack.

## Conclusion

Warm latency, cold-start cost, throughput, thread scaling and storage are different measurements. Batching can increase total throughput while increasing the wait for one batch. More CPU threads are not always beneficial for a small workload. GEMM and elementwise addition have very different arithmetic intensities. Runtime and energy claims must retain their measurement boundaries and uncertainty.
'''
    (ROOT/'report.md').write_text(text,encoding='utf-8')
    print('Saved report.md from actual measurements.')


if __name__=='__main__':main()
