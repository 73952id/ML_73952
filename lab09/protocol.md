# Benchmark protocol - written before measurement

## Workload and boundary

Fashion-MNIST FP32 CNN from Lab 07, teacher checkpoint (1,018,858 parameters), CPU inference. Input is a contiguous normalized float32 tensor. Single-sample input shape: 1 x 1 x 28 x 28. Model loading, image decoding, tensor creation and normalization are outside warm latency measurements. Model is in eval mode and gradients are disabled. Reuse exactly the same weights and inputs for PyTorch and ONNX Runtime. Validate logits before comparing performance.

## Conditions and reproducibility

Seed 42; fixed input IDs from the official test set; main inference uses two intra-op threads and one inter-op thread. ONNX uses CPUExecutionProvider, sequential execution, two intra-op threads and one inter-op thread. Record package versions, logical CPU count, source/model hashes, power state, timestamps and competing process activity. User should close unnecessary apps and connect AC power; do not close their applications automatically. Refuse formal measurements if Windows reports battery operation. Record app closure as unconfirmed unless the user explicitly confirms it. Keep remaining activity and missing thermal/frequency/affinity controls as limitations. Do not equate logical threads with homogeneous physical cores on this hybrid CPU.

## Samples and statistical units

Warm-up: 10 calls; measured repetitions: 100 per configuration per round. Three independent timing rounds, each with a seeded shuffled configuration order. Save every call duration with perf_counter_ns, not just averages. Report p50/p95/p99 over all 300 calls for the single-sample case and per-round summaries. Three separate fresh Python subprocesses record import, model-load and first-forward times. A fresh process is not a guaranteed cold disk-cache boot.

## Scaling

Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128. Throughput = batch size divided by median call seconds, in samples/s. Compare adjacent gains and the best measured configuration; a less-than-5% adjacent gain is only an operational saturation indicator, not proof of a universal limit. CPU threads: unique values from 1, 2, 4, 8, os.cpu_count(). Keep batch one for the primary thread experiment, report speedup relative to one thread and compare against ideal speedup equal to thread count.

## Roofline-style experiment

Time preallocated FP32 matrix multiplication C=A@B for n=128,256,512,1024,2048: FLOPs=2*n^3, optimistic minimum bytes=3*4*n^2 and arithmetic intensity=n/6 FLOP/byte. Time preallocated FP32 elementwise addition of two vectors into an output: N=2^24, minimum traffic=3*4*N and arithmetic intensity=1/12 FLOP/byte. The 192 MiB aggregate vector working set exceeds the CPU's 12 MiB last-level cache. Use 10 warmups and 100 repetitions; no allocation or input generation inside timed calls. Report effective bandwidth, not measured DRAM-bus traffic. Allocation first-touch and correctness checks occur before timing.

Look up the processor's published peak. Intel's export-metrics table lists i7-1355U at 272 GFLOPS but does not state floating-point precision; retain this as a published reference, not a certified FP32 ceiling. Use the best observed GEMM rate and measured large-vector-add bandwidth for an explicitly empirical roofline guide. Small GEMMs may be overhead/cache limited. Classifications are roofline-style interpretations, not hardware-counter proof; byte counts omit extra traffic, caches, packing and write allocation.

## Energy and carbon

Use offline CodeCarbon with country POL (assumed from local Warsaw deployment), process tracking and one-second power sampling, no upload. One actual one-epoch training run of the same CNN on all 55,000 Lab 07 training images, Adam lr=.001, batch 512. Initialization/data preparation outside tracked interval; the tracked training interval excludes validation. One separate warmed batch-one inference run of at least 30 seconds; report exact call count. Record kWh, Joules=kWh*3.6e6, kgCO2e, duration and estimator backend assumptions. TDP/RAM heuristics and average grid factors are estimates, not direct wall-plug measurements. No subtraction of unmeasured idle power or extrapolation from a small subset to a full run.

## Runtime comparison

Interleave PyTorch eager FP32 and ONNX Runtime FP32 with identical batch-one input, thread limits, 10 warmups, 100 repetitions and three rounds. Report absolute-output agreement, per-round medians, pooled percentiles and paired median differences. A paired difference interval spanning zero is inconclusive. With only three rounds even a consistent result is local evidence, not population-level statistical significance. Plot the round-to-round variation and explicitly state whether the observed gap exceeds it.

## Checklist (Chapter 12.4 concepts)

Workload/model/data; correctness; software/runtime; hardware; precision; measurement boundary; warmup; repetitions; batch/concurrency/threads; input preprocessing; summary statistics and raw samples; power/background activity; energy assumptions; reproducible artifacts; limitations. The chapter text is not reproduced here.
