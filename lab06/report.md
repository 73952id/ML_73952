# Lab 06: Training pipeline

Mariia Liutenko, 73952

## 1. Configuration, model and MLflow

The model is the prescribed CNN from Lab 03, which had the best test accuracy in that lab. Its source is imported read-only. Full Fashion-MNIST uses 55,000 training, 5,000 validation and 10,000 official test images, seed 42, normalization mean 0.2860/std 0.3530. No quick-run limits apply to these studies. The previous 1,024-image demonstration remains historical evidence only.

`config.yaml` is the canonical configuration object. Study overrides are saved in results/configs before each run. Each training process logs parameters, epoch metrics and artifacts to MLflow, saves a complete checkpoint, and records its run ID. The five-epoch baseline test accuracy is 89.17%. Four CPU threads are used, except each loader worker uses one. Test scores are reported for the prescribed comparisons, not used to select checkpoints or tune schedules.

## 2. One-epoch profiling

| stage | profiler_share_percent | wall_seconds |
| --- | --- | --- |
| data_loading | 9.30561 | 1.42956 |
| forward | 37.5038 | 5.73763 |
| backward | 44.8541 | 6.86536 |
| optimizer_step | 8.33646 | 1.28503 |

These are inclusive CPU times in four named scopes, normalized to their sum, not a whole-machine CPU breakdown. The data-loading scope includes iterator/worker startup. The trace is saved compressed under results/runs/profile and logged to MLflow. Profiling adds overhead, so this run is separate from throughput studies.

## 3. Loader workers

| num_workers | mean_throughput | peak_rss_bytes | data_loading_share |
| --- | --- | --- | --- |
| 0 | 3674.4 | 734715904 | 4.29914 |
| 1 | 2229.33 | 1028452352 | 17.8654 |
| 2 | 2007.17 | 1362128896 | 38.6973 |
| 4 | 2505.73 | 1895350272 | 33.6411 |
| 8 | 2006.63 | 2859020288 | 43.5185 |

The best observed throughput uses 0 workers. The largest profiled scope is backward; forward/backward computation dominates the profile. Input tensors are precomputed in RAM, so this tests indexing, collation, IPC and worker startup rather than disk decoding or augmentation. Extra workers do not remove the main model-compute bottleneck and Windows spawn can add overhead. These are one-epoch observations, not repeated system benchmarks.

## 4. Batch-size study

| batch_size | epochs_completed | mean_throughput | peak_rss_bytes | test_accuracy |
| --- | --- | --- | --- | --- |
| 32 | 5 | 2130.28 | 734887936 | 0.9029 |
| 64 | 5 | 2088.41 | 734593024 | 0.9008 |
| 128 | 5 | 4184.38 | 734617600 | 0.8917 |
| 256 | 5 | 2668.84 | 735363072 | 0.8881 |
| 512 | 5 | 2707.93 | 734556160 | 0.8781 |

Every configuration trains five epochs on the full training split. The highest observed mean throughput is at batch 128; the largest batch is not automatically fastest. Throughput is the arithmetic mean of per-epoch sample rates and includes the training iterator and optimizer, excluding validation, checkpoint serialization and MLflow. Memory is process RSS sampled every 50 ms, plus worker-reported high-water snapshots where applicable. It includes runtime and data, may count shared pages more than once, and can miss brief peaks. Bytes are reported directly; these are not isolated tensor allocations.

## 5. Optimizers and schedules

| optimizer | scheduler | epochs_completed | test_accuracy | train_seconds |
| --- | --- | --- | --- | --- |
| sgd | step | 10 | 0.9138 | 206.72 |
| sgd | cosine | 10 | 0.9143 | 202.156 |
| sgd | plateau | 10 | 0.9057 | 203.255 |
| adam | step | 10 | 0.9011 | 222.495 |
| adam | cosine | 10 | 0.9021 | 231.809 |
| adam | plateau | 10 | 0.8983 | 223.679 |

All six combinations have equal ten-epoch budgets. SGD uses momentum 0.9 and learning rate 0.05; Adam uses 0.001. StepLR has step size 3/gamma 0.5; CosineAnnealingLR spans ten epochs with eta_min 0.00001; ReduceLROnPlateau monitors validation loss, patience 1/factor 0.5. Learning rates and validation histories are recorded per epoch. Equal epochs do not imply equal execution time. Single-seed differences do not establish general superiority.

## 6. Gradient accumulation

Batch 64 with accumulation 4 emulates batch 256. The last partial group is weighted by its actual sample count. Both configurations use the same initialization, shuffled examples, SGD settings and three-epoch budget. The maximum training-loss difference is 0.000358755; maximum validation-accuracy difference is 0.0014; final test-accuracy difference is 0.0012. Checks also compare direct and accumulated gradients for full and short groups. Small floating-point differences are expected. The CNN contains no batch normalization or dropout that would otherwise change microbatch behavior.

## 7. Checkpoint interruption and resume

An independent process stops after epoch 3 and saves an epoch-3 checkpoint; a new process resumes to epoch 5. An uninterrupted five-epoch reference uses the same StepLR settings. Checkpoints include model, optimizer, scheduler, history, MLflow run ID, Python/NumPy/Torch RNG states and DataLoader generator state. Maximum parameter difference: 0; maximum loss/accuracy/LR curve difference: 0. The same MLflow run is continued: True. This is a controlled process interruption, not a simulated power failure during a file write. Wall-clock timings are not expected to match.

## 8. Individual proposal

See project_proposal.md for the local music-genre tool, FMA-small, success metrics, CPU latency <=50 ms, model size <=5 MB, planned INT8 optimization, name and ID. Instructor approval is external and is not claimed here.

## Evidence and reproduction

README.md lists commands. training_pipeline.ipynb contains executed outputs, tables and plots. MLflow run records are in results/mlruns; each saved run also has a portable config, history, metrics and checkpoint outside the tracking store. MLflow file-store metadata can contain machine-specific absolute paths; use those portable files or regenerate runs on a different checkout. Timing/memory values describe this laptop under its current background load. No other laboratory code or results were changed.
