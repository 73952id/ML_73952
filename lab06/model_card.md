# Lab 03 CNN training-pipeline model card

**Current scope:** complete full-data studies on 55,000 training, 5,000 validation and 10,000 test images. The old quick demonstration is retained only as historical evidence.

## Architecture and purpose

The CNN was the most accurate prescribed architecture in Lab 03. This lab reuses its architecture: Conv(1,16,3,padding=1), ReLU, MaxPool2; Conv(16,32,3,padding=1), ReLU, MaxPool2; Flatten; Linear(32*7*7,10). It has 20,490 parameters, no BatchNorm and no dropout. Training starts from seeded initialization; Lab 03 did not export trained weights for reuse.

## Studies

Baseline and batch-size studies use Adam lr=0.001 for five epochs. Workers 0,1,2,4,8 are compared over one epoch each. The six optimizer/scheduler combinations each train for ten epochs: SGD lr=0.05/momentum=0.9 or Adam lr=0.001, with StepLR, CosineAnnealingLR or ReduceLROnPlateau. Different starting learning rates are fixed beforehand and are not an exhaustive optimizer tuning comparison.

Gradient accumulation compares SGD over three epochs with batch 256 versus microbatch 64 accumulated four times. Loss is weighted by actual group size, including the final partial group. A separate five-epoch Adam/StepLR reference is compared with interruption after epoch 3 and recovery in a new process.

## Reproducibility and logging

YAML settings include seed, CPU threads, epochs, batches, workers, optimizer, scheduler and checkpoint paths. Checkpoints store model, optimizer, scheduler, epoch, history, Python/NumPy/Torch random states and DataLoader generator state. MLflow logs resolved parameters, epoch metrics, final test metrics and artifacts. The interrupted/resumed phases share a run ID.

## Limits

Accuracy comparisons use a single seeded split and final checkpoints, without confidence intervals. CPU timings depend on current load and include the stated pipeline overheads. Sampled RSS is an estimate including runtime/data; worker RSS can double-count shared pages. The in-memory dataset makes extra workers less useful than they might be for expensive decoding/augmentation. See report.md and saved tables for actual results.

## Recorded full-data results

Five-epoch baseline test accuracy: 89.17%. Exact study results and limitations are in report.md. Full per-run records and MLflow IDs are saved in results/runs; no test-based checkpoint selection is performed.
