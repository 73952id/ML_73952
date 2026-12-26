# Reproduce the separate training experiments

Both workflows are manual GitHub Actions launches on standard Ubuntu CPU runners, using two PyTorch threads. They are defined in the repository-required .github/workflows directory. Raw audio and full feature caches stay off the local checkout. Training and validation decisions precede test evaluation; previously inspected test results are not a fresh holdout.

## Current: three-segment experiment

Workflow: **Music project multi-segment experiment**. Code: src/multisegment.py. Original successful run: https://github.com/73952id/ML_73952/actions/runs/49511019553 . It trains on randomly chosen fragments, compares center versus mean3 and FP32 versus INT8 on validation, then evaluates the selected variant on test. Evidence is in results/multisegment. The deployed model was installed from this experiment.

Workflow output artifact: music-multisegment-results (configured retention 30 days). Import future results into their experiment folder and review them before changing the app configuration; a green run does not automatically replace the local model. The selected model, measured results and source are committed; temporary Actions artifacts are not the only copy.

## Historical: full-data center-only experiment

Workflow: **Full music project training**. Original successful run: https://github.com/73952id/ML_73952/actions/runs/49411706551 . Code: src/download.py, src/cache.py and src/full_train.py. Cache metadata and training output now go to results/single_segment so rerunning this historical pipeline cannot overwrite the current app metrics/configuration. Shared requested-track metadata remains at the results root.

Artifact: music-project-results, retention configured at 30 days; optional checkpoint retention seven days. The stored single-segment full_complete.json prevents accidental repeated evaluation in the same experiment directory. A deliberate fresh experiment needs a separate result directory. Original archived artifact paths may reflect their layout at collection time; historical files are not current app configuration.

Runner latency is distinct from laptop latency. Archived single-segment latency_inputs.npz contains validation-only features for local measurements; its timing results apply to the historical center-only model. Current local measurements are specifically in results/multisegment/local_latency.json. Neither excludes the need to measure audio loading and feature preparation separately.
