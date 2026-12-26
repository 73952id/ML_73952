# Historical experiment: full data, one center segment

This model is no longer the app default. Its selected INT8 test accuracy is 48%, macro-F1 0.4694; local warm p95 is 4.85 ms for one ready spectrogram. Do not compare this timing as if it covered the current three-fragment workload.

All original full-data history, configuration, FP32/INT8 test metrics, comparison.csv, raw timings, model artifacts and completion/selection records are retained here. The old app preview and example spectrogram included in this archive came from the earlier pilot, not this run. Original frozen JSON may contain paths from the collection-time layout; these are historical evidence rather than the active app configuration. Current app configuration is ../model_config.json.

Reproduction now writes this experiment's output here. It cannot replace current results at the parent root. See ../../cloud_training.md. The 800-track test included the earlier pilot test subset; the saved metrics separately identify prior exposure.
