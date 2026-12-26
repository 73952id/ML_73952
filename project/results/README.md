# Results index

## Current app and current-result aliases

- model_config.json: current three-segment INT8 artifact, positions, threshold and genre order.
- genre_cnn.pt: compatibility copy of multisegment/int8.pt.
- metrics.json, classification_report.json, confusion_matrix.csv, test_predictions.csv: current three-segment results.
- local_latency.json: copy of multisegment/local_latency.json; 25.30 ms p95, three ready spectrograms.
- project_deployment.json: actual current-model local HTTP verification, not a population benchmark.

## Shared inputs

manifest_full.csv lists the requested 8,000 tracks; manifest.csv is the current usable-track manifest. data_audit_full.json is the download-integrity/official-split audit, not model performance.

## Separate experiments

- [multisegment](multisegment/README.md): current trained model, validation selection, test metrics, history, exclusions and local timing.
- [single_segment](single_segment/README.md): historical full-data center-only experiment and all of its FP32/INT8 comparisons, histories and timings.
- [pilot](pilot/README.md): historical 560-track prototype, old notebook and screenshots.
- hardening/: separate limited local corruption audit; see ../hardening.md.

Historical root duplicates have been removed only after verifying that archived copies were byte-identical. No archived measurements or model weights were discarded. New runs of an old experiment must not overwrite current app aliases.
