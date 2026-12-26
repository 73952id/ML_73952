# Current experiment: three segments

The current app uses int8.pt with mean3 and threshold 0.627833. selection.json records all validation candidates and the decision frozen before test. test_metrics.json and test_predictions.csv are the selected variant's 800-track test evaluation. history.json contains epoch training loss and both validation aggregation metrics. manifest.csv and excluded_tracks.json define the usable data.

local_latency.json measures the local three-spectrogram inference workload; it excludes audio loading and feature preparation. complete.json records completion of the original training run. Code/settings: ../../src/multisegment.py; current interpretation: ../../model_card.md. FP32 was a validation candidate, not an additional reported full-test model in this experiment.
