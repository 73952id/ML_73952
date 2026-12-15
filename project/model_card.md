# Model card

Mariia Liutenko, 73952. Local eight-genre music classifier.

The deployed model is static INT8, selected using validation before test evaluation. The CNN has 24/48/64 convolution channels, BatchNorm, ReLU, pooling, a 4x4 adaptive pool, and a 128-unit hidden classifier. Training-only per-band normalization is saved in the model. See src/model.py and results/training_config.json for the exact architecture and training settings.

Full FMA-small provides 6,394 decodable training tracks, 800 validation tracks and 800 test tracks. Adam, cross-entropy, masking augmentation, validation macro-F1 checkpoint selection and early stopping are used. Static INT8 calibration uses training examples only. Threshold and FP32/INT8 selection are frozen before test evaluation in results/full_selection.json.

Test accuracy: 48%; macro-F1: 0.4694. Automatic tagging covers 24.25% of test tracks with 72.68% accepted accuracy. The proposed 80% accuracy at 50% coverage target is NOT met. Confidence scores can be wrong and are not calibrated probabilities. Genres outside the eight dataset classes are unsupported.

INT8 artifact: 204,584 bytes; FP32: 720,256 bytes. Local warm CPU prediction p95: INT8 4.85 ms, FP32 7.14 ms, two threads, batch one, 600 calls each. This excludes audio decoding and spectrogram preparation. See results/local_latency.json; runner measurements remain separately in comparison.csv.

The full test includes tracks previously inspected in the pilot. Results identify these and report the remaining test subset separately. The previous pilot is archived in results/pilot.
