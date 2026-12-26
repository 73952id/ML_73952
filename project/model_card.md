# Model card: current three-segment INT8 classifier

Mariia Liutenko, 73952. Educational local genre suggestions for Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop and Rock. Labels outside these classes are unsupported.

## Active artifact and inference

`results/model_config.json` points to `results/multisegment/int8.pt`. `results/genre_cnn.pt` is a byte-identical compatibility copy. The CNN has 24/48/64 convolution channels, BatchNorm, ReLU, pooling, adaptive pooling to 4x4 and a 128-unit hidden classifier. Per-mel-band normalization is stored in the model. Inference uses fbgemm on CPU, two threads.

Three five-second fragments start at 10%, 50% and 90% of the available start range. For a 30-second clip, start positions are approximately 2.5, 12.5 and 22.5 seconds. Each becomes a 1x64x216 spectrogram. Eight-class softmax probabilities are averaged over the three fragments. Confidence at least 0.627833 produces auto_tag; otherwise needs_review. This does not write tags into the original audio file.

## Current experiment

Implementation: src/multisegment.py. Data: 6,394 usable training, 800 validation and 800 test clips. Each training track supplies a random one of its three segments per epoch. Train-only normalization uses all three training segments. Adam lr 0.001, weight decay 0.0001, batch 32, masking augmentation, ReduceLROnPlateau and at most 40 epochs with patience 10. Validation selected epoch 33. The static-quantization implementation calibrates on the first 500 training tracks using center segments; this ordering is not a guarantee of representative genre coverage.

Validation compares FP32/INT8 and center/mean3. The selected INT8 mean3 variant has validation accuracy 58.625% and macro-F1 0.5673. The decision and threshold are frozen before test in [selection.json](results/multisegment/selection.json).

## Current measurements

Test: accuracy 50.875%, macro-F1 0.4953. Automatic tags: 235/800 accepted (29.375% coverage), 75.32% correct. The proposed 80% accuracy at 50% coverage is not reached. Source: [test_metrics.json](results/multisegment/test_metrics.json).

Artifact size: 204,584 bytes. Local p95: 25.30 ms for the three-ready-spectrogram inference workload, 20 warmups and 600 repetitions, two threads. Loading and feature construction are excluded. This is not end-to-end file-processing latency. Source: [local_latency.json](results/multisegment/local_latency.json). HTTP verification is recorded separately in results/project_deployment.json.

## Limitations

The official test has been inspected in earlier experiments, so this is not a fresh holdout. Softmax scores are not calibrated correctness probabilities. Out-of-distribution music, genre overlap, noise and class imbalance can affect predictions. Static calibration ordering is another limitation. No reliable deployment quality beyond the eight classes is established.

The optional RMS hardening mode is a separate small local audit, requires human review, and does not change the default metrics above. See hardening.md. Previous models and their original metrics are explicitly historical in results/single_segment and results/pilot; they are not current measurements.
