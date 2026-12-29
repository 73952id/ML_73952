# One MN10 QAT run

Start from the preserved FP32 MN10 weights (SHA256 `20ff2257075ba3cfd949ddc4bea4f7abd5975a58d35eb22c7b72d48fb49ba058`), Actions run 52525738198. Do not initialize from a failed PTQ export. The FP32 validation reference is 341/400 (85.25%); the previous PTQ and its already measured test result remain unchanged.

The fixed protocol is in `src/mn10_qat.py`: five epochs maximum, patience two, seed 42, AdamW LR 1e-5, weight decay 1e-4, batch eight tracks with all three five-second excerpts. All backbone/head weights can adapt; batch-normalization running statistics stay frozen. Use cross entropy with smoothing 0.05. Existing genre/artist/track-balanced training sampler is unchanged. No learning-rate or architecture sweep.

Use the pinned PyTorch 2.3.1 FX fbgemm QAT path: moving-average fake quantization during training, per-channel weights. Initialize observers on 32 fixed training tracks, freeze them after the first epoch. Spatial pooling and clip averaging operate in FP32, as does the small classification head; the 46 convolution layers and supported SE operators are really quantized on conversion. This preserves precision in averaging without discarding INT8 compression of the backbone.

At each epoch, convert a copy to **real INT8** and evaluate all 800 validation tracks. Select by correct predictions among the 400 most confident tracks, requiring an untied confidence boundary; ties between epochs use macro-F1. Stop after two epochs with no improvement. Save the selected INT8 TorchScript and its QAT state separately. The confidence threshold uses the existing maximum whole-tie validation coverage rule at empirical precision >=80%, with at least 40 accepted tracks. Report both top-400 and threshold-based acceptance; they are different checks.

Training data and validation inputs come only from the user's previously authorized encrypted train/validation Release shards. Plaintext audio and spectrograms stay on the ephemeral runner, outside the result artifact. The old FP32 source is fetched through Actions artifacts and hash-checked; model weights and music are not committed publicly.

Measure the selected deployable INT8 file in bytes (limit 5,000,000) and CPU inference including all three ready spectrograms plus softmax: two threads, 30 warm-ups, 600 calls. The Actions runner measurement is preliminary. Repeat on the user's laptop after downloading the finished artifact; only that laptop measurement assesses the local 50 ms p95 constraint. Audio decoding and mel preparation are excluded consistently with the proposal.

No test audio, test features, test predictions, or test error analysis enter this run. No automatic retraining, retries, deployment activation, or new test evaluation. Hash-check preserved local model files before/after any result import. Existing test history is not overwritten or presented as a fresh independent holdout. This attempt cannot guarantee 80% accuracy at 50% coverage.

Plan: steps 1–6 complete; step 7 is this QAT and resource validation. Prior step-8 test history stays frozen. Step 9 updates the notebook and model card after results arrive.
