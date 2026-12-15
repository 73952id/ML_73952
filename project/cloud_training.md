# Full FMA-small training

The manual **Full music project training** workflow downloads the official audio,
checks ZIP member sizes and CRCs, prepares spectrograms, trains the CNN and
compares FP32 with static INT8. It runs on a standard Ubuntu GitHub runner with
two PyTorch CPU threads. It does not run on ordinary pushes.

Open the repository's **Actions** tab, choose **Full music project training**,
then **Run workflow** on `main`. Each step has its own live log.

The official train/validation/test assignment is preserved. Training-only
statistics normalize the input. Validation chooses the checkpoint, confidence
threshold and deployed variant. These choices are saved before test evaluation.
Previously inspected pilot test tracks are identified in the full test results;
metrics on the remaining test tracks are reported separately too.

The `music-project-results` artifact contains models, manifests, exclusions,
training history, predictions, measurements and configuration. It is temporary
(30 days); completed results must also be copied into `project/results` and
committed. The optional resumable checkpoint is retained for seven days.
Audio and the full spectrogram cache stay on the runner and are not uploaded.
Their download and preprocessing code remains in the repository.

Cloud inference measurements describe the runner. `latency_inputs.npz` contains
eight validation spectrograms for repeating FP32/INT8 measurements on the local
CPU without downloading the full audio dataset. Local measurements must be
reported separately before claiming the local 50 ms target.

The local app now uses the completed full-data INT8 model. Original pilot results are archived in `results/pilot`.

The separate manual **Music project multi-segment experiment** workflow trains with three positions (10%, 50%, 90% of the available five-second start range). It compares center-only prediction and the mean of three probability vectors using validation. Its outputs stay in `results/multisegment`; it does not replace the local production model. The official test was inspected previously, so repeated results are not a fresh holdout.
