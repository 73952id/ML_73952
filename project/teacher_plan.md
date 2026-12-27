# Stage 5 — one music-specific teacher candidate

Status: **technical preflight passed on three training tracks; genre quality has not been evaluated**. Current CNN, notebook results and application behavior are unchanged. This document fixes one attempt; it is not evidence that the teacher meets the quality goal.

## Choice

[MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M), pinned revision `11578f29d5e7d7630ffa613f850abe1dbcd6141b`. The authors describe a 95M-parameter model trained for music understanding with a five-second context, 24 kHz input and 768-dimensional representations. License: CC-BY-NC-4.0; preserve attribution and noncommercial conditions. The teacher is an offline intermediate, not a replacement deployment under the 5 MB / 50 ms constraints.

The rationale is to test music-specific representations rather than repeat general-sound CNN variants. It does not establish that MERT will recognize FMA genres accurately. Its possible pretraining overlap with FMA is unknown.

## One fixed attempt

1. First perform a technical preflight on three fixed training tracks. Review and pin custom model code, load weights safely, verify finite deterministic features and measure real CPU runtime. The isolated optional dependencies are installed and compatible in this checkout. CPU runtime is measured in [the preflight report](results/teacher/README.md). Keep optional teacher dependencies and all caches within project; do not modify labs or the baseline environment. Stop on failure; do not silently substitute another model.
2. Use only the already supplied local FMA ZIP. Preserve official train/validation/test membership and the shared manifest. Keep the same three five-second excerpt positions as the baseline, but use the teacher's required 24 kHz waveform input and official per-excerpt normalization. Do not feed the CNN's 64-band spectrograms into MERT.
3. Freeze the encoder. Average its 13 returned layer representations over time and layers, then average the three excerpts. No layer or pooling search. Cache one fixed 768-dimensional track vector.
4. Fit exactly one StandardScaler and one LogisticRegression(C=0.1, solver=lbfgs, max_iter=1000, seed42), using official training tracks only. Apply genre/artist/track-balanced sample weights, normalized to mean one. A convergence failure stops the attempt rather than triggering a parameter search.
5. On validation only, choose maximum coverage with accepted accuracy at least 85%, Wilson lower bound at least 80%, minimum 40 accepted, keeping score ties together. Continue only if coverage is at least 50% and macro-F1 improves over baseline validation by at least 0.10. Report per-genre errors and artist-block uncertainty as extra diagnostics; do not replace the required track-level metrics with artist-weighted figures.
6. If the gate fails, stop before test and before distillation. If it passes, freeze the encoder, classifier and threshold and run one teacher test evaluation. Report all results, including failure. The official test was inspected previously, so this is not a fresh independent confirmation. Teacher success does not guarantee that the small student will retain its quality.

Exact settings and the baseline/manifest references are in [results/teacher/protocol.json](results/teacher/protocol.json). Model download, isolated dependency installation and feature extraction for the three technical-check tracks are complete. Full encrypted input transfer is now authorized and in progress. Train/validation feature parts are dispatched as their uploads finish. Classifier fitting has not started.

## Plan position

- 1–4 complete: old snapshot `873281a`, clean pipeline, tests/notebook/docs, measured baseline.
- 5 in progress: teacher and single-attempt rules fixed; technical preflight passed. Current: encrypted full-archive transfer and chunked train/validation extraction in GitHub Actions. Next: one classifier fit, then the validation gate. Hosted real-audio probe suggests roughly three hours of serial extraction compute, excluding transfer/setup.
- 6 pending: one student distillation only after a successful teacher evaluation.
- 7 pending: INT8 and FP32 comparison of the selected student.
- 8 pending: final quality, coverage, size and p95 checks.
- 9 pending: interface and demonstration.

## GitHub runner check

A project-only synthetic Actions preflight passed: about 2.51 seconds of model compute per three-excerpt example. Real audio was not uploaded. The later full-data transfer was explicitly authorized; it now uses resumable chunks below the six-hour job cap. See [the runner report](results/teacher/runner/README.md). This is still stage5, not a quality result or the start of distillation.

## Real-audio GitHub check completed

With explicit owner permission, the same three training tracks were transferred as an encrypted archive and processed successfully in Actions. Median model time was 1.38 seconds plus about 0.07 seconds of audio preparation. The preliminary train/validation extraction estimate is about three hours, plus setup/data transfer and margin. See [the real runner report](results/teacher/runner_real/README.md). The initial run authorized only the three-track probe. A subsequent explicit authorization now permits full encrypted upload and train/validation feature extraction; classifier fitting remains a separate next step. Stage5 remains in progress until the fixed validation gate is evaluated.

## Current full-data transfer and extraction

The owner explicitly authorized uploading the supplied FMA-small ZIP to a public GitHub Release **only as encrypted parts**, with a separate key in `PROJECT_MERT_DATA_KEY`. Every original archive member is preserved without changing its bytes; the ZIP container is repackaged. The original archive SHA1 is verified first. Test and six previously excluded training tracks are archived but never processed by this workflow.

There are 11 training parts (6,394 tracks) and two validation parts (800 tracks), at most 600 tracks per part. Each uploaded train/validation part is dispatched once on the project branch; unavailable parts cannot run. A fixed frozen encoder creates one 768-dimensional vector per track. Encrypted checkpoints every 25 tracks support resuming compatible incomplete attempts. Artifacts expire after seven days and must be collected before expiry. No audio, plaintext feature vectors or keys are committed or placed in public artifacts.

Only project files and its `.github/workflows/project-*.yml` workflows are changed. Publication commits contain `[skip ci]` to avoid starting the unrelated lab workflow. The local uploader and dispatcher must remain running until transfer and dispatch finish; after that the laptop may be turned off. This is still step 5: no new accuracy claim, test evaluation, classifier fitting or distillation. See [cloud_extraction.md](cloud_extraction.md).
