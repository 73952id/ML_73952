# One CNN distillation run

The selected frozen MERT teacher is epoch30 from run52271289158, with329/400 correct on validation. This is a validation-selected teacher, not a confirmed test result. The preserved79.75% snapshot and all existing models remain unchanged.

Only official training and validation rows are prepared. The existing encrypted owner-provided Release supplies audio for the same baseline3x1x64x216 mel inputs; feature artifacts remain encrypted. Teacher layer/excerpt features are reused from existing artifacts. No external music archive, test audio or test feature cache is fetched.

One run: GenreCNN initialized from scratch with training-only scalar normalization, artist/genre/track-balanced sampling, seed42, AdamW lr0.001 weight_decay0.001, batch64, max50 epochs, patience8. Teacher weights are frozen in eval/inference mode. Only training-track logits are generated for the loss:0.5 cross-entropy(label smoothing0.05) +0.5*T^2*KL(teacher softmax/student log-softmax), T=4. Targets join training rows by the verified track-ID mapping.

Validation selects maximum top400 correct count, ties by macro-F1. The student gets its own threshold: maximum whole-tie coverage with empirical accepted accuracy>=80%, at least40 accepted, matching the original proposal. Wilson lower bound is reported separately, not silently imposed as an extra85% goal. Report all-track accuracy/macro-F1, top400, selected precision/coverage, epoch, file bytes and per-track outputs. No test, INT8, interface change or automatic extra experiments. Existing baseline comparisons are descriptive because budgets differ; no matched hard-only control is being fitted.

Artifacts project-student-distillation contain only the student weights/model and validation reports, not plaintext feature caches, audio or keys. The student requires no MERT at inference. Size and ready-input p95 are final deployment checks later; successful export alone proves neither speed nor target quality.

Stage6 is running after teacher selection by the original proposal's validation target. On completion, review student validation before INT8. Quality may fall below the teacher. Test remains reserved for the fixed final model.
