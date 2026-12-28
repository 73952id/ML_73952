# One training-label-aware distillation

Authorized loss-only change on the same residual CNN: frozen teacher argmax agrees with the real training label -> retain0.5CE+0.5*T^2*KL atT4; disagrees -> CE alone at weight1. Cross-entropy retains label smoothing0.05. Every training row remains in the loss. No true labels are used as model inputs or during inference. Validation labels do not train this condition.

All other settings are retained: epoch30 teacher with its pinned hash; same cached train/validation rows and mapping; StudentCNNV2; training-only normalization; seed42; artist-balanced sampler; AdamW lr0.001 weight_decay0.001; batch64; max50 epochs; patience8; top400 then macro-F1 selection; original80% threshold rule. One run, no grid, extra extraction, test or automatic next attempt. Separate result folder results/student_labelaware_distillation/ and artifact project-student-labelaware-distillation.

Diagnostics add no training signal: teacher mistakes by genre on train, separate weighted hard/soft loss contributions per epoch, selected-checkpoint train accuracy/teacher agreement and validation/per-genre/top400 results. The logits are computed once per training batch; diagnostics use no_grad and do not add BatchNorm updates or random draws.

Snapshots student75, student65 and mert_7975 plus final teacher are preserved. Existing results are never overwritten. The intervention tests possible negative transfer but matching validation errors did not prove causation; wrong-argmax soft outputs may still contain useful information. No80% result is guaranteed. Final trained size/latency and independent final evaluation remain later steps.
