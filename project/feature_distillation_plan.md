# One MERT feature-distillation attempt

Status: prepared; a GitHub run receipt will identify the actual start. No result is claimed before validation artifacts are verified.

Use the frozen epoch-30 MERT layer head (SHA256 139aee0cdd6dd754500f25952fc6b405dab6a084823ce03013ff1a15b97bd2ea) and existing authenticated train/validation caches. No audio download, new MERT extraction or test evaluation. Old models and result folders remain unchanged.

Student: the existing 570,088-parameter residual CNN, initialized from seed 42, not from either selected validation checkpoint. Inputs remain three 5-second, 64x216 log-mel spectrograms. Normalize using training inputs only. Preserve the existing sampler, AdamW (lr .001, weight decay .001), batch64 and CPU threads4.

For each training clip, compute the teacher target exactly as in its head: layer-normalize each 768-dimensional layer representation, then mix 13 layers with the selected teacher's frozen learned weights. Match each clip separately, before the student's average over clips. Add a training-only Linear(2048,768) projection to the student's pre-head features. Minimize:

`0.5 * CE(label_smoothing=.05) + 0.5 * 4^2 * KL(teacher_T4 || student_T4) + mean(1 - cosine(projected_clip, teacher_clip))`

All three coefficients are fixed before the run. The feature coefficient is 1, an explicit unvalidated design choice, not a tuned optimum. Keep original unmasked output KD: the teacher-wrong-only hard-label correction is not retained. The change from the 75% reference is feature supervision with its auxiliary projector. The projector consumes RNG during initialization; this is not a matched causal ablation.

One training run, at most50 epochs, early stop after8 consecutive epochs without lexicographic improvement of (top400 correct with an unsplit confidence tie boundary, macro-F1). Validation labels are used for checkpoint/threshold selection only, never training gradients or feature targets. Test stays closed. No automatic retries or hyperparameter search. A 330-minute job timeout is an infrastructure ceiling, not a promise of duration or a reason to run more epochs.

Save the selected CNN weights/export and training projection separately in results/student_feature_distillation. The exported CNN excludes the projector and MERT. Report validation accuracy, macro-F1, top400, and the maximum whole-tie coverage at empirical precision>=80% (at least40 accepted). Top400 is a ranking diagnostic; deployment needs an explicit validation-chosen threshold. The original target is320/400 at50% coverage; do not substitute the historical85%/Wilson rule.

Preserve the 75% student as fallback. This run is not an active deployment model. Achieving80% on this repeatedly used validation set would support selection, not establish final test performance. Update reports and notebook after importing and verifying the completed artifact, not beforehand.
