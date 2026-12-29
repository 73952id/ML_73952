# One pretrained MN10 student distilled from MERT

Status: prepared; the actual Actions run and immutable source will be recorded in results/student_mn10_distillation/dispatch.json. This document fixes the procedure before the fit. No quality result is assumed.

## Rationale and preserved references

The best residual student remains313/400 (78.25%) on validation. The final acceptance calibration was rejected at302/400. All previous weights and results remain at their original paths; their pre-run SHA256 hashes are in results/student_mn10_distillation/preserved_models.json. This run replaces the student's initialization/architecture with a pretrained audio network and keeps MERT output/feature supervision. It is not a matched single-variable ablation, a repeat of old FMA MN10 fine-tuning, or a guaranteed route to80%.

## Fixed inputs and provenance

EfficientAT MN10, original AudioSet checkpoint trained with64 mel bands. Weights URL: https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mels_64_mAP_461.pt . SHA256:50d004a4d0bb2dc7bad63a9196b6117f4a3df528b3e8ffd7ec4350cf4a9fbf5c. Vendor code revision:a425fdce92572e602a1d5634799bd9f1f2efa806; the existing MIT license/provenance remains in src/vendor/efficientat/. That directory's original provenance lists the historical MN04 weights; this document specifies the MN10 weights for this run.

Audio comes only from the owner's previously authorized encrypted FMA train/validation Release parts. Exactly6,394 usable training and800 validation tracks, canonical identities and artist separation. Never fetch external music or process test audio. Native MN10 input: three5-second excerpts at10%,50%,90% of available start positions; mono32kHz, pre-emphasis,64 Kaldi mel bands, hop320, shape3x1x64x500. Reuse the pinned evaluation-mode mel implementation. Do not feed MN10 the old64x216 inputs or reuse its old FMA-fitted model/scaler/alignment.

The frozen teacher remains MERT's selected epoch30 head, SHA256139aee0cdd6dd754500f25952fc6b405dab6a084823ce03013ff1a15b97bd2ea. Reuse authenticated3x13x768 caches. Only training-track teacher logits/features enter the loss. Match per-clip representations: layer-normalize each teacher layer, then use its frozen learned layer mixture.

## One fixed fit

Freeze MN10 feature modules0–13 and cache their outputs once in float32 (3x160x2x16 per track). This is an exact cache of frozen computation, checked against the full forward pass. Train modules14–16 and a new LayerNorm960 -> Linear128 -> ReLU -> Dropout.25 -> Linear8 genre head. All backbone BatchNorm running statistics remain frozen; affine parameters in trainable tail blocks may learn. Average three960-dimensional clip vectors before the genre head.

Temporary training projection: Linear960->768. Loss is0.5 smoothed cross-entropy +0.5*T² KL atT4 +1 times mean per-clip cosine distance. Label smoothing.05. Original unmasked output KD; no teacher-wrong mask, mixup, audio augmentation, confidence gate or ensemble search.

Seed42; original genre/artist/track-balanced sampler with replacement; batch64; CPU threads4. AdamW weight_decay1e-4; trainable tail lr2e-5, head/projection lr5e-4; cosine schedule over25 epochs tozero. Maximum25 epochs; early stop after5 consecutive epochs without lexicographic improvement of (top400 correct with a whole confidence-tie boundary, macro-F1). These settings are predeclared design choices, not tuned optima. No hyperparameter search, automatic repeated fits or changes after observing validation.

The330-minute Actions timeout is an infrastructure ceiling including input preparation. It does not extend the epoch budget. Publish only source/protocol/workflow files; never publish keys, plaintext audio or feature caches. Prepared prefix maps remain ignored and runner-local. No new audio transfer from the laptop is required.

## Evaluation and export

Save model/checkpoint/history/validation probabilities, top400, accuracy and macro-F1 to results/student_mn10_distillation/. For acceptance report maximum whole-tie validation coverage at empirical precision>=80% with at least40 accepted, separately from top400 accuracy. The goal needs320/400 at50% coverage; do not substitute the historical85%/Wilson rule.

Export the full CNN only, excluding MERT and the training projection. FP32 is expected to exceed5MB; INT8 compression and final trained CPU p95 remain later checks, and neither resource limit is claimed now. No model is activated automatically. Repeated validation use and the previous history limit independence; new test evaluation stays deferred. Update final reports/notebook only when the completed artifact is imported and verified.

Plan:1–5 complete;6 this single pretrained-student distillation;7 INT8;8 fixed-model final quality/size/latency checks;9 demonstration. On failure retain78.25%; no follow-up experiment is authorized automatically.
