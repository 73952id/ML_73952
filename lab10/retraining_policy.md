# Retraining trigger policy

The monitor compares nonoverlapping windows of 100 successful predictions with a fixed training reference, using one feature per image: mean normalized brightness. A two-sided KS p-value below 0.01 raises an input-drift alert and records it in logs/alerts.jsonl. Failed requests and health checks are logged but do not enter the drift window. Fewer than 100 valid inputs do not produce a KS decision.

## Decision rule

- Start a retraining investigation if daily drift alerts persist for **three consecutive calendar days**, after ruling out broken clients, preprocessing changes and low/divergent traffic coverage. Aggregate windows into daily operational summaries; three consecutive windows are not three days. This lab demonstrates windows, not a running three-day scheduler.
- Also investigate if accuracy on a newly labeled, representative 1,000-image monitoring sample drops by **more than five percentage points** from the deployed baseline, 87.37%; the trigger is accuracy **below 82.37%**. Missing labels cannot establish an accuracy drop. Report sample size and uncertainty; do not infer accuracy from confidence or KS alone.
- Preserve the current model, hashes, input-reference version and incident logs. Review and label recent inputs, check schema/preprocessing and rebuild a clean training dataset without moving evaluation rows into training. Retrain a candidate, evaluate it on a separate validation/test set, run the regression/API suite and load test, then approve deployment or retain the existing model. Keep a rollback artifact. Alerts do not automatically replace a model.

The five-percentage-point operational trigger differs from the stricter CI regression threshold of 85.37%. CI checks code/model changes on a fixed test subset; the operational rule needs fresh labels. Both are retained intentionally.

## Two sources of hidden technical debt

1. **Preprocessing and artifact coupling.** The model depends on Lab 08's artifact path, the mean/std constants shared with Labs 07/08 and a separately generated training reference. Updating one without the others creates training-serving skew or an invalid comparison. Existing hashes and tests reduce this risk, but preprocessing, model and reference should eventually be packaged/versioned together.
2. **Monitoring blind spots and feedback loops.** Mean brightness misses changes in shapes or class balance, correlated repeated requests can produce misleading alerts, and unlabeled traffic hides accuracy loss. Reusing the model's own predictions as future labels could reinforce mistakes. Maintain independently reviewed labels and traffic-aware sampling; do not treat confidence or a single KS p-value as ground truth.

Repeated hypothesis tests can create false alerts. The three-day persistence rule is an operational safeguard, not a formal multiple-testing correction. JSONL locking is in-process; this single-worker lab does not claim coordinated multi-worker log storage or production retention/rotation.
