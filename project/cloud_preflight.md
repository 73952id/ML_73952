# MERT hosted-runner preflight

Stage5: move the technical check to GitHub Actions before any full extraction or classifier fit. Local real-audio preflight already passed. This workflow initially uses **three generated noise inputs**, each shaped like one track's three normalized five-second excerpts. No user audio, audio-derived embeddings or decryption key is uploaded for the synthetic check. Synthetic timing measures model compute compatibility; it does not measure source-audio decoding or genre quality.

## Limits and scope

The repository is public and Actions is enabled. GitHub documents free standard Linux runner compute for public repositories and a six-hour per-job cap. This probe uses only `ubuntu-24.04`, a 20-minute timeout and a read-only contents token. No GPU/larger paid runner is requested. Account billing API returned404, so private billing/storage totals were not observable. Only small diagnostic JSON/CSV files are uploaded, with retention three days; no weights or feature cache is uploaded. Exact checks are in `results/teacher/cloud_limits.json`.

The workflow is `.github/workflows/project-mert-preflight.yml`, the location required by GitHub. All Python code and results remain under project/. Existing lab workflows and lab files are outside the change scope. The probe branch is `codex/mert-runner-preflight`; the existing registered project-full.yml workflow is used as a manual launcher on this branch and calls the new scoped workflow. The code commit uses [skip ci] so the unrelated all-push lab10 workflow is not started. Only the project launcher is dispatched. This is a technical probe branch, not a publication of the rebuilt baseline results.

## What runs

1. Install CPU Torch and pinned baseline/optional teacher requirements.
2. Run project functional tests; the local training-cache check is skipped when no user dataset is present.
3. Download the pinned MERT software/weights from their official model repository; verify every checksum against the local provenance record.
4. Generate deterministic synthetic inputs locally on the runner. Run one warm-up and three repeats for each of three examples, with four CPU threads. Check feature shape, finite values and repeat agreement.
5. Retain the report as Actions artifact `project-mert-runner-preflight` and return a small copy to `project/results/teacher/runner/`.

No scaler/classifier fit, validation scoring, test scoring, distillation or full dataset extraction is started. Model caches stay on the ephemeral runner. Synthetic results must not be presented as real-track timing or accuracy. The 5MB/50ms requirement still applies to the final compact student on the user's laptop, not to the intermediate teacher.

## Data transfer and the next step

Real-audio transfer is not configured for the initial synthetic run. It needs explicit permission for the chosen storage and key handling before any upload. The original FMA ZIP is not committed or fetched from an external music source. A future real-data run must consume only user-provided data through an authorized storage location, preserve the fixed manifest and use resumable chunks comfortably below the six-hour job limit. A completed synthetic benchmark alone does not start those chunks.

Source and revision: `m-a-p/MERT-v1-95M`, `11578f29d5e7d7630ffa613f850abe1dbcd6141b`. License CC-BY-NC-4.0; see the original model card and `preflight_provenance.json`.

## Observed result

The [first manual project run](https://github.com/73952id/ML_73952/actions/runs/52157971313) completed successfully. Median model compute was 2.51 seconds per three-excerpt synthetic example on four Linux CPUs. This suggests roughly five hours of model compute for train/validation, excluding real data transfer and decoding. The report is saved permanently in [results/teacher/runner/](results/teacher/runner/README.md). No user audio was uploaded and no full extraction was started. Main and labs were unchanged.

## Authorized real-track probe

The repository owner explicitly authorized a public Release containing only an encrypted archive of the three supplied training tracks and its decryption key in a dedicated Actions Secret. The encrypted archive is 2.73MB and is not committed to Git. The real mode decrypts it on the runner, verifies both checksums and the exact three-member list, removes the key/token from the child process environment, runs the same preflight, and deletes the temporary archive afterward. Only small diagnostic JSON/CSV files are uploaded. Neither full extraction nor classifier training is enabled. Run the project launcher on the probe branch with input_kind=real. Synthetic mode remains the default.

## Real-audio result

The [authorized real probe](https://github.com/73952id/ML_73952/actions/runs/52160298953) completed successfully. It measured 1.38 seconds of model time per track plus 0.07 seconds preparation, using three original training tracks and three five-second excerpts each. Temporary plaintext inputs were deleted on the runner; only diagnostics were retained. No full extraction or classifier fit was launched. The permanent evidence is [results/teacher/runner_real/](results/teacher/runner_real/README.md). Only the short probe data transfer is currently configured.
