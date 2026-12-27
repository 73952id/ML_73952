# Hosted MERT real-audio preflight — passed

[Successful Actions run](https://github.com/73952id/ML_73952/actions/runs/52160298953) on branch `codex/mert-runner-preflight`, code commit `9d2229b5fb9bdeddff8425801bb1f84a29531104`. This run used exactly the same three user-provided training tracks as the laptop check, not synthetic inputs. Existing project tests passed; the synthetic benchmark step was skipped. No full extraction, classifier fit, validation scoring, test scoring or distillation was started.

## Authorized input transfer

The owner explicitly authorized a public GitHub Release containing an encrypted archive of these three tracks and a dedicated Actions Secret holding its key. The encrypted asset is 2,734,303 bytes. Plaintext audio and the key were not committed to Git. PyNaCl SecretBox encrypts/authenticates the archive; GitHub's sealed-box mechanism was used to set the Actions Secret. Both encrypted and plaintext SHA256 checks and the exact three-member ZIP list were verified. The runner removed the key/token from the model child process environment, and its temporary plaintext archive was deleted after the preflight. The encrypted asset and Actions Secret remain for reproducibility. This consent covers the probe, not an automatic full-dataset upload.

Only JSON/CSV diagnostics were retained as artifacts. The permanent report copy is here; no waveform or 768-dimensional feature array is published in this report.

## Compatibility and measurements

The pinned MERT revision, code and weights passed checksums and strict safe state-dict loading. CPU, four threads, Torch 2.3.1+cpu, Python 3.11.18. Input per track: three five-second mono 24 kHz waveforms (3x120000); each of 13 returned representations is 3x374x768. Fixed pooling returns one finite 768-value vector. All nine measured outputs agreed across each track's repeats.

One warm-up, then three inference calls per track. These small-sample measurements are not p95.

| Train track | Median model time | Preparation | Repeat max absolute difference |
|---|---:|---:|---:|
| 26754 | 1.36 s | 0.069 s | 0 |
| 66643 | 1.38 s | 0.070 s | 0 |
| 109355 | 1.45 s | 0.072 s | 0 |

Median model compute: **1.38 seconds per track**, preparation: **0.07 seconds**. Current process RSS was about 1.14 GB. The previous laptop real-audio check measured 7.43 seconds of model time; the earlier hosted synthetic check measured 2.51 seconds. Different hosts/input types prevent a controlled attribution of those differences.

At this measured rate, serial extraction is roughly **2.9 hours for 6,394 train + 800 validation tracks**, or **3.2 hours for all 7,994 usable tracks**. Add setup, data transfer, feature storage and safety margin. Three short measurements do not account for sustained CPU sharing or all files/codecs. Use resumable chunks rather than depending on one long run below GitHub's six-hour job cap. No such extraction jobs were launched.

## Reproduction

Dispatch the project launcher `project-full.yml` on branch `codex/mert-runner-preflight` with `input_kind=real`. It calls `project-mert-preflight.yml`, requests only standard Ubuntu CPU compute, has a 20-minute timeout and a contents-read token. The authorized encrypted asset, its checksums in `project/runner_probe.json` and the separate `PROJECT_MERT_PREFLIGHT_KEY` Actions Secret are required. Synthetic mode remains available and does not use this secret. Do not select an obsolete main-branch training workflow for this probe.

`github_run.json` links the actual successful run. `preflight.json`, `runner.json`, `preflight_tracks.csv` and `preflight_provenance.json` retain input identities, measurements, host metadata and software hashes. Artifact retention is three days; this permanent copy avoids depending on that temporary storage.

Stage5: local, synthetic-hosted and real-hosted technical checks complete. Next: prepare an explicitly authorized full-data transfer and resumable extraction, then fit the one frozen-protocol classifier and evaluate validation. Stages6–9 remain later. The teacher's genre quality is still unknown and the clean baseline is unchanged. Labs and main were not changed.
