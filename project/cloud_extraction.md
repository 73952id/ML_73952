# Frozen MERT extraction in GitHub Actions

Stage 5, after the successful three-track hosted probe. The repository owner authorized a full **encrypted** copy of the locally supplied FMA-small archive in a public GitHub Release and a separate Actions Secret. This moves expensive feature extraction to a hosted CPU; it does not change the local student application's runtime or deployment requirements.

## Data and scope

- Original input: the user-supplied `fma_small.zip`, SHA1 `ade154f733639d52e35e32f5593efe5be76c6d70`, 7,679,594,875 bytes. No external music archive is fetched.
- Every original member is preserved, repacked into 600-track ZIP parts and encrypted with PyNaCl SecretBox (authenticated XSalsa20-Poly1305), with a fresh nonce per part. The public Release contains ciphertext only. The key is held locally in ignored project runtime storage and in `PROJECT_MERT_DATA_KEY`; it is never committed or printed.
- Extraction is restricted to the canonical manifest's 6,394 training and 800 validation tracks. All 800 test tracks and six previously excluded tracks are archived only. No classifier fit, validation scoring, test evaluation, distillation or student replacement occurs.
- `teacher_inputs/catalog.json` records canonical manifest identity, split membership, pinned model hashes and receipts of uploaded parts. Pending parts have no asset receipt and cannot be dispatched. The uploader's private state and transfer logs remain ignored.

## Execution and recovery

`tools/upload_teacher_inputs.py` verifies the original archive, sets the dedicated Secret, encrypts and uploads each part, and saves durable receipts. `tools/dispatch_teacher_parts.py` publishes receipts on `codex/mert-runner-preflight` and dispatches each newly available training/validation part once through `project-full.yml` with `input_kind=extract`. It records accepted dispatches locally. Main and labs remain unchanged. Commits use `[skip ci]` to avoid the unrelated lab push workflow.

The reusable `project-mert-extract.yml` workflow uses standard Ubuntu 24.04 CPUs, four computation threads, a 120-minute timeout per part and at most two matrix jobs per run. Parts are normally dispatched separately as upload finishes. A part-specific concurrency group prevents overlap of the same part; different uploaded parts may run concurrently. No paid larger runner is selected.

Each part verifies ciphertext and plaintext archive SHA256 and exact member names, downloads checksum-pinned MERT software/weights, then extracts one float32 vector per track. Preprocessing matches the verified probe: mono 24 kHz, three five-second excerpts at 10%, 50%, 90% of available start positions, official normalization; fixed mean over time, all 13 returned layers, then excerpts. Encoder weights stay frozen. Model license: CC-BY-NC-4.0, [MERT authors/model card](https://huggingface.co/m-a-p/MERT-v1-95M), revision `11578f29d5e7d7630ffa613f850abe1dbcd6141b`.

Every 25 completed tracks, the runner atomically saves an encrypted NPZ checkpoint and a public JSON count/provenance report. On a normal failure or cancellation, it attempts one final checkpoint and artifact upload. A hard runner termination may lose progress since the last uploaded artifact; it does not affect other parts. A rerun searches prior artifacts for the same part, accepts only the same manifest, encoder code, model revision, input archive and pooling identity, and skips completed tracks. Checkpoint loading forbids pickled objects. Unexpected decoding errors stop that part rather than silently dropping tracks.

Artifacts `mert-features-<part>` contain **only encrypted vectors and public counts/hashes**, retained for seven days. They must be collected before expiry; the original encrypted input Release remains available for a deliberate rerun. Temporary plaintext ZIPs are deleted after processing, and the runner is ephemeral. Tokens and keys are removed from the model environment; the contents/actions token is read-only.

## Timing and next step

The real three-track runner probe measured approximately 1.45 seconds per track including preparation, suggesting about three serial CPU hours for all 7,194 tracks. This is an extrapolation, not a guarantee; transfer, package/model installation and queue time add overhead. The local upload can be the slowest step. Keep the laptop on until both transfer and dispatch are complete; subsequent hosted extraction continues without it.

After all parts finish, collect and verify complete, nonoverlapping coverage and matching identities. Only then perform the single predeclared classifier fit and validation gate in `teacher_plan.md`. Do not claim that teacher quality, 80% accepted accuracy at 50% coverage, or the student's 5 MB / 50 ms constraints have been achieved by feature extraction alone.
