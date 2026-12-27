# Hosted MERT synthetic preflight — passed

[Successful GitHub Actions run](https://github.com/73952id/ML_73952/actions/runs/52157971313) on branch `codex/mert-runner-preflight`, code commit `cadf8650fa24245be7ed8800eaffd0971c25d325`. Four Linux CPU cores; teacher weights and implementation are the pinned revision from the local preflight. Existing project tests passed; the user-audio cache test is intentionally skipped when no local dataset is present.

**Inputs were synthetic noise, not the user's music.** Three independent examples each contained three five-second, 24 kHz waveforms (3x120000). No user audio, audio-derived embeddings or decryption key was uploaded or published. The output shape/finite/repeat checks passed. This establishes runtime compatibility, not genre accuracy or end-to-end FMA throughput.

Median model time: **2.51 seconds per three-excerpt example**, versus the laptop's 7.43 seconds on real training audio. These are different input types and operating systems; the difference is an approximate compute comparison, not a controlled real-audio speedup benchmark. Process RSS after inference: about 1.12 GB.

Synthetic-compute extrapolation: about **5.0 hours for 7,194 train/validation examples**, before real audio decoding, transfer, storage and setup. Do not treat this as guaranteed full-run duration. The six-hour per-job cap leaves insufficient safety margin for one large job; a future authorized extraction should be split into resumable chunks. No full extraction or classifier fitting was launched.

The diagnostic artifact was 4237 bytes with a three-day server retention. Its small permanent copy is saved here. Large model weights and feature arrays were not included. `preflight.json` contains the measurements, `preflight_provenance.json` the software hashes, `runner.json` the machine receipt, and `github_run.json` the successful run identifier.

The source was published in a separate probe branch, not merged into main. The code commit used [skip ci] and only the project launcher was manually dispatched; no lab workflow was started. This branch carries the probe source/metadata subset, not the full uncommitted clean baseline rebuild.

Stage5 remains in progress: real-data access, resumable train/validation extraction, one fixed classifier and the validation gate are still pending. Distillation, INT8 and final deployment checks remain later stages. Real-audio upload requires explicit permission for the chosen transfer; none was performed by this run.
