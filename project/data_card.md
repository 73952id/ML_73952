# Data card

## Current deployed version: three segments

The app averages eight-class probability vectors from three five-second segments at 10%, 50% and 90% of the available start range. The INT8 model and aggregation were chosen on validation. Threshold: 0.627833. Test accuracy: 50.875%; macro-F1: 0.4953. Automatic-tag accuracy: 75.32% at 29.375% coverage. The 80% / 50% target is not met. Test has been inspected in earlier experiments and is not a fresh holdout.

Local warm prediction p95 for all three ready spectrograms is 25.30 ms (600 calls, two threads), excluding decoding and spectrogram preparation. Model size: 204,584 bytes. See results/multisegment for the experiment and local_latency.json. The earlier single-segment experiment is preserved in results/single_segment; its root history/comparison files describe that earlier run.


Source: https://github.com/mdeff/fma . Official FMA-small contains 8,000 thirty-second clips across Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop and Rock. Vocals are not removed.

Official training/validation/test splits and artist separation are preserved. Six training files failed decoding and are listed with reasons in results/excluded_tracks.csv. Usable counts: 6,394/800/800. results/manifest_full.csv lists requested tracks; manifest.csv lists usable tracks. Download checks original ZIP sizes and CRCs.

Input: middle five seconds, mono 22,050 Hz; Hann STFT 1,024, hop 512; 64 HTK mel bands, log10 power, shape 1x64x216. Per-band normalization is fitted only on training data. Audio and full feature caches are excluded from Git. Reproduction instructions: cloud_training.md. Dataset audio retains its original track-specific licensing; do not assume one license covers all tracks.
