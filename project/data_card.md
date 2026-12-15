# Data card

Source: https://github.com/mdeff/fma . Official FMA-small contains 8,000 thirty-second clips across Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop and Rock. Vocals are not removed.

Official training/validation/test splits and artist separation are preserved. Six training files failed decoding and are listed with reasons in results/excluded_tracks.csv. Usable counts: 6,394/800/800. results/manifest_full.csv lists requested tracks; manifest.csv lists usable tracks. Download checks original ZIP sizes and CRCs.

Input: middle five seconds, mono 22,050 Hz; Hann STFT 1,024, hop 512; 64 HTK mel bands, log10 power, shape 1x64x216. Per-band normalization is fitted only on training data. Audio and full feature caches are excluded from Git. Reproduction instructions: cloud_training.md. Dataset audio retains its original track-specific licensing; do not assume one license covers all tracks.
