# Data card

Source: [FMA](https://github.com/mdeff/fma). FMA-small contains 8,000 thirty-second clips across Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop and Rock. Clips can contain vocals; no vocal removal is performed. Audio retains track-specific licensing; do not assume one license covers all clips.

## Current three-segment experiment

The official training/validation/test assignment and artist separation are preserved. The current [manifest](results/multisegment/manifest.csv) contains 6,394 usable training, 800 validation and 800 test clips. Six training clips could not be processed; exact errors are in [excluded_tracks.json](results/multisegment/excluded_tracks.json). Errors include unavailable-file and decoder messages, not solely confirmed corrupt audio. The requested 8,000 IDs are in results/manifest_full.csv.

Three five-second segments are taken at 10%, 50% and 90% of the available start range. Each is mono 22,050 Hz, Hann STFT 1,024/hop 512, 64 HTK mel bands, log10 power, shape 1x64x216. Training chooses one segment randomly per track; current prediction averages the three probability vectors. Normalization uses training segments only.

Audio and full feature caches are excluded from Git. Reproduction instructions are in cloud_training.md. The prior full-data center-only experiment is archived in results/single_segment. The 560-track pilot is archived in results/pilot; its smaller evaluation set is not directly interchangeable with the current 800-track test set.

The fixed eight genres do not cover every music collection. Source labels may be ambiguous and historical selection/artist biases remain. Previously inspected test tracks limit the independence of repeated evaluation. The local corruption audit uses only 80 validation and 80 test tracks, documented separately in hardening.md. The tool processes user audio locally.
