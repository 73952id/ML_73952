# Lab 11: local robustness audit

The audit uses the 80 validation and 80 test tracks still available locally, ten per genre. They were used in earlier pilot experiments. These are not a fresh holdout or the complete 800-track splits. Code: src/hardening.py. No audio is downloaded.

Each track is evaluated clean, at 0.1 amplitude, with additive Gaussian noise sigma 0.1 (waveform units), and with a fixed temporal dropout. All three five-second segments are processed. Predictions and per-genre error slices are saved in results/hardening.

Noise was the worst validation condition: baseline accuracy 21.25%. We compared RMS loudness normalization and a seven-sample Wiener filter. Wiener improved noisy validation accuracy to 27.5% but dropped clean accuracy from 47.5% to 35%, so it was rejected. RMS normalization reached 23.75% noisy and 51.25% clean validation accuracy. The reference RMS is the median of center segments from 400 local training tracks, gain capped at 10 and waveform clipped to [-1,1]. Selection was saved before test evaluation.

On the local test slice, noise accuracy changed from 25% to 28.75%; clean from 53.75% to 60%; quiet audio from 23.75% to 58.75%. Temporal dropout improved only from 32.5% to 33.75%. This mitigates loudness sensitivity but does not solve noise robustness. Sample sizes are small and intervals were not estimated.

The fix is available in actual inference with `python -m project.src.predict PATH_TO_AUDIO --hardening`. Hardened predictions require manual review: the production confidence threshold was calibrated without this preprocessing. The ordinary app keeps its existing calibrated path. The robust mode is not evidence that the full-data proposal targets were reached.

On noisy validation audio, Folk, Instrumental, International and Pop each had 0/10 correct baseline predictions; Rock had 8/10. These are small error slices, not reliable population estimates. Full rows are in error_slices.csv.
