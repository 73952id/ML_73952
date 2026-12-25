# Lab 11 report

Mariia Liutenko, 73952

## 1. Corruptions

The baseline gets 87.37% accuracy on the 10,000 clean Fashion-MNIST test images. Gaussian noise sigma 0.2 lowers it to 65.53%; Gaussian blur sigma 2 lowers it to 66.84%. Halving brightness lowers it to 79.98%. Raising brightness to 1.5 gives 87.19%. The model is much more sensitive to noise and blur than this tested brightness increase. All severities and plots are saved.

## 2. FGSM and defence

At epsilon 0.1, FGSM reduces baseline accuracy from 87.37% to 20.87%. After two fixed fine-tuning epochs with an equal clean/adversarial objective (FGSM epsilon 0.03), clean accuracy is 87.91% and epsilon-0.1 accuracy is 43.06%. At epsilon 0.05 it improves from 44.57% to 65.21%. In this run clean accuracy did not decrease; a clean-versus-robust loss is possible but is not observed here. This is measured FGSM resistance, not a guarantee against stronger attacks. Fine-tuning used the teacher's 55,000 training IDs; official test data was never used to update weights or choose an epoch.

## 3. Adult fairness

Reweighting lowers overall accuracy from 85.39% to 84.42%. Sex demographic-parity difference falls from 0.1684 to 0.0773, but sex equalized-odds difference grows from 0.0837 to 0.1480. Race parity difference falls from 0.1640 to 0.1329 and equalized-odds difference from 0.2401 to 0.2177. The mitigation helps some measures and hurts another; it does not make the classifier universally fair. Per-group counts, accuracy, positive rates, TPR and FPR are in fairness_groups.csv. Sensitive attributes are excluded from predictors but used as offline group metadata for reweighting and evaluation. This distinction is explicit because reweighting cannot be constructed without group information.

## 4. Model card

See model_card.md for intended use, data, limitations, metrics and ethical considerations.

## 5. Project hardening

Code and evidence are in project/, linked rather than copied here. The limited audit uses 80 locally available validation and 80 test tracks, previously inspected in pilot work, not the complete FMA-small test set. Noise was the most serious validation corruption. A Wiener filter harmed clean audio, so the validation-selected mitigation is capped RMS normalization based only on training loudness. On the local test slice noise accuracy changes from 25% to 28.75%, clean from 53.75% to 60%, and quiet audio from 23.75% to 58.75%. Error slices reveal several genres with 0/10 noisy validation predictions; these small slices are uncertain.

The actual predictor supports --hardening. It forces human review because the original automatic-tag confidence threshold is not calibrated for this preprocessing. The regular app stays on its existing calibrated path. See ../project/hardening.md. Strong noise remains unresolved; these results do not establish full-data robustness or the proposal quality targets.

## 6. Reproduction and commit

Run commands are in README.md; exact protocol and source/baseline hashes are in results/protocol.json. The notebook contains saved tables and plots. Optional bit flips were not attempted. No handwritten calculations are required by the manual.
