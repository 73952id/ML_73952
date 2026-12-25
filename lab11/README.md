# Lab 11: Robust, secure and responsible AI

Run `python -m lab11.src.experiment` from the repository root in the course environment. It reads cached Fashion-MNIST and Adult and the Lab 07 teacher; older laboratory files are read-only. CPU, two threads, seed 42. The full official 10,000-image test set is used. FGSM operates on raw [0,1] pixels; normalization is inside the differentiable wrapper. Blur uses a Gaussian sigma of 0, 1 or 2 pixels.

Adversarial fine-tuning runs two epochs on the original 55,000 teacher-training IDs, epsilon 0.03, equal clean and attacked cross-entropy, Adam 0.0001. No test-based checkpoint selection occurs. Adult uses a seeded stratified 70/30 split, training-only imputation/encoding/scaling, and Logistic Regression. Sex/race are excluded from predictors. Intersectional training reweighting uses group metadata offline; predictions do not require these fields. Evaluation reports each sex and race group separately. NaN TPR/FPR means no relevant denominator.

Project hardening is separate: `python -m project.src.hardening`. It uses locally available authorized audio only. Evidence and limitations are in `project/results/hardening`; no audio downloads or full-dataset claims.

Open `robustness.ipynb` for the six manual sections and saved outputs. `report.md` summarizes measured trade-offs; `model_card.md` records intended use and limitations. Optional bit-flip analysis is not included.
