# Lab 04: Data pipeline and quality

## 1. Problem and ingestion

Predict whether income exceeds $50,000 using 14 Adult census features. Success is measured with accuracy and F1 for the positive `>50K` class. Constraints are reproducibility and no preprocessing leakage. The complete problem definition and executable steps remain in [data_pipeline.ipynb](data_pipeline.ipynb).

Adult version 2 from OpenML contains 48,842 rows and 15 columns including the target. Validation and cleaning operate on a copy; ingestion leaves the original data unchanged.

## 2. Validation

The schema checks integer-valued numeric columns, categorical domains and ranges: age 17Ã¢â‚¬â€œ90, hours per week 1Ã¢â‚¬â€œ99, capital gain 0Ã¢â‚¬â€œ99,999 and capital loss 0Ã¢â‚¬â€œ4,356. Missing values and `?` are recorded separately rather than silently dropping rows.

The saved run found no type, category or range violations. Missing values occurred in workclass (2,799), occupation (2,809) and native-country (857). Details are in [validation_report.json](results/validation_report.json) and [violations.csv](results/violations.csv).

## 3. Cleaning and transformation

A stratified 70/30 split with seed 42 produces 34,189 training and 14,653 test rows. Removing 24 exact complete-row duplicates from training leaves 34,165 rows. Test records are retained.

Numeric medians, categorical modes, numeric 1st/99th percentile bounds, scaling and categorical encoding are fitted on training only. The fitted engineered preprocessor is saved in `results/preprocessor.joblib`.

## 4. Derived features and evaluation

After imputation and clipping, calculate `capital_net = capital-gain - capital-loss` and `hours_per_age = hours-per-week / (age - 16)`. The reusable transformer is in [src/transforms.py](src/transforms.py).

Both variants use Logistic Regression with `lbfgs`, `max_iter=3000` and seed 42. Both fits converged.

| Features | Test accuracy | Test F1 | Solver iterations |
|---|---:|---:|---:|
| Original | 0.853955 | 0.660102 | 61 |
| With two derived features | 0.857777 | 0.669626 | 75 |

The derived features improve accuracy by about 0.38 percentage points and F1 by 0.0095 on this split. This is a single-split comparison, not a significance claim or attribution to either feature separately. Exact scores are in [metrics.csv](results/metrics.csv).

## 5. Label quality

The duplicate-feature audit found five groups with conflicting income labels, containing ten rows. They are retained and listed in [label_conflicts.csv](results/label_conflicts.csv).

**Manual review completed by me.** The 50 sampled records and recorded review entries are in [review_50.csv](results/review_50.csv).

All 50 rows are marked `pass`. No impossible values were identified under the dictionary and manual constraints. Three rows contain allowed missing values: 21063 and 18957 lack workclass/occupation; 20139 lacks native-country. Education labels agree with their numeric codes. The 4-hour week in row 3375 and 84-hour week in row 3136 are inside the permitted 1–99 range. Married/Own-child combinations are not dictionary contradictions because relationship describes household membership.

The result concerns recorded values and declared constraints; personal income cannot be verified from demographic features alone. Technical dictionary-check evidence is retained in results/review_50_audit.csv and results/review_50_audit.json.

## 6. Reproducibility and limitations

`results/config.yaml` records settings, versions and hashes. `results/processed.sha256` matches the canonical `processed.csv`, containing cleaned, clipped and engineered rows before sparse encoding. Raw data and test records are checked to remain unchanged. The one-command invocation is in [README.md](README.md).

The historical dataset contains demographic biases and conflicting labels. Row-wise splitting does not guarantee separation of feature-identical records between train and test. Aggregate accuracy and F1 do not establish fairness or suitability for individual decisions. Source, license and privacy considerations are in [data_card.md](data_card.md); model details are in [model_card.md](model_card.md).
