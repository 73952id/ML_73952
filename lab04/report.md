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

The seeded 50-row worksheet is [review_50.csv](results/review_50.csv). It records 50 `pass` statuses; three sampled records contain missing values. These are stored review entries, separate from the automated schema result. Reruns preserve entries when source records are unchanged. Mariia Liutenko confirmed that she completed this manual review; the reviewer is recorded in the worksheet and validation report.

### Independent check of all 50 sampled rows

A separate assistant audit checked each of the 50 records against the official UCI adult.names dictionary, the manual's numeric ranges and the original cached Adult v2 record at its row ID. All 50 records match their source and pass the declared checks. Every education label agrees with its numeric code; the code reference is derived independently from all original source rows, because adult.names does not enumerate those codes.

Three rows have permitted missing values: 21063 and 18957 lack workclass/occupation; 20139 lacks native-country. The 4-hour week in row 3375 and 84-hour week in row 3136 are unusual but inside 1–99. Married/Own-child combinations in rows 23881 and 23288 are not dictionary contradictions: relationship describes household membership. Own-child is not restricted to minors by this dictionary.

Per-row checks and notes are in [review_50_audit.csv](results/review_50_audit.csv); sources, hashes, reviewer and summary are in [review_50_audit.json](results/review_50_audit.json). Reproduce with `python -m lab04.src.review_sample`. This audit is separate from Mariia's confirmed human-review entries, which were left unchanged. It does not verify actual personal income or real-world truth from demographic features.

Source: [UCI Adult dictionary](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names). Numeric ranges come from the supplied Lab 04 manual; the additional positive-weight constraint follows the source extraction condition fnlwgt > 1.

## 6. Reproducibility and limitations

`results/config.yaml` records settings, versions and hashes. `results/processed.sha256` matches the canonical `processed.csv`, containing cleaned, clipped and engineered rows before sparse encoding. Raw data and test records are checked to remain unchanged. The one-command invocation is in [README.md](README.md).

The historical dataset contains demographic biases and conflicting labels. Row-wise splitting does not guarantee separation of feature-identical records between train and test. Aggregate accuracy and F1 do not establish fairness or suitability for individual decisions. Source, license and privacy considerations are in [data_card.md](data_card.md); model details are in [model_card.md](model_card.md).
