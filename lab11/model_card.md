# Model card

Intended use: educational robustness and fairness experiments, not production decisions.

Image model: Fashion-MNIST CNN from Lab 07, read-only baseline; adversarially fine-tuned copy stored here. Data: official cached Fashion-MNIST, disjoint teacher-training and official test sets. Input is grayscale clothing images. Metrics: accuracy under noise, blur, brightness and FGSM; clean-versus-attacked trade-off. A defence against FGSM is not evidence of security against stronger, adaptive or physical attacks. Gaussian blur sigma is the operational blur-radius interpretation.

Adult model: Logistic Regression predicting the dataset income class. Sex and race are omitted from input features; offline reweighting uses training group metadata as a mitigation. Other variables may remain proxies for sensitive attributes. Reported parity and equalized-odds gaps describe group differences, not proof of fairness or discrimination. Small groups have noisy rates. Income prediction must not be used here to make employment, credit or eligibility decisions. Historical labels may reflect social inequalities; the dataset is not a representative current population.

All preprocessing is fitted on training data. Test labels measure outcomes and do not determine the mitigation. Exact measured results and trade-offs are in report.md and results/*.csv. Raw personal records are not added to this lab. Do not log identifiable records in a deployed system.
