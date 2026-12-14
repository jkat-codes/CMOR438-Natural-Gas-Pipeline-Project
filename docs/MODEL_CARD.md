# Model card

This card covers the three models promoted by the case-study notebooks. All
are fitted from scratch with the project package `dsm_project`; none is served
or deployed (see [`decisions/0002-scope-revision.md`](decisions/0002-scope-revision.md)).

## Model identity

| Item | Value |
| --- | --- |
| Source revision | Tag `v1.0.0` of this repository |
| Package | `dsm_project` 0.1.0, built from `src/`, environment locked in `uv.lock` |
| Training data | `data/processed/gas_distribution_incidents.parquet` (1,592 reports; 1,391 in scope), produced by `notebooks/00-acquisition.ipynb` from the PHMSA file identified by SHA-256 in [`DATASET_CARD.md`](DATASET_CARD.md) |
| Configuration | `configs/student.toml` (adapter, row scope, split dates); hyperparameters are set in each notebook |
| Randomness | `random_state=438` wherever a model is stochastic |

| Task | Promoted model | Settings | Notebook |
| --- | --- | --- | --- |
| Cause classification | `LogisticRegression` (multinomial, class-weighted) | `alpha=0.01`, `class_weight="balanced"` | `01_cause_classification.ipynb` |
| Cost regression | `RandomForestRegressor` | `n_estimators=100`, `max_features=0.3`, `min_samples_leaf=3` | `02_cost_regression.ipynb` |
| Incident profiles | `PCA` + `KMeans`, with `DBSCAN` as a review flag | 7 components; k = 4; eps = 2.0, min_samples = 10 | `03_incident_profiles.ipynb` |

## Intended use

- **User:** a pipeline-safety analyst reviewing incoming gas distribution
  incident reports across operators.
- **Supported decisions:** triage (which cause category is most likely; whether
  an incident is likely to be costly) and pattern review (recurring
  pipe-and-setting profiles, and rare configurations).
- **Population:** final PHMSA reports of natural gas distribution incidents
  above federal reporting thresholds, using only information available when an
  incident is first reported.
- **Prohibited uses:** assigning the cause of record, replacing an
  investigation, enforcement or penalties, ranking operators, or decisions made
  during an emergency. DBSCAN "unusual" flags mark rare configurations, not
  risk.

## Training and selection

- **Preprocessing** (`FeaturePreprocessor`, fitted on training rows only):
  median imputation with missing-value indicators and standardization for
  numeric features; a "missing" category and one-hot encoding (categories with
  fewer than 5 training reports grouped) for categorical features.
- **Split by incident time:** training 2010–2019 (977 reports), validation
  2020–2021 (189), test 2022–2026 (225).
- **Candidates:**
  - classification: logistic regression, k-nearest neighbors, classification
    tree, random forest, multilayer perceptron;
  - regression: ordinary least squares, ridge, regression tree, random forest,
    gradient boosting.

  Losing candidates and their validation scores are kept in the notebooks.
- **Baselines:** majority class and frequency-matched random guessing
  (classification); training mean and median of log cost (regression).
- **Selection metric:** balanced accuracy (classification); RMSE of
  `log(1 + cost)` (regression); silhouette and seed/bootstrap stability
  (clustering).
- **Promotion rule:** a model is promoted only if it beats the best baseline and
  the 95% bootstrap interval of the improvement excludes zero.
- **Final test:** after selection, each supervised model was refitted on
  2010–2021 and evaluated once on 2022–2026. The test window was first opened
  on 13 December 2026.

## Evaluation

| Task | Validation | Test (2022–2026, n = 225) | Baseline on test | Improvement (95% bootstrap CI) |
| --- | --- | --- | --- | --- |
| Cause: balanced accuracy | 0.458 | 0.452 (0.37–0.56) | 0.125 (majority) | 0.24–0.43 |
| Cost: RMSE of log cost | 1.820 | 1.597 | 1.850 (median) | 0.25 (0.11–0.40) |

- **Cause.** Without release type, validation balanced accuracy falls from 0.46
  to 0.31, so most of the signal is release type. Per-class recall and the
  confusion matrix are in notebook 01; rare causes have only 5–16 test reports,
  so their recall is uncertain.
- **Cost.** An RMSE of 1.6 on the log scale is a multiplicative error of about
  five; half of estimates are within a factor of about 2.6. Predictions are
  compressed toward the middle, and recent costs are under-estimated (mean test
  residual +0.63) because costs are not adjusted for inflation.
- **Profiles.** Seven components keep 80% of the variance. k = 4 has silhouette
  0.34, identical labels across random seeds, and bootstrap adjusted Rand index
  0.93. The profiles persist in 2020–2026 reports. DBSCAN marks 4.9% of training
  reports as noise.
- **Verification.** Each student algorithm matches scikit-learn on this data
  (notebook section "Student implementation and verification") and in
  `tests/`.

## Limitations and monitoring

- **Labels:** causes are operator-assigned and coarse; the model learns what
  operators report.
- **Drift:** the 2020 form revision, the rising cost level, and a shift in the
  cause mix toward excavation damage after 2019 all mean that performance on
  future reports may differ.
- **Small classes:** corrosion has 33 reports in scope; per-class results for
  rare causes are unstable.
- **Unsupported inputs:** non-final reports, commodities other than natural gas,
  and transmission or gathering pipelines.
- **Monitoring:** no live service exists, so there is no runtime monitoring.
  The checks to repeat when the PHMSA file is updated are listed in
  [`OPERATIONS.md`](OPERATIONS.md).
