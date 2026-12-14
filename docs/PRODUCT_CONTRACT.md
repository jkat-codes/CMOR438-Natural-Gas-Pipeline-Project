# Product contract

## Users and decisions

**Intended user.** A state pipeline-safety analyst who reviews incoming gas
distribution incident reports across many operators.

**Decisions supported.**

- _Triage:_ when a new incident is reported, estimate which cause category is
  most likely and how costly the incident is likely to be, so the analyst can
  prioritize follow-up and route the report to the right specialist.
- _Pattern review:_ identify recurring incident profiles (combinations of pipe
  material, age, pressure, system part, and setting) that may warrant
  attention across operators.

**Decisions this product must not automate.**

- Determining the cause of record for an incident. Cause is established by the
  operator's report and by investigation, not by this model.
- Enforcement, penalties, or any judgment about an operator's compliance.
- Ranking or scoring operators. Operator identity is deliberately excluded
  from model features.
- Emergency response. Predictions are for after-the-fact review, not for
  decisions made while an incident is in progress.

## Dataset suite

One dataset: PHMSA gas distribution incident reports, January 2010 to present.
Full details are in [`DATASET_CARD.md`](DATASET_CARD.md).

| Property           | Value                                                                                            |
| ------------------ | ------------------------------------------------------------------------------------------------ |
| Source             | PHMSA, U.S. Department of Transportation                                                         |
| License            | U.S. federal government public data                                                              |
| Observation unit   | One incident report                                                                              |
| Rows in scope      | 1,391 final reports involving natural gas (or unspecified commodity), from 1,592 total           |
| Time boundary      | Incidents from January 2010 to July 2026                                                         |
| Representativeness | Only incidents meeting federal reporting thresholds; operator-reported causes and cost estimates |

### Information boundary

Models may use only information that would be available when an incident is
first reported: what an operator would know at initial notification, before
any investigation.

| Allowed                                                                                               | Excluded                                                                                                                        |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Incident time (month, weekday, hour) and location (state, coordinates, location type, class location) | Calendar year as a feature, since the split is by time                                                                          |
| System part involved, pipe material, installation year, diameter, depth of cover, crossing type       | Operator ID and name (operator scoring is out of scope)                                                                         |
| Normal, maximum, and incident pressure                                                                | All cause-specific report sections (corrosion, excavation, vehicle, natural force, and so on); their presence reveals the cause |
| Release type (leak, rupture, mechanical puncture, other)                                              | Investigation findings, root cause, drug testing, investigation status                                                          |
| Ignition, explosion, injuries, fatalities, evacuations                                                | Any cost component, for the cost-regression task                                                                                |
|                                                                                                       | Narrative and free-text detail fields; contact and personal fields                                                              |

Release type is the strongest single signal for cause: 383 of 485 excavation
incidents are mechanical punctures. It is observable on site and so falls
inside the boundary, but the classification notebook reports results with and
without it so that the dependence is visible.

## Task-algorithm matrix

Every algorithm in the final rubric is implemented from scratch in
`src/dsm_project/algorithms/student/` and used in at least one notebook
(01 cause classification, 02 cost regression, 03 incident profiles).

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | Cost regression | Yes (OLS and ridge) | Linear baseline for log cost; ridge penalty because one-hot categorical features are collinear | Notebook 02 |
| Logistic regression | Cause classification | Yes | Multinomial (softmax) model gives class probabilities for 8 causes; class weighting for imbalance | Notebook 01 |
| Nearest neighbors | Cause classification | Yes | Tests whether similar incidents share a cause; requires scaled features. `KNNRegressor` is implemented and tested but not used | Notebook 01 |
| Support vector machines and kernels | — | Excluded | Not in the final rubric; logistic regression already provides a linear classifier ([ADR 0002](decisions/0002-scope-revision.md)) | — |
| Decision trees (CART) | Cause classification, cost regression | Yes | Handles mixed categorical and numeric features and interactions without scaling | Notebooks 01, 02 |
| Random forest | Cause classification, cost regression | Yes | Reduces the variance of single trees | Notebooks 01, 02 |
| Additional ensemble | Cost regression | Yes (gradient boosting) | Reduces bias by fitting shallow trees to residuals in sequence | Notebook 02 |
| Neural networks | Cause classification | Yes (multilayer perceptron) | Softmax output for cause; tests nonlinear structure. `MLPRegressor` is implemented and tested but not used | Notebook 01 |
| Dimensionality reduction | Incident profiles | Yes (PCA) | Summarizes correlated profile features before clustering and supports visualization | Notebook 03 |
| Clustering | Incident profiles | Yes (k-means, DBSCAN) | k-means groups incidents into compact profiles; DBSCAN finds dense groups and flags incidents in sparse regions | Notebook 03 |

## Evaluation contract

These boundaries and metrics are fixed before any model is fitted and before the
test set is opened.

**Partitions** (by incident year, in `configs/student.toml`):

| Role       | Years     | Reports |
| ---------- | --------- | ------- |
| Training   | 2010–2019 | 977     |
| Validation | 2020–2021 | 189     |
| Final test | 2022–2026 | 225     |

- All learned preprocessing (scaling, imputation, encoding vocabularies) is
  fitted on training rows only.
- Model and hyperparameter choices use the validation window only.
- After selection is frozen, the chosen models are refitted on 2010–2021 and
  the test window is evaluated once. The date it is opened is recorded in the
  model card.

**Cause classification**

- Primary metric: balanced accuracy, because the classes are imbalanced
  (excavation 35%, corrosion 2%).
- Also reported: macro-F1, per-class recall, confusion matrix, log loss.
- Baselines: majority class, and random guessing at training-set class
  frequencies.

**Cost regression**

- Target: `log(1 + PRPTY)`. Ten reports have zero cost.
- Primary metric: RMSE on the log scale. Also reported: MAE on the log scale,
  and the error expressed as a multiplicative factor on cost.
- Baselines: the mean and the median of training log cost.

**Incident profiles**

- PCA: explained variance.
- k-means: choose the number of clusters from silhouette score and stability
  across seeds and bootstrap resamples (adjusted Rand index).
- DBSCAN: choose the radius from the k-distance plot; report the noise share.
- Fitted on 2010–2019 and applied unchanged to 2020–2026 to check persistence.
- Cause and cost are used only to describe clusters after fitting, never to fit
  them.

**Uncertainty.** Bootstrap confidence intervals over test rows for every
reported metric, and variation across random seeds for stochastic models.

**Failure analysis.** Per-class recall and a release-type ablation for cause;
residuals by predicted cost and over time for cost; profile composition by
cause and over time for clustering.

**Promotion rule.** A model is promoted, meaning recommended for the analyst's
decision, only if it beats the best baseline on its primary metric and the 95%
bootstrap interval of the difference excludes zero. Otherwise the baseline is
recommended and the result is reported as negative. Results are in the
[model card](MODEL_CARD.md).

## System interfaces

| Component | Interface |
| --- | --- |
| Acquisition | `notebooks/00-acquisition.ipynb` turns the raw file in `data/local/` into `data/processed/` with removal and change logs |
| Data boundary | PHMSA adapter (`data/phmsa.py`) loads the processed file named in `configs/student.toml`, applies the row scope, and defines the allowed features; a synthetic fixture in `data/fixtures/` serves adapter tests |
| Split and preprocessing | `data/splits.py` (time-based split from the configuration) and `data/preprocessing.py` (fitted on training rows only) |
| Models | Student estimators in `algorithms/student/`, registered by name in `algorithms/registry.py` |
| Evaluation | `evaluation/bootstrap.py` for confidence intervals; scikit-learn metrics |
| Training and results | The case-study notebooks, executed by CI on every change |
| Artifact, prediction API, user interface, deployment, logs, rollback | **Out of scope** ([ADR 0002](decisions/0002-scope-revision.md)); the template's code for them is present but unused |

## Responsible-use boundary

- **Privacy.** The source data names the people who prepared each report. All
  contact and personal fields are dropped at ingestion and never committed,
  logged, or served.
- **Uncertainty.** Results are reported with bootstrap intervals, and the
  notebooks recommend presenting cause predictions as probabilities and cost
  estimates as ranges, never as a bare label or point estimate.
- **Label quality.** Causes are assigned by the reporting operator and include
  broad "other" categories. The model learns what operators report, which is
  not necessarily the true cause.
- **Coverage.** Only incidents above federal reporting thresholds are included,
  so the model says nothing about minor leaks. Performance may differ by
  region, operator size, and reporting period.
- **What a good result does not prove.** Accurate predictions do not establish
  that any feature causes incidents, and do not make the model fit to replace
  an investigation.
