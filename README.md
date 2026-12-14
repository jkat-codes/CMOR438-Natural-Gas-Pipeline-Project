# Gas Distribution Incidents: Cause, Cost, and Profiles

**Jasper Katalevsky · CMOR 438 / INDE 577 · Rice University · Fall 2026**

Machine learning on the federal incident reports that U.S. natural gas
distribution operators file with PHMSA. Ten learning algorithms are implemented
from scratch in a tested Python package (`dsm_project`) and used in three
case-study notebooks to answer three questions about those incidents.

> This is an independent student project built on public data. It is not
> affiliated with, endorsed by, or produced by PHMSA or the U.S. Department of
> Transportation.

## The questions

The Pipeline and Hazardous Materials Safety Administration (PHMSA) publishes a
report for every significant incident on U.S. gas distribution systems: the
pipe's material, age, and pressure, the part of the system involved, the
setting, the cause the operator assigned, and the estimated cost. The intended
user is a **pipeline-safety analyst** who triages new reports and looks for
recurring patterns across operators.

| Notebook                                                                       | Question                                                                                             | Algorithms                                                                                         |
| ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| [01 Cause classification](notebooks/supervised_learning/Cause_Classification/) | From what is known when an incident is first reported, which of 8 cause categories best explains it? | Logistic regression, k-nearest neighbors, classification tree, random forest, neural network (MLP) |
| [02 Cost regression](notebooks/supervised_learning/Cost_Regression/)           | How expensive is an incident likely to be?                                                           | Linear regression (OLS and ridge), regression tree, random forest, gradient boosting               |
| [03 Incident profiles](notebooks/unsupervised_learning/Incident_Profiles/)     | Do incidents fall into recurring profiles of pipe, pressure, and setting, and which fit none?        | PCA, k-means, DBSCAN                                                                               |

Each notebook follows the same story: question and decision, data contract,
purposeful exploration, mathematics, which code is student-written versus
library code, verification against a trusted reference, evaluation design,
results with uncertainty, failure analysis, and a promotion decision. Each
notebook folder has a README with a short summary.

## Main results

All models are selected on the validation years and evaluated **once** on the
held-out test years (2022–2026). A model is promoted only if it beats the best
baseline and the 95% bootstrap interval for the improvement excludes zero.

- **Cause classification.** Class-weighted logistic regression is best on
  validation (balanced accuracy 0.46 against about 0.13 for baselines). On the
  test years it reaches **0.45** (95% CI 0.37–0.56). Promoted for triage support.
  Most of its signal comes from the type of release; without it, balanced
  accuracy falls to 0.31.
- **Cost regression.** A random forest is best on validation. On the test years
  its RMSE on the log-cost scale is **1.60** against 1.85 for the median
  baseline (improvement 0.25, 95% CI 0.11–0.40). Promoted, with the caveat that
  predictions are rough (an RMSE of 1.6 on the log scale is a factor of about
  five) and systematically low for recent years, since costs are not adjusted
  for inflation.
- **Incident profiles.** Seven principal components keep 80% of the variance.
  k-means finds four stable profiles (buried mains and services, meter sets and
  risers, high-pressure steel and stations, mains at crossings) that differ
  clearly in cause mix, not in cost, and persist after 2019. DBSCAN flags about
  5% of incidents as rare configurations, mainly deep, high-pressure steel mains
  and crossings.

The models support an analyst's review. They must not be used to assign fault,
replace an investigation, or drive enforcement.

## Data

- **Source:** PHMSA gas distribution incident data, January 2010 to present,
  file `incident_gas_distribution_jan2010_present.txt`, from the
  [PHMSA pipeline incident data page](https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data).
- **Retrieved:** Oct. 6th, 2026
- **License:** U.S. federal government work, public domain.
- **Size:** 1,592 reports × 468 columns (January 2010 to July 2026). After
  keeping final reports of natural gas incidents, 1,391 reports remain.
- **Split by time:** train 2010–2019 (977 reports), validation 2020–2021 (189),
  test 2022–2026 (225). Preprocessing is fitted on the training years only.

What is committed:

| Path              | Contents                                                                                                                                                                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/local/`     | The raw PHMSA file. **Not committed**; download it here to re-run acquisition.                                                                                                                                      |
| `data/processed/` | The cleaned dataset (`gas_distribution_incidents.parquet`), its manifest, and logs of every removed row, dropped column, and changed value. Committed, so the case-study notebooks and CI run without the raw file. |
| `data/fixtures/`  | A 14-row synthetic fixture for adapter tests.                                                                                                                                                                       |

[`notebooks/00-acquisition.ipynb`](notebooks/00-acquisition.ipynb) turns the raw
file into the processed dataset. Known quirks (a 2020 form revision, non-final
reports, placeholder values) and the leakage audit are documented in
[`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).

## Installation and use

Requires [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). From
the repository root:

```bash
git clone https://github.com/jkat-codes/CMOR438-Natural-Gas-Pipeline-Project.git
cd CMOR438-Natural-Gas-Pipeline-Project
uv sync --locked                          # exact, locked environment (Python 3.12)
uv run python scripts/setup_project.py    # registers the "DSM Project" Jupyter kernel
```

Run the checks that CI runs:

```bash
uv run ruff check src tests scripts
uv run pytest -q
```

Run a notebook from the command line, or open it in VS Code or Jupyter and
select the **DSM Project** kernel:

```bash
uv run jupyter execute --inplace \
    notebooks/supervised_learning/Cause_Classification/01_cause_classification.ipynb
```

The three case-study notebooks take about 1 minute, 1 minute, and 10 seconds.

Using the package directly:

```python
from dsm_project import KMeans, LogisticRegression, PCA

model = LogisticRegression(alpha=0.01, class_weight="balanced").fit(X_train, y_train)
probabilities = model.predict_proba(X_valid)

scores = PCA(n_components=7).fit_transform(X_train)
profiles = KMeans(n_clusters=4, random_state=438).fit(scores).labels_
```

Every estimator follows the scikit-learn interface (`fit`, then `predict`,
`predict_proba`, or `transform`), so it works with scikit-learn metrics and
utilities.

## The package

All learning algorithms are written from scratch in NumPy under
[`src/dsm_project/algorithms/student/`](src/dsm_project/algorithms/student/).
Each one documents its mathematics, validates its inputs, refuses to predict
before fitting, controls randomness through `random_state`, and is tested
against hand-checkable cases and against scikit-learn.

| Algorithm                                        | Classes                                           | File                                         | Notebook |
| ------------------------------------------------ | ------------------------------------------------- | -------------------------------------------- | -------- |
| Linear regression (OLS, ridge, gradient descent) | `LinearRegression`                                | `supervised_learning/linear_regression.py`   | 02       |
| Logistic regression (softmax)                    | `LogisticRegression`                              | `supervised_learning/logistic_regression.py` | 01       |
| k-nearest neighbors                              | `KNNClassifier`, `KNNRegressor`                   | `supervised_learning/knn.py`                 | 01       |
| CART decision trees                              | `DecisionTreeClassifier`, `DecisionTreeRegressor` | `supervised_learning/decision_tree.py`       | 01, 02   |
| Random forest                                    | `RandomForestClassifier`, `RandomForestRegressor` | `supervised_learning/random_forest.py`       | 01, 02   |
| Gradient boosting                                | `GradientBoostingRegressor`                       | `supervised_learning/gradient_boosting.py`   | 02       |
| Neural network (multilayer perceptron)           | `MLPClassifier`, `MLPRegressor`                   | `supervised_learning/mlp.py`                 | 01       |
| Principal component analysis                     | `PCA`                                             | `unsupervised_learning/pca.py`               | 03       |
| k-means                                          | `KMeans`                                          | `unsupervised_learning/kmeans.py`            | 03       |
| DBSCAN                                           | `DBSCAN`                                          | `unsupervised_learning/dbscan.py`            | 03       |

`KNNRegressor` and `MLPRegressor` are implemented and tested but not used in a
notebook. All classes are importable from the top level
(`from dsm_project import ...`) and registered by name in
[`algorithms/registry.py`](src/dsm_project/algorithms/registry.py).

Supporting project code, also written for this project:

| Module                              | Purpose                                                                                                                                         |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/phmsa.py`                     | Loads the processed data, applies the row scope, adds derived timing features and `log_cost`, and defines which columns may be used as features |
| `data/splits.py`                    | Time-based train / validation / test split from the configuration                                                                               |
| `data/preprocessing.py`             | Imputation with missing-value indicators, scaling, and one-hot encoding, fitted on training data only                                           |
| `evaluation/bootstrap.py`           | Bootstrap confidence intervals for any metric or difference of metrics                                                                          |
| `algorithms/student/_validation.py` | Shared input validation for every estimator                                                                                                     |

**What is library code.** scikit-learn is used for three things only, and is
labeled as such wherever it appears: the imputer, scaler, and one-hot encoder
inside `FeaturePreprocessor`; evaluation metrics (balanced accuracy, RMSE,
silhouette, adjusted Rand index); and reference models in the tests and the
notebooks' verification sections, against which the student algorithms are
compared. No scikit-learn model is used to produce a reported result.

## Tests and continuous integration

The test suite (`tests/`, pytest) has one file per algorithm plus files for the
adapter, split, preprocessing, bootstrap, and notebooks. Algorithm tests cover
hand-checkable examples, agreement with scikit-learn, reproducibility, edge
cases (a single class, constant features, ties), and invalid inputs.

GitHub Actions ([`quality.yml`](.github/workflows/quality.yml)) runs on every
pull request and push to `main`: locked install, ruff, package build, the full
test suite (including running all three case-study notebooks from a clean
kernel), and a smoke test.

## Repository map

| Location               | Contents                                                      |
| ---------------------- | ------------------------------------------------------------- |
| `src/dsm_project/`     | The package: algorithms, data, preprocessing, evaluation      |
| `tests/`               | Unit, differential (against scikit-learn), and notebook tests |
| `notebooks/`           | Acquisition notebook and the three case studies               |
| `configs/student.toml` | Data source, row scope, and split dates                       |
| `data/`                | Processed data, logs, and test fixture (see above)            |
| `docs/`                | Product contract, dataset card, model card, scope decision    |

**Template material.** The repository started from the course's final-project
template. These parts come from the template and are not this project's work:
`examples/` (the instructor's reference notebooks),
`notebooks/00-guided-case-study-template.ipynb`, the guidance files
(`ASSIGNMENT.md`, `START_HERE.md`, `STUDENT_IMPLEMENTATION_GUIDE.md`,
`PROJECT_CHECKLIST.md`, `MILESTONES.md`), `algorithms/linear.py` and
`algorithms/baselines.py`, and the `service/`, `monitoring/`, `artifacts/`, and
`experiments/` packages with the Docker files. They are kept because the
template's own tests check for them.

**Out of scope.** The template's prediction API, monitoring, artifact bundle,
and Docker deployment are not part of this project, by a scope decision made on
27 November 2026 because they are not in the final grading rubric. See
[`docs/PRODUCT_CONTRACT.md`](docs/PRODUCT_CONTRACT.md).

## Limitations

- Causes are assigned by operators and can be revised; the 8 categories are coarse.
- Costs are operator estimates, not adjusted for inflation, and skewed; models
  predict log cost, and errors in dollars are large.
- The report form changed in 2020, so later years record some fields
  differently from the training years.
- About 1,400 reports over 16 years is small for 8 classes; some causes have
  only a few dozen training examples.
- Profiles depend on the chosen features; DBSCAN "unusual" means rare, not dangerous.

## AI assistance

This project was developed with help from Claude (Anthropic) for design
discussion, explanations, debugging, and drafting code, tests, and
documentation. All code was reviewed, run, and tested by the author, who is
responsible for its content.

## License

[MIT](LICENSE), inherited from the course template. The PHMSA data is a U.S. government work in the public domain.
