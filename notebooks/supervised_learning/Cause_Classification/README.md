# Cause Classification

**Notebook:** [`01_cause_classification.ipynb`](01_cause_classification.ipynb)

**Question:** From what an operator knows at first report, can we predict which of
PHMSA's eight cause categories a gas distribution incident will be assigned?

**Data:** 1,391 final PHMSA gas distribution incident reports (natural gas or
unspecified commodity), 2010 to July 2026. Split by incident date: train
2010–2019 (977), validation 2020–2021 (189), test 2022–2026 (225).

## Algorithms (all from `dsm_project`)

| Section | Algorithm | Class |
|---|---|---|
| 6 | Softmax logistic regression | `LogisticRegression` |
| 7 | k-nearest neighbors | `KNNClassifier` |
| 8 | Classification tree (CART) | `DecisionTreeClassifier` |
| 9 | Random forest | `RandomForestClassifier` |
| 10 | Multilayer perceptron | `MLPClassifier` |

Section 5 states which code is student-authored and which is library code, and
verifies the student models against scikit-learn on this dataset.

## Main results

- Primary metric: balanced accuracy (random guessing = 0.125).
- Best on validation: class-weighted logistic regression (about 0.46), ahead of
  the MLP, random forest, tree, and kNN.
- Selected model on the untouched test window: balanced accuracy about 0.45,
  95% bootstrap interval roughly 0.37–0.56; it meets the product contract's
  promotion rule and is promoted as the cause model.
- Release type carries much of the signal: removing it lowers validation
  balanced accuracy from about 0.46 to 0.31.

## Running it

From the repository root, after `uv sync`:

```bash
uv run jupyter execute --inplace \
    notebooks/supervised_learning/Cause_Classification/01_cause_classification.ipynb
```

It runs in about a minute and reads `data/processed/gas_distribution_incidents.parquet`
through `configs/student.toml`.
