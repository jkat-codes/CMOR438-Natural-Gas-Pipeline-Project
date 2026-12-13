# Cost Regression

**Notebook:** [`02_cost_regression.ipynb`](02_cost_regression.ipynb)

**Question:** From what an operator knows at first report, how well can we
estimate a gas distribution incident's eventual total cost?

**Data:** The same 1,391 final PHMSA reports and time-based split as the
cause-classification notebook (train 2010–2019, validation 2020–2021, test
2022–2026). Target: `log(1 + PRPTY)`, total cost on a log scale.

## Algorithms (all from `dsm_project`)

| Section | Algorithm | Class |
|---|---|---|
| 5 | Linear regression (OLS) and ridge regression | `LinearRegression` |
| 6 | Regression tree (CART) | `DecisionTreeRegressor` |
| 7 | Random forest | `RandomForestRegressor` |
| 8 | Gradient boosting | `GradientBoostingRegressor` |

Section 4 states which code is student-authored and which is library code, and
verifies the student models against scikit-learn on this dataset.

## Main results

- Primary metric: RMSE on the log-cost scale.
- Linear regression could not beat predicting the median, even with ridge
  shrinkage; tree-based models could.
- Best on validation: random forest (RMSE about 1.82 vs 1.98 for the median
  baseline), ahead of gradient boosting and a depth-3 tree.
- On the untouched test window the forest improves RMSE over the median
  baseline by about 0.25 (95% bootstrap interval roughly 0.11–0.40), meeting
  the product contract's promotion rule. Half its estimates are within a
  factor of about 2.6 of the actual cost.
- Costs are not inflation-adjusted and rise over time, so the model
  systematically under-estimates recent incidents.

## Running it

From the repository root, after `uv sync`:

```bash
uv run jupyter execute --inplace \
    notebooks/supervised_learning/Cost_Regression/02_cost_regression.ipynb
```

It runs in about a minute.
