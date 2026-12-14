# ADR 0002: Scope revision after the final rubric

- Status: accepted; supersedes the task, notebook, and system parts of
  [ADR 0001](0001-project-scope.md)
- Date: 2026-11-27, updated 2026-12-13

## Context

ADR 0001 planned five notebooks, a linear SVM, k-means as the only clustering
method, and the template's full product system: a versioned model artifact, a
FastAPI prediction service with a browser client, structured monitoring logs,
and Docker deployment.

The final grading rubric (posted 2 December 2026) grades the from-scratch
package (linear and logistic regression, a neural network, k-nearest neighbors,
CART trees, random forests, one additional ensemble, PCA, k-means, and DBSCAN),
applied notebooks that use every one of them, package tests, CI, documentation,
data judgment, and Git practice. It does not include a prediction service,
monitoring, artifacts, or deployment. The deadline is 15 December 2026, and the
project is solo.

## Decision

- **Out of scope:** the artifact bundle, prediction API and client, monitoring,
  and Docker deployment. The template's code for them (`src/dsm_project/service/`,
  `monitoring/`, `artifacts/`, `experiments/`, `Dockerfile`, `compose.yaml`) is
  left unchanged, because the template's repository-contract test requires
  some of these files, and is not presented as project work.
- **Algorithms:** follow the rubric's list. Gradient boosting is the additional
  ensemble and DBSCAN is added; the linear SVM is dropped because the rubric
  does not require it.
- **Notebooks:** three case studies organized by question instead of five:
  cause classification (01), cost regression (02), and incident profiles (03).
  Data acquisition stays in `00-acquisition.ipynb`.
- **Unchanged:** the row scope, information boundary, time-based split,
  metrics, and promotion rule of ADR 0001 and the product contract. "Promoted"
  now means recommended for the analyst's decision, not deployed.

## Consequences

- Time goes to the graded parts: algorithm correctness, notebooks, and tests.
- The product contract's system-interface rows for the API, user interface,
  deployment, logs, and rollback are marked out of scope.
- The models exist only as code and notebook results; reproducing them means
  re-running the notebooks, which CI does on every change.
- A future version could serve the promoted models through the template's
  service code without changing the package.
