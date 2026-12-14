# Course package provenance

## Reviewed dependency

This project does not depend on a separately released course package. It was
created from the course's final-project template, and every dependency is a
public package from PyPI.

- Template: the CMOR 438 / INDE 577 final-project template, copied into the
  repository's initial commit (`248c264`).
- Lockfile: `uv.lock` at the release tag (`v1.0.0`) pins every dependency
  version.

## Shared components used

From the template, unchanged:

- configuration loading and data contracts (`config.py`, `contracts.py`), and
  the adapter registry (`data/registry.py`, extended to register the PHMSA
  adapter);
- the evaluation comparison table (`evaluation/comparison.py`);
- CI workflow, issue and pull-request templates, and the repository-contract
  and reference-notebook tests.

From third-party libraries:

- scikit-learn: imputer, scaler, and one-hot encoder inside
  `FeaturePreprocessor`; metrics; reference models for verification only;
- NumPy, pandas, matplotlib, nbformat, and nbclient.

## Local extensions

Written for this project, in `src/dsm_project/`:

- `data/phmsa.py`: the PHMSA adapter (row scope, derived features,
  feature boundary);
- `data/splits.py`: the time-based split;
- `data/preprocessing.py`: leakage-safe preprocessing;
- `evaluation/bootstrap.py`: bootstrap confidence intervals;
- `algorithms/student/`: all ten algorithms and their shared validation.

They belong here because they encode this dataset's scope and this project's
evaluation contract, or are the graded from-scratch implementations.

## Reproducibility statement

```bash
git clone https://github.com/jkat-codes/CMOR438-Natural-Gas-Pipeline-Project.git
cd CMOR438-Natural-Gas-Pipeline-Project
git checkout v1.0.0
uv sync --locked
uv run python scripts/setup_project.py
uv run pytest -q
```

`uv sync --locked` fails if `uv.lock` does not match `pyproject.toml`, so a
successful run uses exactly the recorded versions.
