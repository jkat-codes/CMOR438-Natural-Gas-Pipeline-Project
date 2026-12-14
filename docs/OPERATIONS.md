# Operations

The template's prediction service, monitoring, and deployment are out of scope
for this project ([ADR 0002](decisions/0002-scope-revision.md)), so there are no
service objectives, alerts, or rollback procedures. This page covers what does
need operating: reproducing the results and refreshing the data.

## Reproducing the results

From a fresh clone:

```bash
uv sync --locked
uv run python scripts/setup_project.py
uv run ruff check src tests scripts
uv run pytest -q
```

`pytest` runs the package tests and executes the three case-study notebooks
from a clean kernel. CI (`.github/workflows/quality.yml`) runs the same steps on
every pull request and push to `main`.

## Refreshing the data

PHMSA updates the incident file over time. To use a newer version:

1. Download `incident_gas_distribution_jan2010_present.txt` into `data/local/`.
2. Record its checksum with `shasum -a 256 data/local/incident_gas_distribution_jan2010_present.txt`.
3. Update `EXPECTED_SHAPE` in `notebooks/00-acquisition.ipynb` if the row count
   changed, then run it. It validates the raw table and rewrites
   `data/processed/` with new removal and change logs.
4. Update the retrieval date and checksum in
   [`DATASET_CARD.md`](DATASET_CARD.md) and the `source` line of
   `configs/student.toml`.
5. Re-run the case-study notebooks and compare against the
   [model card](MODEL_CARD.md).

## Checks after a refresh

These replace runtime monitoring:

- **Scope:** the number of in-scope reports per year, and the share of non-final
  reports in recent years.
- **Schema:** new or renamed columns (the 2020 form revision is the precedent).
- **Cause mix:** class shares in the newest years against 2010–2019.
- **Cost level:** median log cost per year. The model card documents an upward
  trend that the cost model does not capture.
- **Profiles:** the share of new reports assigned to each k-means profile, and
  the DBSCAN noise share.

If any of these moves materially, re-run selection on the validation window
before relying on the promoted models again.

## Defects

Bugs are reported as GitHub issues (templates in `.github/ISSUE_TEMPLATE/`) and
fixed on a branch with a pull request that links the issue and passes CI.
