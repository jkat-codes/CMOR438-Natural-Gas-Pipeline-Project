# Incident Profiles

**Notebook:** [`03_incident_profiles.ipynb`](03_incident_profiles.ipynb)

**Question:** Do gas distribution incidents fall into a few recurring profiles of
pipe, pressure, and setting, and which incidents fit none of them?

**Data:** The same 1,391 final PHMSA reports as the supervised notebooks. Profiles
use ten pipe, system, pressure, and setting features; cause and cost are used only
afterwards, to describe the profiles. Everything is fitted on 2010–2019 and then
applied unchanged to 2020–2026.

## Algorithms (all from `dsm_project`)

| Section | Algorithm | Class |
|---|---|---|
| 5 | Principal component analysis | `PCA` |
| 6 | k-means clustering | `KMeans` |
| 7 | DBSCAN density-based clustering | `DBSCAN` |

Section 4 states which code is student-authored and which is library code, and
verifies all three methods against scikit-learn on this dataset (PCA to rounding
error; identical labels for k-means and DBSCAN).

## Main results

- Seven principal components keep 80% of the variance of 32 columns. The two
  main axes are buried pipe versus above-ground equipment, and operating pressure.
- k-means finds four stable profiles (silhouette 0.34, identical across random
  seeds): buried mains and services (50%), meter sets and risers (35%),
  high-pressure steel and stations (9%), and mains at crossings (5%).
- The profiles differ clearly in cause mix (meter sets: mostly "other outside
  force"; buried mains and crossings: mostly excavation damage; high-pressure
  systems: more equipment failure) but hardly at all in cost. They persist in
  2020–2026.
- DBSCAN flags about 5% of incidents as unusual configurations, mainly deep,
  high-pressure steel mains and crossings. They are rare, not more costly.

## Running it

From the repository root, after `uv sync`:

```bash
uv run jupyter execute --inplace \
    notebooks/unsupervised_learning/Incident_Profiles/03_incident_profiles.ipynb
```

It runs in under 15 seconds.
