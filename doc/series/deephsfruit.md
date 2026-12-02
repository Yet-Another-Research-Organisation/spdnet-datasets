<!-- covariance-series page: written by hand (not by write_sections.py: statistics of the raw cubes) -->
# DeepHS-Fruit covariance series

{class}`~spdnet_datasets.series.CovarianceSeries` cuts each fruit cube of
{doc}`DeepHS-Fruit </datasets/deephsfruit>` into a series of covariance tokens. How the series
are built: {doc}`/guide/series`; every dataset with series: {doc}`index`.

## What a token is

The modes and their defaults come from the registry; the first one is the default.

```{series-table} deephsfruit
```

Built by name, the loader is in `classification_mode="ripeness"` (the R2
cache: 3 states). The fruit is read from the ENVI sources (`DeepHSFruitDataset.structured_raw`,
224 bands, Otsu mask on the 760-880 nm mean as `real.series.deephs_series`), cropped to its
bounding box; quadrants are halves of the box. `spectral`: windows of 16 bands at step 8
(50 % overlap); `spatio_spectral`: 4 quadrants times windows of 32 bands side by side.
The cropped boxes measure 250 × 192 pixels (median; 51 × 49 to 611 × 281), the typical
sample of the tables and diagrams.

## Diagrams

How to read them: {ref}`series-diagrams`. Blue: variables of the covariance (p); orange:
observations of a token (n_t); green: the token axis (S) and the windows; the highlighted
token is filled, and a real sample is drawn on the front face.

### `spectral` (default)

```{dataset-figure} deephsfruit/series_spectral
```

### `spatio_spectral`

```{dataset-figure} deephsfruit/series_spatio_spectral
```

## Overlap

Share of a window shared with the next one, per cut axis:

- `spectral`: C 50 %
- `spatio_spectral`: Ny 0 %, Nx 0 %, C 0 %

## Measured statistics

Measured on the real data (BERTHA, December 2026, loader computed from the raw cubes,
ripeness mode, VIS camera, default parameters of each mode, SCM, every sample: the 596
cubes of the three v2 annotation files; the loader excludes none and no token is masked).
Classes: 156 overripe, 300 perfect, 140 unripe; `by_fruit` split 356 / 120 / 120
(official split 384 / 72 / 140).

| Mode | Samples | S (max / median) | p | n_t (median, min) | n_t / p | SPD tokens | κ (5 / 50 / 95 %) |
|---|---|---|---|---|---|---|---|
| `spectral` | 596 | 27 / 27 | 16 | 35 078 (2 001) | 2 192.4 | 100.00 % | 6.6e+01 / 7.2e+03 / 7.9e+04 |
| `spatio_spectral` | 596 | 28 / 28 | 32 | 8 801 (326) | 275.0 | 100.00 % | 2.1e+02 / 1.7e+04 / 1.8e+05 |

Largest κ: 2.0e5 (`spectral`) and 4.2e5 (`spatio_spectral`). An earlier record counted 384
cubes: it came from the former precomputed covariances, which covered the
`train_only_labeled_v2` file only.

## Restrictions

- `spectral`, `spatio_spectral`: built by name, the loader gets
  `classification_mode="ripeness"`; it keeps its own estimator (SCM) for its single
  covariance.

## Known limits

On the ripeness task, no model of the transformer study beats the majority
class: the covariances do not carry this task (SPD transformer study, extended report of
2026-11-27, section E.4, R2).

## Usage

Every default can be overridden by name:

```python
from spdnet_datasets.series import CovarianceSeries, collate_series

series = CovarianceSeries("deephsfruit")
series = CovarianceSeries("deephsfruit", "spectral", band_window=32, band_step=16)  # windows of 32 bands
(tokens, mask), label = series[0]
```
