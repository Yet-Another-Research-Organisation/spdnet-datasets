<!-- covariance-series page: written by hand (not by write_sections.py) -->
# HyperPistachio covariance series

{class}`~spdnet_datasets.series.CovarianceSeries` cuts each pistachio of
{doc}`HyperPistachio </datasets/hyperpistachio>` into a series of covariance tokens, the
patches of a vision transformer. How the series are built: {doc}`/guide/series`; every
dataset with series: {doc}`index`.

## What a token is

```{series-table} hyperpistachio
```

`inner_windows` (default): the windows of 32 × 32 pixels on a grid of step 16 that lie
entirely inside the nut, one band in 6 (`p = 77`, `n_t = 1 024`): the windows of
`unit="window"`, grouped by pistachio. The source is the cube cropped to the nut
(`HyperPistachioDataset.structured_raw`, crop aligned on multiples of 16 so that the grid is
the one of the frame); the crops measure 128 × 280 pixels (median; 91 × 223 to 178 × 316).
S depends on the size and shape of the nut: 20 to 71 tokens (median 49, 2 541 in all),
padded with masked tokens; it exceeds the S ≤ 32 rule of the other modes by design. The
table above counts the windows of a crop of 128 × 280 pixels filled by the nut; a real nut
keeps only the windows entirely inside it (the diagram draws those of a real nut).

## Diagrams

How to read them: {ref}`series-diagrams`. Blue: variables of the covariance (p); orange:
observations of a token (n_t); green: the token axis (S) and the windows; the highlighted
token is filled, and a real sample is drawn on the front face.

### `inner_windows` (default)

```{dataset-figure} hyperpistachio/series_inner_windows
```

## Overlap

Share of a window shared with the next one, per cut axis:

- `inner_windows`: Ny 50 %, Nx 50 % between neighbouring windows of the grid (step 16 for
  windows of 32); which windows are kept depends on the nut.

## Measured statistics

Measured on the real data (BERTHA, December 2026, default parameters, SCM, every sample:
the 52 nuts, 2 541 tokens; the loader excludes none and no token is masked).

| Mode | Samples | S (max / median) | p | n_t (median, min) | n_t / p | SPD tokens | κ (5 / 50 / 95 %) |
|---|---|---|---|---|---|---|---|
| `inner_windows` | 52 | 71 / 49 | 77 | 1 024 (1 024) | 13.3 | 100.00 % | 1.3e+03 / 8.9e+03 / 5.5e+04 |

S is at least 20; the largest κ is 2.3e5. Tasks and splits: `coarse` (18 nuts above the EU
limit of 8 µg/kg, 34 at most), recommended split `by_level` 30 / 10 / 12; `fine` (26
levels × 2 nuts), split `by_index` 26 / 0 / 26, without validation part.

## Restrictions

- `inner_windows`: built by name, the loader gets `unit="pistachio"`; defined for `task` in
  (`coarse`, `fine`) only: the regression task raises `ValueError` (the loader still gives
  its single covariances).

## Usage

```python
from spdnet_datasets.series import CovarianceSeries

series = CovarianceSeries("hyperpistachio")                         # (S, 77, 77), S = 20..71
series = CovarianceSeries("hyperpistachio", window=48, step=24, decimate=3)
```
