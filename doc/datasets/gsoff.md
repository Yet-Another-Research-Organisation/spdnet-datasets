# GSOFF

```{list-table}
:stub-columns: 1

* - Domain
  - hyperspectral imaging (HSI), airborne, tree species
* - Task(s)
  - fine classification (12 classes, `code 1` to `code 12`)
* - Covariance
  - 63×63 (one band in two of 125), n = 225 pixels of a 15×15 window (n / 2p = 1.79)
* - Outputs
  - cov · mean · raw (15 × 15 × 63)
* - Samples
  - 1 249 windows, none discarded
* - Splits
  - `spatial` = `recommended` (96-pixel blocks, fold 0: 739 / 250 / 255) · `random` (sample-level 70 / 10 / 20, ignores the groups, see {doc}`/guide/splits`)
* - Module
  - `spdnet_datasets.hyperspectral.gsoff` (`fetch_gsoff`, `GSOFFDataset`, registry name `gsoff`)
```

```{dataset-preview} gsoff
```

## Description and source

GSOFF (Gaofeng State Owned Forest Farm) is an airborne
hyperspectral scene with a ground truth (GT) of tree species. The local copy
comes from the code repository of a 3D convolutional network for tree species
classification:
<https://github.com/Bin-Zh/Three-dimensional-convolutional-neural-network-model-for-tree-species-classification-using-airborne->.
The repository's README links to a Baidu Pan download. The GT raster was
produced from the polygons `tree_species.shp` by the repository's script
`1vector2raster.py`.

```{warning}
**Provenance and licence unknown.** No reference paper, licence, sensor
description, wavelengths or class names could be found. The attribute table of
the shapefile (`.dbf`) is missing, so classes are only known as codes 1 to 12.
The acquisition date is unknown as well. Do not redistribute the data, and
cite the repository above if you publish results.
```

- Scene: `source/data/testarea2_new/sg_quac_test2.tif`, 572 × 906 pixels × 125
  bands, float32. QUAC stands for QUick Atmospheric Correction. The scene is in
  a local metric frame with no EPSG (European Petroleum Survey Group) code. The atlas fiche says 570 × 906; the
  file is 572 × 906.
- GT: `sg_quac_test2_gt.tif`, 572 × 906 uint8, codes 1 to 12, 0 = unlabelled
  (213 700 labelled pixels).
- The dataset folder also holds 1 106 prepared 16 × 16 windows
  (`gaofeng_windows_*.npy`). This loader does not use them: it recomputes
  15 × 15 windows from the scene.

## Getting the data

Manual. The authors' repository
(<https://github.com/Bin-Zh/Three-dimensional-convolutional-neural-network-model-for-tree-species-classification-using-airborne->)
links to a Baidu Pan folder (<https://pan.baidu.com/s/1MW8Wz3_I7xf_5isV8osS9A>,
code `77ws`; Baidu account needed, licence not stated, no checksum). Its content
was not compared with the local copy: if the scene cannot be obtained there,
contact the maintainer of this package. Without a local copy, `fetch_gsoff()`
opens the repository page and raises `ManualDownloadRequired`; then pass a zip or
a folder holding `data/testarea2_new/sg_quac_test2.tif` and its `_gt.tif`:

```python
fetch_gsoff(archive="~/Downloads/gsoff")
```

## Raw data

The raw output is the 15 × 15 × 63 window that the covariance is computed on.
The figure shows the band-mean image of four windows.

```{dataset-figure} gsoff/raw_samples
```

## Classes

Twelve codes, highly imbalanced: `code 1` has 355 windows and `code 12` has 5.
The counts are `code 1` 355, `code 2` 42, `code 3` 44, `code 4` 87, `code 5`
229, `code 6` 99, `code 7` 29, `code 8` 67, `code 9` 77, `code 10` 122,
`code 11` 93 and `code 12` 5. The first figure gives the counts per part of
the spatial split. The second figure gives the mean spectrum of the first 8
classes (in alphabetical order of their names).

```{dataset-figure} gsoff/class_hist
```

```{dataset-figure} gsoff/class_means
```

## Covariance construction

The construction follows the original preprocessing script; the window size is
15 instead of 16:

1. **Windows**: for each class, every grid of step 15 with an offset in
   [0, 15)² is scanned. A window is *pure* for a class when at least 80 % of
   its labelled pixels belong to that class (`threshold=0.8`). The offset that
   yields the most pure windows of the class is kept. Windows of different
   classes may therefore overlap. With `window=16` the same function gives
   back exactly the 1 106 prepared windows, at the same positions (tested).
2. **Bands**: one in two (`band_step=2`), so p = 63. With `band_step=1`
   (p = 125), a 15 × 15 window has n = 225 < 2p = 250, and the loader raises
   `InsufficientSamplesError` before computing anything.
3. **Observations**: the non-zero, finite pixels of the window. Windows with
   fewer than 2p of them would be discarded and counted
   (`info["excluded_n_lt_2p"]`): none are, because every window has 225 pixels.
4. **Estimator**: `estimator="scm"` by default, the sample covariance matrix
   (SCM) of the centred pixels. `"ledoit_wolf"`, `"tyler"` and `"student"` are
   also available. With n / p ≈ 3.6, the SCM is poorly conditioned; consider
   Ledoit–Wolf shrinkage.
5. **Normalisation**: with `normalize=True` (the default), the covariances are
   multiplied by a scalar fitted on the training part of `split`, so that the
   geometric mean of their eigenvalues is 1. The cache keeps the unscaled
   matrices. Means and raw windows are multiplied by √s.

```{dataset-figure} gsoff/cov_samples
```

```{dataset-figure} gsoff/eigen_spectrum
```

## Splits

No paper is known, so there is no official split. The loader proposes a
spatial split, as recommended in the dataset atlas:

- The 96 × 96-pixel blocks of the scene (50 non-empty blocks) are the groups
  of a `StratifiedGroupKFold(5)` (seed 0). Test = fold `fold`, validation =
  fold `fold + 1` and train = the three other folds.
- Validation and test windows that overlap a training window are removed, and
  so are test windows that overlap a validation window. Overlap means a
  Chebyshev distance < 15 between top-left corners.
- With `fold=0`: 739 train, 250 validation and 255 test windows, with 5
  windows removed by the buffer. `code 12` is absent from validation and test,
  and `code 7` is absent from validation.

```{dataset-figure} gsoff/split_schema
```

## Leakage risks and measures

| Risk | Measure | Residual |
|---|---|---|
| overlapping windows (classes of the same location can overlap) | windows of val/test overlapping train (or test overlapping val) are removed; checked by the real-data test | none |
| spatial autocorrelation between neighbouring windows | groups = 96-pixel blocks, never split | windows on both sides of a block border remain close |
| random split of windows | not offered | none |
| rare classes | stratification over blocks | `code 12` (5 windows) absent from val and test at fold 0 |

## Supported tasks

- `task="fine"`: the 12 codes. There is no coarse map (`task="coarse"`
  raises an error), because the class names are unknown.
- `drop_classes=["code 12"]`, `merge_classes={...}`, `classes=[...]` and
  `max_classes` restrict or regroup the classes.
- `balance="undersample"`, `"oversample"` or `"weights"` acts on the training
  part only.

## Usage

```python
from spdnet_datasets.hyperspectral.gsoff import GSOFFDataset, fetch_gsoff

ds = GSOFFDataset()                               # all 1 249 windows, ds.splits["spatial"]
train = GSOFFDataset(subset="train", estimator="ledoit_wolf")
bunch = fetch_gsoff(keep="keep_covariance")       # arrays only (covariances, labels, splits)
```

Through the manager: `{"name": "gsoff", "split": "recommended", ...}`.

## Migration notes

- The 15 × 15 windows recomputed from the scene replace the prepared 16 × 16
  windows: 1 249 windows instead of 1 106 (new reference counts, which differ
  from the atlas fiche).
- `GSOffDataset` is kept as an alias of `GSOFFDataset`.
- `split=` now names a split (`"recommended"`, `"spatial"`); the former
  `split="train"` raises an error. Use `subset="train"` instead. `subset=None`
  (the default) keeps every sample.
- The estimator is chosen with `estimator=`. A former keyword such as
  `cov_method="ledoit_wolf"` is silently absorbed by `**kwargs` and gives the
  SCM.

<!-- covariance-series: generated section, edit write_sections.py -->
## Covariance series

{class}`~spdnet_datasets.series.CovarianceSeries` cuts each window into a series of
covariance tokens (see {doc}`/guide/series` and {doc}`series_overview`). The modes and
their defaults come from the registry; the first one is the default.

```{series-table} gsoff
```

The bands are those of the loader (one band in `band_step = 2`: 63 bands); pass
`loader_kwargs={"band_step": 1}` for all 125. Background pixels (all zero) are dropped from
the observations of every token.

```{dataset-figure} gsoff/series_spectral
```

```{dataset-figure} gsoff/series_spatial
```

```{dataset-figure} gsoff/series_spatio_spectral
```

Measured on the real data (BERTHA, November 2026, default parameters of each mode,
`describe()`): number of samples, tokens per series, observations per token among the
unmasked tokens, fraction of SPD (unmasked) tokens and condition number κ of the unmasked
tokens.

| Mode | Samples | S (max / median) | p | n_t (median, min) | n_t / p | SPD tokens | κ (5 / 50 / 95 %) |
|---|---|---|---|---|---|---|---|
| `spectral` | 1 249 | 7 / 7 | 16 | 225 (225) | 14.1 | 100.00 % | 3.9e+02 / 2.9e+03 / 8.8e+04 |
| `spatial` | 1 249 | 9 / 9 | 16 | 64 (64) | 4.0 | 100.00 % | 3.3e+03 / 1.0e+04 / 3.2e+04 |
| `spatio_spectral` | 1 249 | 16 / 16 | 16 | 64 (64) | 4.0 | 100.00 % | 4.3e+02 / 3.8e+03 / 2.7e+04 |

Every default can be overridden by name:

```python
from spdnet_datasets.series import CovarianceSeries, collate_series

series = CovarianceSeries("gsoff")
series = CovarianceSeries("gsoff", "spectral", band_window=21, band_step=21)  # 3 windows of 21 bands
(tokens, mask), label = series[0]
```
<!-- /covariance-series -->

## How to cite

````{admonition} If you use this dataset in a publication, cite
:class: tip

```{include} _cite/gsoff.md
```
````
