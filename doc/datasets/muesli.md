# MUESLI

```{list-table}
:stub-columns: 1

* - Domain
  - hyperspectral imaging (HSI), airborne, agricultural land cover
* - Task(s)
  - fine classification: 24 classes (default, `class_set="fine"`) · 20 classes without the codes of unknown crop or management (`"fine_strict"`) · 7 classes of level 1 (`"level1"`)
* - Covariance
  - 32×32 (32 of the 394 useful bands), n = 64 pixels of an 8 × 8 window (n / 2p = 1); SCM of the pixels standardised per band
* - Outputs
  - cov · mean (32,) · raw (8, 8, 32)
* - Samples
  - 67 345 windows (`fine`), 59 773 (`fine_strict`), 68 174 (`level1`); 2 windows dropped (numerically singular)
* - Splits
  - `fold<k>` = `recommended` (4 folds of the 23 sampling sites; fold 0, `fine`: 31 774 / 17 497 / 18 074) · `random` (sample-level 70 / 10 / 20, ignores the groups, see {doc}`/guide/splits`)
* - Module
  - `spdnet_datasets.hyperspectral.muesli` (`fetch_muesli`, `MUESLIDataset`, registry name `muesli`)
```

```{dataset-preview} muesli
```

*Four 128 m crops of the mosaic in false colour (860 / 650 / 550 nm), each
centred on a pure 8 × 8 window (outlined) of one class.*

## Description and source

MUESLI is an airborne hyperspectral scene of an agricultural landscape in
south-west France, published on Zenodo by M. Fauvel (INRAE), D. Sheeren (INP
Toulouse) and A. Viallate (INRAE) for the MUESLI project
(doi:[10.5281/zenodo.5793191](https://doi.org/10.5281/zenodo.5793191),
CC BY 4.0, 2021). The record holds the hyperspectral tiles, a LiDAR survey
(digital terrain, surface and height models, slope, aspect) and a vector
ground truth of parcels. The sensor and the acquisition date are not given in
the record.

- Hyperspectral image: 2 m pixels, 438 bands from 414.7 to 2 523.5 nm. The
  first 154 bands are 3.64 nm apart (full width at half maximum 4.5 nm), the
  other 284 are 5.46 nm apart (6.25 nm), a VNIR (visible and near infrared) and
  a SWIR (short-wave infrared) range. Values are int16 reflectance × 10 000,
  nodata −10 000. Projection: Lambert-93 (EPSG:2154).
- Ground truth `gt.shp`: 2 970 polygons with 42 land-cover codes (`acronym`,
  `classes`), described in `classes.org` (three levels: crops, temporary and
  permanent meadows by management and species mix, wasteland, forest,
  hedgerows, others).
- The LiDAR rasters (`LiDAR_MUESLI.zip`, 1 m) are **not loaded**.

## Getting the data

Direct download, no account. Without a local copy, `fetch_muesli()` downloads
`Hyper_2m_Tiles.zip` (33.6 GB), the five `gt.*` files, `classes.org` and
`README.org` into `<cache_dir>/MUESLI/downloads/`, and checks the md5 sums of the
record. The 4 GB LiDAR archive is not downloaded. A local copy is a folder
with the files of the record, named `HYPERSPECTRAL/MUESLI` under the data
root:

```python
fetch_muesli(data_dir="/path/to/MUESLI")   # Hyper_2m_Tiles.zip, gt.shp, gt.shx, gt.dbf, gt.prj
```

The tiles are read inside the zip (GDAL `/vsizip/`), without extracting
33.6 GB. A folder `Hyper_2m_Tiles/` (the extracted archive) next to `gt.shp`
is read instead when it exists. The loader needs `rasterio` and `geopandas`
(`pip install 'spdnet-datasets[muesli]'`). Building the windows takes about one
minute on a workstation; the result is cached.

## Raw data

`Hyper_2m_Tiles.zip` holds 272 GeoTIFF tiles `tile_<col+1>_<row+1>.tif` of
512 × 512 pixels × 438 bands (int16, deflate) and the virtual mosaic
`mosaic.vrt` (12 800 × 7 680 pixels). The labelled polygons cover 6.4 % of the
mosaic. The raw output is the standardised 8 × 8 × 32 window the covariance is
computed on; the figure shows the band mean of four windows.

```{dataset-figure} muesli/raw_samples
```

## Classes

The loader keeps the polygon-pure windows of every code and selects the classes
with `class_set`:

- `"fine"` (default): 24 codes with at least 100 pure windows in at least two
  sampling sites. The 18 other codes are generic or undescribed codes (F, PTF,
  PTFI, PTI, PTL), linear objects with few pure windows (H hedgerows: 942
  polygons, 125 windows; R roads: 140 polygons, 3 windows), or codes with
  fewer than 100 windows (CC, CF, E, FM, FRG, M, PTIL, PTPG, PTPM, VE, VI).
- `"fine_strict"`: the 20 fine codes without CI (unknown crop), PPI (permanent
  meadow, unknown management), PTIG and PTIM (temporary meadow, unknown
  management). Their labels are ambiguous with their documented siblings.
- `"level1"`: the 7 classes of level 1 of `classes.org`, every code mapped:
  `crops` 36 506, `non_permanent_meadows` 7 545, `permanent_meadows` 13 265,
  `wasteland` 908, `forest` 8 874, `hedgerow` 125, `others` 951 (built-up,
  water, roads, orchards, vineyards, market gardens).

| Code | Class | Windows | Code | Class | Windows |
|---|---|---:|---|---|---:|
| B | built-up | 913 | FRA | arboreal wasteland | 594 |
| CA | oats | 266 | FRJ | fallow | 240 |
| CB | wheat | 17 682 | PPF | permanent meadow, mowed | 1 800 |
| CI | unknown crop | 219 | PPI | permanent meadow, unknown management | 6 428 |
| CL | ploughed | 3 411 | PPP | permanent meadow, grazed | 5 037 |
| CM | maize | 1 923 | PTFG | temporary meadow, mowed, grasses | 3 720 |
| CO | barley | 2 116 | PTFL | temporary meadow, mowed, legumes | 1 069 |
| CP | peas | 971 | PTFM | temporary meadow, mowed, mixed | 1 071 |
| CS | soy | 2 663 | PTIG | temporary meadow, unknown management, grasses | 413 |
| CSO | sorghum | 527 | PTIM | temporary meadow, unknown management, mixed | 512 |
| CT | sunflower | 5 226 | PTPL | temporary meadow, grazed, legumes | 192 |
| CTRI | triticale | 1 485 | FF | broad-leaved forest | 8 867 |

The counts are those of the estimated covariances (CL: 2 of its 3 413 windows
are dropped, see below). The first figure gives them per part of fold 0, the
second the mean standardised spectrum of the first 8 classes.

```{dataset-figure} muesli/class_hist
```

```{dataset-figure} muesli/class_means
```

## Covariance construction

1. **Labels**: `gt.shp` is rasterised on the mosaic grid as a polygon
   identifier (in the order of the shapefile; where polygons overlap, the last
   one wins: 116 010 pixels are covered by two polygons or more).
2. **Windows**: non-overlapping 8 × 8 cells (16 m) of a grid anchored at the
   mosaic origin that lie entirely inside one polygon (`window=8`): 68 176
   windows over the 42 codes, 67 347 for the 24 fine classes. A window that
   straddles two tiles is assembled from both, so any `window` works
   (`window=12` gives 24 775 fine windows).
3. **Bands**: the 39 bands constant at 9 000 (water absorption: 223–234,
   308–329, 429–433) and the noisy edge bands 0 and 434–437 (more than 5 % of
   negative values in the training pixels) are removed, which leaves 394
   bands. `n_bands` (default 32) of them are taken evenly spaced: 1, 14, 26,
   39, 52, 64, 77, 90, 102, 115, 128, 140, 153, 166, 178, 191, 204, 217, 241,
   254, 267, 279, 292, 305, 339, 352, 365, 377, 390, 403, 415, 428. The values
   are **not clipped**: clipping to [0, 10 000] or to the 0.1–99.9 percentiles
   creates constant columns in some windows, and 2 to 3.5 % of the SCM are
   then singular (measured on 720 windows).
4. **Per-band standardisation**: each band is centred and divided by its
   standard deviation over the valid pixels of every window of the training
   sites of `fold` (all codes). Pixels with the nodata value in a band are
   dropped (none in the pure windows).
5. **Estimator**: `estimator="scm"` by default, the sample covariance matrix
   (SCM) of the 64 standardised pixels (p = 32, n / p = 2). Windows whose
   estimate is not SPD or has a condition number above 1e12 are dropped and
   counted in `info["excluded_not_spd"]`: 2 windows of CL. The median
   condition number of the 67 345 fine covariances is 1.1e5 (90th percentile
   1.3e6); Ledoit–Wolf (`estimator="ledoit_wolf"`) brings it to about 4e2
   (measured on 720 windows).
6. **Normalisation**: with `normalize=True` (the default), the covariances are
   multiplied by one scalar fitted on the training covariances,
   $s = \exp\big(-\frac{1}{Np}\sum_{i=1}^{N}\sum_{j=1}^{p}\log\lambda_{ij}\big)$,
   where $\lambda_{ij}$ is the $j$-th eigenvalue of the $i$-th training
   covariance: the eigenvalues of $s\,C$ then have geometric mean 1. The cache
   keeps the unscaled matrices. Means and raw windows are multiplied by
   $\sqrt{s}$. The condition numbers do not change.

```{dataset-figure} muesli/cov_samples
```

```{dataset-figure} muesli/eigen_spectrum
```

## Splits

No split comes with the record. The polygons form 23 disjoint sampling disks of
about 1.2 km. A **site** is a connected component of the labelled mask dilated
by 50 m: two sites are more than 100 m apart, so no window and no parcel is
shared between sites. The 23 sites are assigned to 4 folds by a fixed table
(`SITE_FOLDS`), the best of 50 000 random balanced assignments drawn on the
window counts of the classes (seed 0): every fine class has training windows
in every fold, and the test shares of these windows are within 2 points of
25 %.

`fold=k` gives test = the sites of fold *k*, validation = fold *k* + 1 (mod 4)
and train = the two other folds, exposed as `"fold<k>"` = `"recommended"`.
`groups` = site. The per-band standardisation and the geometric scale are
fitted on the training part of this fold, so a dataset instance serves one
fold: build one instance per fold for a 4-fold cross-validation.

| `fold` | `fine` train / val / test | classes absent from val or test |
|---|---|---|
| 0 | 31 774 / 17 497 / 18 074 | val: CA, CTRI, FRJ |
| 1 | 33 584 / 16 264 / 17 497 | test: CA, CTRI, FRJ |
| 2 | 35 571 / 15 510 / 16 264 | val: FRJ, PTIG, PTPL |
| 3 | 33 761 / 18 074 / 15 510 | test: FRJ, PTIG, PTPL |

CA, FRJ and PTPL lie in 2 or 3 sites only, so some folds cannot test them. With
`class_set="level1"` every class is in every part of every fold.

```{dataset-figure} muesli/split_schema
```

## Leakage risks and measures

| Risk | Measure | Residual |
|---|---|---|
| neighbouring windows of one parcel on both sides | folds of whole sampling sites | none (tested: no polygon and no site in two parts) |
| neighbouring parcels of one farm on both sides | sites more than 100 m apart; a site is never split | spatial autocorrelation between sites of one landscape |
| band statistics from validation or test | standardisation and scale fitted on the training part of `fold` only | the other folds of `dataset.splits` do not exist: one instance per fold |
| sample-level `random` split | available but leaky | do not draw conclusions from it |
| single scene, single date | none possible | no temporal or cross-scene transfer |

## Supported tasks

- `task="fine"` on the classes of `class_set`; there is no coarse map (use
  `class_set="level1"`).
- `drop_classes=[...]`, `merge_classes={...}`, `classes=[...]` and
  `max_classes` restrict or regroup the classes.
- `balance="undersample"`, `"oversample"` or `"weights"` acts on the training
  part only.

## Usage

```python
from spdnet_datasets.hyperspectral.muesli import MUESLIDataset, fetch_muesli

ds = MUESLIDataset()                                  # 24 classes, fold 0
train = MUESLIDataset(fold=2, subset="train")          # another fold: another instance
level1 = MUESLIDataset(class_set="level1", return_raw=True)
bunch = fetch_muesli(window=12, n_bands=64)            # arrays of every code
```

Through the manager: `{"name": "muesli", "class_set": "fine", "fold": 0, ...}`.

## How to cite

````{admonition} If you use this dataset in a publication, cite
:class: tip

```{include} _cite/muesli.md
```
````
