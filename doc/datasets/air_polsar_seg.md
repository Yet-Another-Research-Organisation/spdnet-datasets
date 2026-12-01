# AIR-PolSAR-Seg

```{list-table}
:stub-columns: 1

* - Domain
  - SAR (synthetic aperture radar), PolSAR (polarimetric SAR) terrain segmentation reduced to cell classification
* - Task(s)
  - fine classification (6 classes)
* - Covariance
  - none: raw or mean outputs only
* - Outputs
  - raw (32, 32, 4) log10(1 + amplitude) of HH, HV, VH, VV (H horizontal, V vertical; emission then reception) · mean (4,)
* - Splits
  - `macro1024_fold0` … `macro1024_fold4` (`recommended` = fold 0; 33 407 / 11 013 / 11 710) · `random` (sample-level 70 / 10 / 20, ignores the groups, see {doc}`/guide/splits`)
* - Module
  - {mod}`spdnet_datasets.sar.air_polsar_seg` (`fetch_air_polsar_seg`, `AIRPolSARSegDataset`)
```

```{dataset-preview} air_polsar_seg
```

## Description and source

AIR-PolSAR-Seg contains 500 patches of 512 × 512 pixels. They are cut from
one Gaofen-3 (GF-3) C-band image of Hangzhou (Zhejiang, China), acquired on
29 April 2019 in its quad-polarisation stripmap mode (QPSI) at 8 m resolution. The scene is
9 082 × 9 805 pixels. Each patch holds the four amplitudes HH, HV, VH and VV
(H horizontal, V vertical; emission then reception) as uint16, with a
pixel-level ground truth in six classes. The official split is 350 training
and 150 test patches.

- Wang Z., Zeng X., Yan Z., Kang J., Sun X., *AIR-PolSAR-Seg: A Large-Scale
  Data Set for Terrain Segmentation in Complex-Scene PolSAR Images*, IEEE
  Journal of Selected Topics in Applied Earth Observations and Remote Sensing
  (JSTARS) 15, 3830–3841, 2022, doi:10.1109/JSTARS.2022.3170326. The PDF is in
  the dataset folder.
- Data: <https://github.com/AICyberTeam/AIR-PolSAR-Seg>. The licence is not
  stated; the dataset is described as "open to the community". See
  [Getting the data](#getting-the-data).

## Getting the data

Direct, no account: the Google Drive file `Raw_AIR-PolarSAR-Seg.zip` of the
authors (639 472 477 bytes, sha256 `d62e4391…` measured on 2026-11-15; its
2 502 files have the CRC-32 of the local copy). Without a local copy,
`fetch_air_polsar_seg()` downloads it into `<cache>/air_polsar_seg/downloads/`.
If Drive refuses (quota), the page is opened and `ManualDownloadRequired` gives
the Drive folder and the Baidu Pan link (code `ni88`).

```python
fetch_air_polsar_seg(archive="~/Downloads/Raw_AIR-PolarSAR-Seg.zip")
```

## Raw data

```text
{train_set,test_set}/AIR-PolarSAR-Seg-<k>_{HH,HV,VH,VV}.tiff   uint16, 512 × 512
{train_set,test_set}/AIR-PolarSAR-Seg-<k>_gt.png               RGB labels
```

4.9 % of the amplitudes are 0 and some saturate at 65 535. The raw output is
`log10(1 + A)` for each polarisation. The mean is the per-channel mean of that
raw cell.

```{dataset-figure} air_polsar_seg/raw_samples
```

```{dataset-figure} air_polsar_seg/amplitude_hist
```

## Classes

The ground-truth colours map to six classes:

| Class | RGB colour |
|---|---|
| housing | (255, 255, 0) |
| industrial | (0, 0, 255) |
| natural | (0, 255, 0) |
| land use | (255, 0, 0) |
| water | (0, 255, 255) |
| other | (255, 255, 255) |

Black (0, 0, 0) marks unannotated pixels. With 32 × 32 cells, housing has
23 210 cells and land use only 660.

```{dataset-figure} air_polsar_seg/class_hist
```

```{dataset-figure} air_polsar_seg/class_means
```

## Covariance construction

The loader builds no covariance. By design, AIR-PolSAR-Seg gives raw or mean
outputs only ({doc}`../guide/outputs`) (`OUTPUTS = ("raw", "mean")`), and exactly one of
`return_raw=True` and `return_mean=True` must be set. The dataset ships
amplitudes only, without phase. A PolSAR covariance or coherency matrix
therefore cannot be formed; only an amplitude covariance over the pixels of a
cell could be. The covariance-series modes use real polarimetric descriptors of
imagettes instead (section *Covariance series*).

**Sample unit.** The patches overlap massively, so cutting each patch into
cells would duplicate pixels across splits. The loader first **rebuilds the
mosaic**:

1. It finds candidate displacements between patches by hashing 16-pixel row
   segments, probed on a regular grid. The procedure is deterministic.
2. It checks every candidate on its whole overlap and on the four
   polarisations.
3. It reads every patch back from the rebuilt mosaic to check the result.

The result has 1 333 overlapping pairs: the 1 241 pairs found by the atlas
plus 92 more exact overlaps of at least 5 250 pixels. These pairs form 11
connected components instead of 15, with no label conflict. Note that file
names `1` to `150` exist in both `train_set` and `test_set` for **different**
images.

The mosaic is then cut into non-overlapping `cell × cell` cells (default 32).
A cell is kept when three conditions hold:

- it is fully covered;
- at least `min_annotated=0.9` of its pixels are annotated;
- its majority class holds at least `purity=0.75` of the annotated pixels.

This gives 57 267 cells. The atlas reports 57 358, a difference of less than
2 % per class.

## Splits

The official per-image split is not used: 43 of the 150 test patches overlap a
training patch. `macro1024_fold{k}` are `StratifiedGroupKFold(5)` folds on
1 024 × 1 024 pixel macro-blocks of the mosaic, identified by
(component, row // 1024, col // 1024). This gives 123 macro-blocks (atlas:
121). The validation part is a grouped fold. A **guard band** removes the
training and validation cells that touch a test cell, within two cells.

For `recommended` (fold 0), the split is 33 407 train, 11 013 validation and
11 710 test cells. The guard band removes 1 137 cells. No cell is shared by
train and test, checked by md5.

```{dataset-figure} air_polsar_seg/split_schema
```

## Leakage risks and measures

| Risk | Measure | Residual |
|---|---|---|
| Overlapping patches across the official split | mosaic rebuilt from exact overlaps, official split not used | none |
| Same pixels in two cells | non-overlapping cells on the mosaic | none |
| Neighbouring cells on both sides | 1 024 px macro-blocks and a guard band of two cells | spatial correlation beyond the guard band (one scene, one date) |
| Same file name, different image | identification by content, not by name | none |

## Supported tasks

- `task="fine"`: 6 classes.
- `drop_classes` / `merge_classes` take class names.
- `balance` acts on the training part only.
- `cell`, `purity` and `min_annotated` change the sample definition.

## Usage

```python
from spdnet_datasets.sar.air_polsar_seg import AIRPolSARSegDataset

ds = AIRPolSARSegDataset(cell=32, return_raw=True)
x, y = ds[0]                         # (32, 32, 4) float32, log10(1 + A)
ds.positions.head()                  # patch positions in the rebuilt mosaic
```

<!-- covariance-series: generated section, edit write_sections.py -->
## Covariance series

{class}`~spdnet_datasets.series.CovarianceSeries` cuts each cell (128 or 256 px) into a series of
covariance tokens (see {doc}`/guide/series` and {doc}`series_overview`). The modes and
their defaults come from the registry; the first one is the default.

```{series-table} air_polsar_seg
```

The tokens hold polarimetric descriptors of imagettes
(`AIRPolSARSegDataset.descriptors`, {mod}`spdnet_datasets.sar.polsar_descriptors`): the four
amplitude channels of the loader become intensities `I = A²`, floored at 1 before dB; the
cross-polarisation channel is `X = (HV + VH) / 2`, since HV and VH are near-duplicates by
reciprocity (pixel correlation of their dB values: median 0.85 over the cells), and HV/VH is
kept only as a ratio. Imagettes on a sliding grid give one descriptor vector each; a token is
the Ledoit-Wolf covariance of the imagettes entirely inside its window, each descriptor
standardised on the training imagettes (`standardize="last"`).

- `descriptors_p16` (default): cells of 128 px (loader `cell=128`), 4 × 4 tokens of 32 × 32 px
  (no overlap), 49 imagettes of 8 × 8 px at step 4 per token (n/p = 3.1). The 16 descriptors:
  mean and std of the dB values of HH, X and VV; the ratios X/HH, X/VV and HV/VH of the mean
  intensities, in dB; the SPAN mean and std in dB; the GLCM contrast, entropy, homogeneity and
  correlation of the SPAN (16 levels, distance 1, 4 angles averaged, fixed dB bounds = the
  1–99 % quantiles of the training cells); the pixel correlation of the HH and VV dB values.
  VV/HH is left out: in dB it equals X/HH − X/VV, which makes the features rank-deficient.
- `descriptors_p48`: cells of 256 px (loader `cell=256`), 2 × 2 tokens of 128 × 128 px (no
  overlap), 225 imagettes of 16 × 16 px at step 8 per token (n/p = 4.7). The 48 descriptors:
  mean dB, std dB, coefficient of variation, skewness and kurtosis of HH, X and VV (15); the
  three ratios (3); the SPAN mean and std (2); the 4 GLCM properties of HH, X, VV and SPAN, 32
  levels (16); the Gabor energy of the SPAN dB at frequencies 0.1 and 0.25 and 4 orientations,
  filtered once on the cell and averaged per imagette (8); the Gabor energy of X at the two
  frequencies, averaged over the orientations (2); the pixel correlations of HH and VV, and of
  HV and VH (2).

Both sets are full rank on the training imagettes (no pair of descriptors with |r| > 0.98).
The cell size sets the number of samples (cell fully covered, 90 % annotated, majority
class at least 75 % of it): 2 376 cells of 128 px and 6 classes, 359 cells of 256 px, where
"land use" is absent and "other" has 3 cells (no "other" cell in some test folds), and only 35
cells of 512 px: the former grid of 8 × 8 windows of 64 px on 512 px cells was replaced for
this collapse. The 4 × 4 tokens of 32 px (49 imagettes each) were preferred to 3 × 3 tokens of
64 px at step 32 (50 % overlap, 225 imagettes each, `token=64, token_step=32`): both have
100 % SPD tokens with Ledoit-Wolf (measured below), and the first one gives more tokens
without overlap.

```{note}
**Known limits.** `descriptors_p16`: n/p = 3.1 only (49 imagettes for p = 16), below the
n/p ≥ 4 of the other modes; the imagettes of a token overlap by half (step 4 for 8 px), so the
observations are not independent. `descriptors_p48`: 359 cells only, "other" has 3 and "land
use" none, and some splits have no "other" cell in a part; the 4 tokens make a short series.
Neither mode was evaluated in the transformer study (the GLCM bounds are fixed constants
measured on the `recommended` training cells).
```

```{dataset-figure} air_polsar_seg/series_descriptors_p16
```

```{dataset-figure} air_polsar_seg/series_descriptors_p48
```

Measured on the real data (BERTHA, December 2026, default parameters of each mode,
`describe()`): number of samples, tokens per series, observations per token among the
unmasked tokens, fraction of SPD (unmasked) tokens and condition number κ of the unmasked
tokens.

| Mode | Samples | S (max / median) | p | n_t (median, min) | n_t / p | SPD tokens | κ (5 / 50 / 95 %) |
|---|---|---|---|---|---|---|---|
| `descriptors_p16` | 2 376 | 16 / 16 | 16 | 49 (49) | 3.1 | 100.00 % | 2.5e+01 / 5.9e+01 / 1.6e+02 |
| `descriptors_p16` (option (b): 3 x 3 tokens of 64 px, step 32) | 2 376 | 9 / 9 | 16 | 225 (225) | 14.1 | 100.00 % | 1.0e+02 / 2.1e+02 / 4.7e+02 |
| `descriptors_p48` | 359 | 4 / 4 | 48 | 225 (225) | 4.7 | 100.00 % | 1.7e+02 / 3.8e+02 / 1.1e+03 |

Every default can be overridden by name:

```python
from spdnet_datasets.series import CovarianceSeries, collate_series

series = CovarianceSeries("air_polsar_seg")
series = CovarianceSeries("air_polsar_seg", "descriptors_p16", token=64, token_step=32)  # 3 x 3 tokens of 64 px, 50 % overlap
(tokens, mask), label = series[0]
```
<!-- /covariance-series -->

## How to cite

````{admonition} If you use this dataset in a publication, cite
:class: tip

```{include} _cite/air_polsar_seg.md
```
````
