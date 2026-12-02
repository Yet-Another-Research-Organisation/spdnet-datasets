# Covariance series

A **covariance series** replaces the single covariance of a sample by a sequence of `S`
covariances, the **tokens**: each token is the `p × p` covariance of the `n_t` observations
of one part of the sample (a time window, a sub-band, a spatial window, a body part). The
concepts, the default rules, masking, normalisation and splits are in {doc}`/guide/series`;
this section gives, for each of the 23 datasets with series, its modes with their diagrams,
measured statistics, overlap, restrictions, known limits and usage. The dataset pages keep a
short pointer to these pages.

Every mode of {class}`~spdnet_datasets.series.CovarianceSeries`, read from the registry
{data}`~spdnet_datasets.series.SERIES_MODES` when the documentation is built, so these
tables always match the code. `S`, `p` and `n_t` are those of a typical sample (every
observation valid); `n_t` is the smallest token. *Overlap* is the share of a token window
shared with the next one, per cut axis
({meth}`~spdnet_datasets.series.modes.SeriesMode.overlap`). The first mode of a dataset is
its default.

(series-axes)=
## Axis names

The tables and the diagrams name the axes of a sample the same way:

- `Nx`: columns (width), `Ny`: rows (height); `Ny·Nx`: the pixels of a parcel, a block or a
  window taken as one axis;
- `T`: time (frames, spectrogram columns, dates, volumes, time samples);
- `C`: channels (bands, MFCC, log-mel bands, Doppler bins, polarisations, regions,
  electrodes, polarimetric descriptors, joint coordinates);
- `J`: joints of a skeleton.

(series-diagrams)=
## Reading the diagrams

Each series page draws every mode from the token positions the code returns
(`doc/tools/make_series_schemas.py`):

- the sample is a box (a flat slab for a 2-D sample such as a spectrogram); long axes are
  drawn on a compressed scale, and each label gives the true size and meaning
  (`T = 1 475 spectrogram columns`);
- each axis and its label is coloured by its role: **blue**, the variables of the
  covariance (`p`); **orange**, the observations of a token (`n_t`); **green**, an axis
  whose indices are tokens of their own (one date per token);
- every token window is a thin outline, one token is highlighted (filled), and the windows
  of each cut axis are green bars numbered along the axis; the caption gives the series
  order of a product of windows (outer and inner axis), S, p, n_t and the overlap;
- the hatched parts are used by no token, and the legend says which (end of an axis that
  no window reaches, imagettes between windows, joints outside the body parts);
- a real sample is drawn in transparency on the front face, so that one sees where the cut
  falls on the data: a false-colour composite (hyperspectral and SAR cells, background
  pixels in black since they are observations too), or one value per pixel on the `turbo`
  colour scale shown in the legend (spectrogram, EEG, fMRI, mean profile over time);
- skeletons get a strip of poses of a real sequence below the diagram (frontal view, one
  pose every few frames along `T`); when the joints are cut into body parts, each joint
  has the colour of its `J` window and the joints that no token uses are hollow;
- on the right, the highlighted token: `n_t` observations of `p` variables, its `p × p`
  covariance and the series of `S` tokens.

```{dataset-figure} hyperleaf/series_spatio_spectral
```

## Time series of covariances

The tokens follow time: token `k + 1` comes after token `k`.

```{series-table}
:family: temporal
```

## Vision tokens

The tokens are windows of one measurement, as the patches of a vision transformer; their
order is a convention (row-major, spatial-major).

```{series-table}
:family: vision
```

## Restricted modes and datasets without series

MOABB and nilearn are adapters: their series wrap an instance (`MOABBCovariances`,
`NilearnConnectomes`), see {doc}`/datasets/moabb` and {doc}`/datasets/nilearn`; they are defined for one
sub-dataset each (MOABB Cho2017, nilearn NKI) and raise a `ValueError` for the others,
whose loaders keep their single covariances. HyperPistachio series are defined for the
classification tasks (`coarse`, `fine`) only, and AVIRIS-C California series for the
`pure` scenario in `mode="series"` only (four developed classes merged: 9 classes). HDM05
has no series mode: its copies hold covariances only. FUSAR-Ship (by decision), S1SLC_CVDL,
ATRNet-STAR and MSTAR (excluded for now) have no series mode.

## Measured on the real data

The statistics of every mode on the real data (fraction of SPD tokens, condition
numbers, `n_t / p`, samples kept); each series page gives the condition-number quantiles
and the notes. The records are in `doc/tools/series_stats/stats.jsonl`:
`measure_series.py` measures one mode on a machine that holds the data and appends its
record; `write_sections.py` and `measured_table.py` rewrite the series pages and the table
below from the records.

Measured values (BERTHA, November 2026; December 2026 for BirdSet, AIR-PolSAR-Seg, AVIRIS,
DeepHS-Fruit, HyperPistachio and the `spatio_spectral` modes of kaggle_wheat, uav, placenta
and rices90; default parameters; *SPD tokens* counts every token up to each sample's length,
masked dates without data included):

<!-- series-measured: generated by doc/tools/series_stats/measured_table.py -->
| Dataset | Mode | Samples | S (max / median) | p | n_t (median) | n_t / p | SPD tokens | κ (median) |
|---|---|---|---|---|---|---|---|---|
| {doc}`esc50 <esc50>` | `temporal` | 1 979 | 9 / 9 | 20 | 86 | 4.3 | 97.4 % | 4.2e+03 |
| {doc}`esc50 <esc50>` | `spectro_temporal` | 1 962 | 16 / 16 | 16 | 170 | 10.6 | 83.8 % | 7.1e+02 |
| {doc}`gtzan <gtzan>` | `temporal` | 985 | 20 / 20 | 20 | 258 | 12.9 | 99.9 % | 5.2e+02 |
| {doc}`gtzan <gtzan>` | `spectro_temporal` | 985 | 16 / 16 | 16 | 1 032 | 64.5 | 96.8 % | 2.4e+02 |
| {doc}`birdset_xcm <birdset_xcm>` | `temporal` | 5 184 | 14 / 14 | 20 | 124 | 6.2 | 100.0 % | 1.9e+02 |
| {doc}`birdset_xcm <birdset_xcm>` | `spectro_temporal` | 5 185 | 32 / 32 | 16 | 208 | 13.0 | 99.7 % | 1.0e+02 |
| {doc}`ci4r <ci4r>` | `temporal` | 646 | 13 / 13 | 16 | 200 | 12.5 | 100.0 % | 4.3e+02 |
| {doc}`ci4r <ci4r>` | `spectro_temporal` | 646 | 16 / 16 | 16 | 590 | 36.9 | 99.1 % | 1.0e+03 |
| {doc}`mvdoppler <mvdoppler>` | `temporal` | 54 834 | 7 / 7 | 16 | 64 | 4.0 | 100.0 % | 5.6e+02 |
| {doc}`mvdoppler <mvdoppler>` | `spectro_temporal` | 54 834 | 16 / 16 | 16 | 102 | 6.4 | 100.0 % | 1.2e+02 |
| {doc}`dopnet <dopnet>` | `temporal` | 2 721 | 21 / 4 | 16 | 48 | 3.0 | 100.0 % | 1.8e+04 |
| {doc}`dopnet <dopnet>` | `spectro_temporal` | 2 458 | 12 / 12 | 16 | 57 | 3.6 | 90.3 % | 7.6e+03 |
| {doc}`gsoff <gsoff>` | `spectral` | 1 249 | 7 / 7 | 16 | 225 | 14.1 | 100.0 % | 2.9e+03 |
| {doc}`gsoff <gsoff>` | `spatial` | 1 249 | 9 / 9 | 16 | 64 | 4.0 | 100.0 % | 1.0e+04 |
| {doc}`gsoff <gsoff>` | `spatio_spectral` | 1 249 | 16 / 16 | 16 | 64 | 4.0 | 100.0 % | 3.8e+03 |
| {doc}`chikusei <chikusei>` | `spectral` | 4 199 | 7 / 7 | 16 | 225 | 14.1 | 100.0 % | 2.9e+05 |
| {doc}`chikusei <chikusei>` | `spatial` | 4 199 | 9 / 9 | 16 | 64 | 4.0 | 100.0 % | 2.6e+05 |
| {doc}`chikusei <chikusei>` | `spatio_spectral` | 4 199 | 16 / 16 | 16 | 64 | 4.0 | 100.0 % | 5.6e+04 |
| {doc}`uav <uav_hsi_crop>` | `spectral` | 12 923 | 12 / 12 | 16 | 225 | 14.1 | 100.0 % | 8.7e+02 |
| {doc}`uav <uav_hsi_crop>` | `spatial` | 12 923 | 9 / 9 | 16 | 64 | 4.0 | 100.0 % | 3.9e+02 |
| {doc}`uav <uav_hsi_crop>` | `spatio_spectral` | 12 923 | 8 / 8 | 32 | 120 | 3.8 | 100.0 % | 1.3e+03 |
| {doc}`uav <uav_hsi_crop>` | `spectral_w48` | 12 923 | 7 / 7 | 48 | 225 | 4.7 | 100.0 % | 3.8e+03 |
| {doc}`uav <uav_hsi_crop>` | `spectral_w64` | 12 923 | 7 / 7 | 64 | 225 | 3.5 | 100.0 % | 5.3e+03 |
| {doc}`kaggle_wheat <kaggle_wheat>` | `spectral` | 575 | 13 / 13 | 16 | 1 024 | 64.0 | 100.0 % | 6.8e+03 |
| {doc}`kaggle_wheat <kaggle_wheat>` | `spatial` | 575 | 9 / 9 | 16 | 256 | 16.0 | 100.0 % | 2.0e+03 |
| {doc}`kaggle_wheat <kaggle_wheat>` | `spatio_spectral` | 575 | 12 / 12 | 48 | 256 | 5.3 | 100.0 % | 6.5e+03 |
| {doc}`kaggle_wheat <kaggle_wheat>` | `spectral_w48` | 575 | 8 / 8 | 48 | 1 024 | 21.3 | 100.0 % | 2.3e+04 |
| {doc}`kaggle_wheat <kaggle_wheat>` | `spectral_w64` | 575 | 6 / 6 | 64 | 1 024 | 16.0 | 100.0 % | 3.1e+04 |
| {doc}`placenta <placenta>` | `spectral` | 77 202 | 9 / 9 | 8 | 576 | 72.0 | 99.8 % | 1.2e+01 |
| {doc}`placenta <placenta>` | `spatial` | 76 760 | 9 / 9 | 37 | 144 | 3.9 | 99.1 % | 1.8e+02 |
| {doc}`placenta <placenta>` | `spatio_spectral` | 77 160 | 8 / 8 | 24 | 144 | 6.0 | 99.5 % | 7.4e+01 |
| {doc}`hyperleaf <hyperleaf>` | `spatio_spectral` | 1 590 | 30 / 30 | 48 | 794 | 16.5 | 61.8 % | 1.6e+05 |
| {doc}`hyperleaf <hyperleaf>` | `spatial` | 1 590 | 6 / 6 | 204 | 914 | 4.5 | 46.5 % | 3.7e+06 |
| {doc}`hyperleaf <hyperleaf>` | `spectral` | 1 590 | 25 / 25 | 16 | 2 748 | 171.7 | 100.0 % | 4.3e+04 |
| {doc}`hyperleaf <hyperleaf>` | `spectral_w48` | 1 590 | 10 / 10 | 48 | 2 748 | 57.2 | 100.0 % | 2.6e+05 |
| {doc}`hyperleaf <hyperleaf>` | `spectral_w64` | 1 590 | 9 / 9 | 64 | 2 748 | 42.9 | 100.0 % | 4.4e+05 |
| {doc}`hyperleaf <hyperleaf>` | `spectral_w96` | 1 590 | 7 / 7 | 96 | 2 748 | 28.6 | 100.0 % | 1.1e+06 |
| {doc}`ntu120 <ntu120>` | `axis` | 8 667 | 12 / 12 | 16 | 43 | 2.7 | 100.0 % | 1.5e+02 |
| {doc}`ntu120 <ntu120>` | `window_p45` | 2 999 | 8 / 8 | 45 | 19 | 0.4 | 100.0 % | 3.0e+02 |
| {doc}`ntu120 <ntu120>` | `part` | 2 998 | 30 / 30 | 12 | 25 | 2.1 | 100.0 % | 9.5e+01 |
| {doc}`pastis_r <pastis_r>` | `s2_dates` | 5 400 | 24 / 24 | 10 | 163 | 16.3 | 100.0 % | 3.2e+02 |
| {doc}`rices90 <rices90>` | `spectral` | 8 803 | 7 / 7 | 16 | 399 | 24.9 | 100.0 % | 1.1e+04 |
| {doc}`rices90 <rices90>` | `spatial` | 8 803 | 4 / 4 | 16 | 107 | 6.7 | 99.4 % | 5.5e+04 |
| {doc}`rices90 <rices90>` | `spatio_spectral` | 8 803 | 4 / 4 | 32 | 202 | 6.3 | 100.0 % | 3.2e+04 |
| {doc}`hyperpistachio <hyperpistachio>` | `inner_windows` | 52 | 71 / 49 | 77 | 1 024 | 13.3 | 100.0 % | 8.9e+03 |
| {doc}`deephsfruit <deephsfruit>` | `spectral` | 596 | 27 / 27 | 16 | 35 078 | 2 192.4 | 100.0 % | 7.2e+03 |
| {doc}`deephsfruit <deephsfruit>` | `spatio_spectral` | 596 | 28 / 28 | 32 | 8 801 | 275.0 | 100.0 % | 1.7e+04 |
| {doc}`pol_insar_island <pol_insar_island>` | `spatial` | 5 033 | 16 / 16 | 12 | 64 | 5.3 | 100.0 % | 8.4e+00 |
| {doc}`cpazmal <cpazmal>` | `dates_both` | 10 535 | 6 / 6 | 24 | 144 | 6.0 | 98.2 % | 1.5e+02 |
| {doc}`air_polsar_seg <air_polsar_seg>` | `descriptors_p16` | 2 376 | 16 / 16 | 16 | 49 | 3.1 | 100.0 % | 5.9e+01 |
| {doc}`air_polsar_seg <air_polsar_seg>` (option (b): 3 x 3 tokens of 64 px, step 32) | `descriptors_p16` | 2 376 | 9 / 9 | 16 | 225 | 14.1 | 100.0 % | 2.1e+02 |
| {doc}`air_polsar_seg <air_polsar_seg>` | `descriptors_p48` | 359 | 4 / 4 | 48 | 225 | 4.7 | 100.0 % | 3.8e+02 |
| {doc}`aviris_ca_ml <aviris_ca_ml>` | `dates` | 353 | 14 / 14 | 155 | 1 024 | 6.6 | 88.4 % | 3.0e+04 |
| {doc}`aviris_ca_ml <aviris_ca_ml>` | `dates_blocks` | 353 | 56 / 56 | 78 | 256 | 3.3 | 87.8 % | 4.9e+03 |
| {doc}`moabb <moabb>` (Cho2017, 5 subjects) | `temporal` | 1 000 | 12 / 12 | 64 | 256 | 4.0 | 100.0 % | 6.1e+07 |
| {doc}`nilearn <nilearn>` (nki (destrieux)) | `temporal` | 99 | 6 / 6 | 148 | 296 | 2.0 | 100.0 % | 2.9e+03 |
<!-- /series-measured -->


Some loaders drop, while preprocessing, the samples too short for their own `p × p`
covariance (fewer than `2p` frames or pixels). A token has its own `n_t`, so the series keep
them: built by name, these loaders store their short samples and
`CovarianceSeries` wraps the copy returned by their `series_samples()` hook (audio, NTU
RGB+D 120, Dop-NET, Rices_90), with splits rebuilt by the loader's rules on the longer list
(groups kept). Silent or empty samples stay excluded and counted.

```{toctree}
:caption: Audio
:maxdepth: 1

esc50
gtzan
birdset_xcm
```

```{toctree}
:caption: Micro-Doppler radar
:maxdepth: 1

ci4r
mvdoppler
dopnet
```

```{toctree}
:caption: Skeleton
:maxdepth: 1

ntu120
```

```{toctree}
:caption: Satellite image time series
:maxdepth: 1

pastis_r
```

```{toctree}
:caption: Hyperspectral
:maxdepth: 1

gsoff
chikusei
uav_hsi_crop
kaggle_wheat
placenta
hyperleaf
rices90
deephsfruit
hyperpistachio
aviris_ca_ml
```

```{toctree}
:caption: SAR
:maxdepth: 1

pol_insar_island
cpazmal
air_polsar_seg
```

```{toctree}
:caption: External: EEG and fMRI
:maxdepth: 1

moabb
nilearn
```
