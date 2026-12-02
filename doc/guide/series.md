# Covariance series

A **covariance series** replaces the single covariance of a sample by a sequence of
`S` covariances, the **tokens**. Each token is the `p × p` covariance of `n_t`
observations taken from one part of the sample: a time window, a frequency sub-band,
a spatial window, a body part. A model then reads the sample as an `S × p × p`
sequence of symmetric positive definite (SPD) matrices.

{class}`~spdnet_datasets.series.CovarianceSeries` builds these series on top of the
loaders of the package. The wrapped loader still does the fetch, the class
selection, the labels, the groups and the named splits, so a series has exactly the
samples and the leakage-free splits of its loader.

```python
from spdnet_datasets.series import CovarianceSeries, collate_series

series = CovarianceSeries("esc50")                 # default mode: 1 s windows of 20 MFCC
(tokens, mask), label = series[0]                  # (9, 20, 20) float64, (9,) bool
series.describe()                                  # S, p, n_t, n_t / p, SPD fraction, kappa
```

## Two families of tokens

The modes belong to one of two families. The registry records the family of every
mode (`SeriesMode.family`), and the tables never mix them.

- **Time series of covariances** (`family="temporal"`). The tokens follow the time
  axis: windows of audio frames, of radar spectrogram columns, of skeleton frames,
  dates of a satellite time series. Token `k + 1` comes after token `k`.
- **Vision tokens** (`family="vision"`). The tokens are windows of **one**
  measurement, as the patches of a vision transformer: spatial and/or spectral
  windows of a hyperspectral cube, windows inside an object. Their order is a
  convention (row-major, spatial-major), not time.

## Token types

Each diagram below is drawn from the registry for a typical sample, with the token
positions the code returns, over a real sample of the dataset (see
{ref}`series-diagrams` for how to read them). The axes are named `Nx`, `Ny`, `T`, `C` and
`J` ({ref}`series-axes`) and coloured by their role: blue for the variables of the
covariance (`p`), orange for the observations of a token (`n_t`), green for the token
axis. One token is highlighted; on the right are its `n_t × p` observations, its `p × p`
covariance and the `S × p × p` series. Every dataset with series has its own page in
{doc}`/series/index`, with the diagrams of all its modes.

### Temporal windows

Windows along the time axis; the variables are the channels of each frame
(MFCC, Doppler bins, possibly averaged into fewer channels with `n_channels`).

```{dataset-figure} esc50/series_temporal
```

### Spectral windows

Windows of consecutive bands or frequency channels; the observations are every
pixel (or every frame) of the sample.

```{dataset-figure} gsoff/series_spectral
```

### Spatial windows

A grid of sub-windows of an image; the variables are the bands, possibly pooled into
fewer channels.

```{dataset-figure} gsoff/series_spatial
```

### Spatio-spectral windows

The Cartesian product of spatial windows and band windows, ordered spatial-major:
every band window of the first spatial window, then those of the second, and so on.

```{dataset-figure} hyperleaf/series_spatio_spectral
```

### Spectro-temporal windows

For a spectrogram: time windows × frequency sub-bands, ordered time-major.

```{dataset-figure} ci4r/series_spectro_temporal
```

### Groups of variables × time

Body parts (groups of joints) in each time window, ordered window-major.

```{dataset-figure} ntu120/series_part
```

### Dates and periods

For a satellite image time series: one token per date or per period; the
observations are the pixels of the parcel.

```{dataset-figure} pastis_r/series_s2_dates
```

## How windows are placed

The tokenizers ({mod}`spdnet_datasets.series.tokenizers`) are pure functions of an
array. Along one axis of length `n`:

- `window` and `step`: a window every `step` positions (default `step = window // 2`,
  50 % overlap). When the regular windows leave the end of the axis uncovered, a last
  window flush with the end is added (`cover=True`). `cover=False` keeps the regular
  windows only, as the former builders of `real/series*.py` did, so that their
  series can be reproduced exactly (CI4R, Dop-NET, the large-p modes).
- `n_windows`: windows spread evenly over the axis. Without `window`, the window is
  `2n / (n_windows + 1)`, so the windows overlap by 50 % and cover the whole axis.
- A `window` or `step` given as a float at most 1 is a fraction of the axis: `0.5`
  cuts an object (a grain, a fruit) into halves whatever its size.
- An axis shorter than one window gives one token over the whole axis (a short audio
  clip, a short gesture).

The overlap of consecutive windows, per cut axis, is given by
{meth}`SeriesMode.overlap() <spdnet_datasets.series.modes.SeriesMode.overlap>` (from the token
positions of a typical sample) and in the *Overlap* column of the tables; the
description of every time-series mode states it. Evenly spread windows (NTU) overlap
by a share that depends on the sequence length.

## Default parameters

The defaults follow rules, not a benchmark:

1. `n_t ≥ 2p` for every token, and `n_t ≥ 4p` when the data allow it;
2. the tokens cover the whole sample, with 0 or 50 % overlap;
3. between 4 and 32 tokens;
4. `p` from the covariance recipe of the dataset page or from the users' choices when they exist (CI4R, Dop-NET,
   NTU, PASTIS-R and the large-p modes reuse the parameters of `real/series*.py`);
5. a degenerate token becomes a masked identity token (see below).

The table of every mode with its defaults is on {doc}`/series/index`.
Every default can be changed: pass the parameter by name.

```python
# HyperLeaf, spatio-spectral (the default): 6 windows of 48 x 58 pixels x 5 windows of 48 bands
series = CovarianceSeries("hyperleaf")
# 4 windows of 51 bands that cover the 204 bands exactly, and 8 spatial windows
series = CovarianceSeries("hyperleaf", "spatio_spectral", band_window=51,
                          n_windows=(1, 8))
# another loader setting: pass loader_kwargs (here the training fold of the loader)
series = CovarianceSeries("gsoff", "spatial", window=(10, 10), step=(5, 5),
                          loader_kwargs={"fold": 2})
```

An unknown parameter raises `ValueError` and lists the parameters of the mode.

## The `n_t ≥ 2p` rule

A sample covariance of `p` variables needs at least `2p` observations to be a stable
SPD estimate (see {doc}`principles`). Before building anything,
`CovarianceSeries` tokenizes a few samples spread over the dataset and raises
`ValueError` when the median size of their smallest token is below `2p`, with the
values that would fix it.

`allow_small_n=True` accepts such tokens and estimates them with Ledoit-Wolf
shrinkage. It is a documented derogation: the large-p mode `window_p45` of NTU
(`p = 45`) has it by default, and its table says so. When the tokens of a
typical sample have fewer than `2p` observations, building the series emits one
`UserWarning` with the measured `n_t / p`.

## Modes restricted to some loader settings

A mode can be defined for some settings of its loader only (`SeriesMode.allowed`):
the MOABB series for the Cho2017 dataset, the nilearn series for the NKI dataset,
the HyperPistachio series for the `coarse` and `fine` tasks (not the regression).
With another setting, `CovarianceSeries` raises a `ValueError` that names the allowed
values; built by name, it raises before the loader is built. The loader itself still
gives its single covariances.

## Masked tokens

A token is **masked** when it has fewer than `2p` valid observations (image
background, a short window), when its observations are not finite (a PASTIS-R
period without acquisition) or when its estimate is not SPD (constant channels,
condition number above `1e12`). The AVIRIS modes (`SeriesMode.count_distinct`) count the
distinct observation rows instead: a token with fewer than `2p` distinct pixels is masked,
however many duplicated (resampled) pixels it has. A masked token is the identity matrix and its
`mask` entry is `False`. Nothing is regularised silently: `describe()` reports the
fraction of SPD tokens, and the {doc}`series pages </series/index>` give it for the real data.
The condition-number threshold is the one of the single covariances (`check_spd`, `1e12`):
a token below it is kept, even when it is ill-conditioned (the series pages report the 5, 50
and 95 % quantiles of κ, and their known limits the extreme tokens).

A sample whose tokens are **all masked** carries no covariance: like the samples a loader
discards for too few observations, it is left out of the series and of every split (the split
positions are renumbered), and `describe()` counts it (`n_empty`, and `n_empty_parts` per
part of the split). On the real data this happens to Placenta windows and to silent ESC-50
clips. `describe()["n_unassigned"]` counts the kept samples that lie in no part of the
split, such as the guard band of a spatial split.

The series of a dataset can have different lengths (audio clips, Dop-NET gestures).
`series[i]` returns the tokens of sample `i` only; {func}`~spdnet_datasets.series.collate_series`
pads a batch with masked identity tokens:

```python
from torch.utils.data import DataLoader

loader = DataLoader(series, batch_size=32, collate_fn=collate_series)
(tokens, mask), labels = next(iter(loader))     # (32, S_max, p, p), (32, S_max)
```

## Normalisation and standardisation

As for one covariance per sample (see {doc}`outputs`), a geometric scale `s` is
fitted on the **training tokens** of the chosen split (masked tokens left out) so
that the geometric mean of their eigenvalues is 1. The tokens are multiplied by `s`
and the token means (`return_mean=True`) by `√s`. The cache stores unscaled tokens:
changing the split does not recompute them.

A few modes also standardise each variable before tokenizing, with means and standard
deviations fitted on the training samples of the split (`SeriesMode.standardize`):
the Pol-InSAR log-powers, the AIR-PolSAR-Seg imagette descriptors (standardised over the
training imagettes) and the NTU coordinates of the `part` and `axis` modes.

## Splits and leakage

`series.splits` and `series.groups` are those of the loader, so
{func}`~spdnet_datasets.base.create_dataloaders` works unchanged:

```python
from spdnet_datasets import create_dataloaders

series = CovarianceSeries("ci4r", split="recommended")
train, val, test = create_dataloaders(series, split="recommended", batch_size=16)
test_only = CovarianceSeries("ci4r", subset="test")   # one part of the split
```

Built by name, the loader estimates its own (unused) covariance with Ledoit-Wolf
(`estimator="ledoit_wolf"`, changed through `loader_kwargs`): a sample is never lost because
its single `p × p` covariance is singular, since every token is checked on its own. The
exclusions of the loader's preprocessing are inherited: silent or empty recordings, files
without data, and sequences shorter than `2p` frames or pixels for the loader's own `p`
(the series pages count them).

The loader must expose every sample (`subset=None`); pass `subset` to
`CovarianceSeries` instead. A loader instance can also be wrapped:
`CovarianceSeries(ESC50Dataset(features="logmel"), "spectro_temporal")`. The mode then
checks that the instance has the settings it needs (here `features="logmel"`).

## Cache

The tokens are computed once and stored, unscaled, under
`<SPDNET_CACHE_DIR>/series/<name>/covariance/<hash>/` through
{func}`~spdnet_datasets.core.fetch.run_pipeline`. The hash covers the mode, its
parameters, the estimator, the standardisation statistics and the identity of the
loader samples (its cached stage, the selected samples and their labels), so a
different class selection or loader setting gives a new cache entry.

## Where the samples come from

A mode reads each sample with its axes through the `structured_raw(i)` hook of the
loader (`T × F` spectrogram, `H × W × B` window or image, `T × J × 3` skeleton). The
loaders whose `raw` output had lost the layout got a hook that reads it again
without changing their outputs: HyperLeaf (whole image instead of the leaf pixels),
NTU (skeleton), Rices_90 and DeepHS-Fruit (object box), Pol-InSAR-Island (cell
grid), PASTIS-R (`s2_dates`), Dop-NET (`doppler_bands`: the 128
central Doppler bins of `real.series.dopnet_series`) and AVIRIS-C California
(`T × H × W × B` reflectance of a window, the dates without a loader covariance all NaN).
HDM05 has no series mode: the local and ETH copies hold covariances only, without
trajectories.

The SAR series use real variables, never a complex covariance: the polarimetric
descriptors of the imagettes of an AIR-PolSAR-Seg cell (`AIRPolSARSegDataset.descriptors`:
dB statistics, ratios, SPAN, GLCM, Gabor energy and pixel correlations of HH,
X = (HV + VH) / 2 and VV, see {mod}`spdnet_datasets.sar.polsar_descriptors`), and every
dual-polarisation date of both orbits of a CPAZMaL block (`CPAZMaLDataset.date_stack`).
S1SLC_CVDL, ATRNet-STAR and MSTAR have no series mode for now (their loaders keep
their `structured_raw` hooks). The adapters have hooks too:
`MOABBCovariances.structured_raw` (epoch `T × C`) and
`NilearnConnectomes.structured_raw` (scan `T × regions`). Built from objects, they are
passed as instances; a mode parameter listed in `from_loader` is then read from the
instance.

### Samples the loader drops

A loader drops a sample whose own `p × p` covariance cannot be estimated: fewer than `2p`
non-silent frames (audio), frames with a body (NTU), frames (Dop-NET) or pixels (Rices_90
grains). That rule is global, while a token has its own `n_t`: a clip of 100 log-mel frames
has no `64 × 64` covariance, but its tokens of 16 bands do. Built by name, these loaders
store their short samples (`min_frames=1`, `min_pixels=1`), and `CovarianceSeries` wraps
the copy their `series_samples()` hook returns: every stored sample, with task, class
selection and splits rebuilt by the loader's rules on that list (groups kept, so no
leakage). Silent or empty samples stay excluded and listed (`loader.excluded`).
`recover=False` keeps the loader's samples only; `describe()["n_loader"]` gives their
number.

The former builders of `spdnet_datasets.real.series*` stay available for the
datasets outside the loaders (finance, UEA, PTB-XL, AVIRIS, TreeSat, BreizhCrops,
TenGeoP, FMCW, UrbanSound8K); their docstrings point to this API for the others.
