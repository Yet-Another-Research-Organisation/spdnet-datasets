"""Write the covariance-series pages (``doc/series/<page>.md``) and the short "Covariance
series" pointer of each dataset page (``doc/datasets/<page>.md``) from the registry and the
real-data statistics of ``stats.jsonl`` (measured on BERTHA with ``measure_series.py``).

A series page that starts with ``<!-- covariance-series page: written by hand`` is left as is
(DeepHS-Fruit, HyperPistachio); its dataset page still gets the pointer. The measured table
of ``doc/series/index.md`` is written by ``measured_table.py`` from the same records::

    PYTHONPATH=src python doc/tools/series_stats/write_sections.py              # stats.jsonl
    PYTHONPATH=src python doc/tools/series_stats/write_sections.py a.jsonl b.jsonl

With several files, the last record of a (dataset, mode, variant) wins.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT / "doc/datasets"
SERIES = ROOT / "doc/series"
MONTHS = {"2026-11": "November 2026", "2026-12": "December 2026"}
_last = {}  # the last record of a (dataset, mode) wins (later files, later runs)
for _f in sys.argv[1:] or [HERE / "stats.jsonl"]:
    for _l in open(_f):
        if _l.startswith("{"):
            _d = json.loads(_l)
            _d["_month"] = MONTHS.get(_d.get("measured"), _d.get("measured", ""))
            _last[(_d["dataset"], _d["mode"], _d.get("variant"))] = _d
STATS = list(_last.values())
DATE = "November 2026"
PAGES = {"uav": "uav_hsi_crop"}
sys.path.insert(0, str(ROOT / "src"))

SAMPLE = {"esc50": "clip", "gtzan": "clip", "birdset_xcm": "recording", "ci4r": "spectrogram",
          "mvdoppler": "snapshot", "dopnet": "gesture", "gsoff": "window", "chikusei": "window",
          "uav": "window", "kaggle_wheat": "patch", "placenta": "window", "hyperleaf": "leaf image",
          "ntu120": "skeleton sequence", "hdm05": "motion", "pastis_r": "parcel",
          "rices90": "grain", "deephsfruit": "fruit cube", "hyperpistachio": "pistachio", "pol_insar_island": "cell",
          "cpazmal": "12 x 12 pixel block of a parcel", "s1slc_cvdl": "patch",
          "atrnet_star": "chip", "air_polsar_seg": "cell (128 or 256 px)", "mstar": "chip",
          "aviris_ca_ml": "600 m window (14 dates)",
          "moabb": "EEG epoch", "nilearn": "fMRI scan"}

NOTES = {
    "esc50": """`temporal` cuts the 20 MFCC into windows of 1 s (86 frames) at step 43: 50 %
overlap. `spectro_temporal` needs the 64 log-mel bands (built by name, the loader gets
`features="logmel"`): 4 time windows at 50 % overlap times 4 sub-bands of 16 bands side by
side (no overlap between bands). Built by name, the loader also stores the clips with
fewer than 2p non-silent frames (`min_frames=1`; 2p = 40 with the MFCC, 32 with a sub-band of
16 log-mel bands) and the series wrap the copy returned by `series_samples()`: they keep the clips that
have no `p × p` covariance of the loader (column *Samples*: both counts); clips without any
non-silent frame stay excluded. The official folds are those of the loader. A clip shorter than one
window gives a single token over the whole clip; silent windows are masked.""",
    "gtzan": """`temporal` cuts the 20 MFCC into windows of 3 s (258 frames) at step 129: 50 %
overlap. `spectro_temporal` needs the 64 log-mel bands (loader built with
`features="logmel"`): 4 time windows at 50 % overlap times 4 sub-bands of 16 bands, no
overlap between bands. The loader stores every clip with a non-silent frame (`min_frames=1`) and the series keep
them through `series_samples()` (column *Samples*: series and loader counts).""",
    "birdset_xcm": """The modes read the 15 s excerpt centred on the first detected event (loader
`crop_s=15`, 934 frames): whole recordings last up to several minutes (6 443 windows of 1 s for
the longest), and the former 5 s excerpt gave 9 tokens of 62 frames only (n/p = 3.1). Both
modes use Ledoit-Wolf: the log-mel floor at −80 dB makes the SCM of 18 % of the
`spectro_temporal` tokens singular. `temporal`: windows of 124 frames (2 s) at step 62
(50 % overlap), `cover=False` (the last 50 frames are not used): 14 tokens, n/p = 6.2.
`spectro_temporal`: a **fixed** time window of 208 frames at step 104 (50 % overlap, the last
window flush with the end: 8 windows on 15 s) times 4 sub-bands of 16 log-mel bands, no
overlap between bands: 32 tokens, n/p = 13. With a fixed window, a short recording keeps
windows as long as the others instead of shrinking ones. 23 % of the recordings last less than
15 s: they give fewer tokens, and `collate_series` pads them with masked tokens at the end
(column *S*: maximum and median). The loader stores every recording with a non-silent frame
(`min_frames=1`) and the series keep the short ones through `series_samples()` (column
*Samples*: series and loader counts).""",
    "ci4r": """The parameters of the former `real.series.ci4r_series`: the central half of the
Doppler axis (loader `band=0.5`, 64 bins) averaged into 16 bands, 13 windows of 200 columns at
step 100 (50 % overlap; `cover=False`: the last 75 columns are not used, as before),
Ledoit-Wolf. `spectro_temporal`: 4 time windows at 50 % overlap times sub-bands of 16 bins,
no overlap between bands.""",
    "mvdoppler": """The loader stacks the two radar views (2 × 32 bins, 64 channels). `temporal`
pools them into 16 channels (4 bins of one view each), in windows of 64 frames at step 32
(50 % overlap). `spectro_temporal` cuts 4 time windows at 50 % overlap times sub-bands of
16 channels side by side (no overlap between bands), which never mix the views.""",
    "dopnet": """The `temporal` mode reproduces `real.series.dopnet_series`: the `.mat` files are
read again (`DopNetDataset.doppler_bands`) to take the log power of the 128 central Doppler
bins in 16 bands, with windows of 48 frames at step 24 (50 % overlap); gestures have different lengths,
padded by `collate_series`. Built by name, the loader stores the gestures shorter than 2p = 96 frames too (`min_frames=1`;
duplicates still removed, energy band still fitted on the gestures of at least 96 frames):
the series keep them through `series_samples()`, with the official and per-person splits
rebuilt on the longer list (column *Samples*: series and loader counts). `spectro_temporal`
cuts the 48 energy-band channels of the loader: 4 time windows at 50 % overlap times
sub-bands of 16 channels, no overlap between bands.""",
    "gsoff": """The bands are those of the loader (one band in `band_step = 2`: 63 bands); pass
`loader_kwargs={"band_step": 1}` for all 125. Background pixels (all zero) are dropped from
the observations of every token.""",
    "chikusei": """The windows are those of the loader (version 2: 15 × 15 windows of the
official spatial split with its buffer), with one band in two (64 bands).""",
    "uav": """`spatio_spectral` cuts the 15 × 15 window into 2 halves of 8 × 15 pixels (rows 0–8
and 7–15: they share one row) times 4 windows of 32 bands spread evenly over the 100 (starts 0,
23, 45, 68: about 28 % overlap): 8 tokens of p = 32, n_t = 120 (n/p = 3.75), Ledoit-Wolf.
It replaces the former quadrants × windows of 16 bands (28 tokens, p = 16): larger p, shorter
series. `spectral_w48` and `spectral_w64` are the R23 large-p series (`uav_w48`, `uav_w64`:
windows of 48 bands at step 8, of 64 at step 6, Ledoit-Wolf, `cover=False`).""",
    "kaggle_wheat": """`spatio_spectral` cuts the 32 × 32 patch into 4 quadrants of 16 × 16 pixels
times 3 windows of 48 bands spread evenly over the 107 (`band_n_windows=3`: starts 0, 30, 59,
about 39 % overlap): 12 tokens of p = 48, n_t = 256 (n/p = 5.3), Ledoit-Wolf. It replaces the
former quadrants × windows of 16 bands (28 tokens). The loader drops the 8 first and 10 last
bands (107 bands), whereas R23 used the first 125: `spectral_w48` and `spectral_w64` (windows
of 48 or 64 bands at step 8) give 8 and 6 tokens instead of 10 and 8.""",
    "placenta": """`spatio_spectral` cuts the 24 × 24 window into 4 quadrants of 12 × 12 pixels times
2 windows of 24 bands (starts 0 and 13: 46 % overlap) covering the 37 bands: 8 tokens of
p = 24, n_t = 144 (n/p = 6). It replaces the former quadrants × windows of 8 bands (20
tokens). The `spectral` mode uses windows of 8 bands; the spatial mode keeps every band
(`p = 37`, `n_t = 144 ≈ 3.9p`).""",
    "hyperleaf": """The default mode is the user's design: 6 spatial windows of 48 × 58 pixels
along the leaf times 5 windows of 48 bands (30 tokens, `p = 48`). The 5 band windows of 48 bands start at
0, 39, 78, 117 and 156: they overlap by 9 bands and cover the 204 bands (the 4 windows of the
first version left 4 bands unused between two windows; `band_n_windows=4` gives them back). The source is the whole image (`HyperLeafDataset.structured_raw`) and only the leaf
pixels are observations: a spatial window holds far fewer than 2 784 of them, and a token with
fewer than `2p` leaf pixels is masked. The `spatial` mode keeps the 204 bands (`2p = 408`).
`spectral_w48`, `spectral_w64` and `spectral_w96` are the R23 large-p series (step 16).""",
    "ntu120": """The skeletons are read again from the copy (`NTURGBD120Dataset.structured_raw`,
camera coordinates of body 0). Built by name, the loader keeps the sequences of the former
`real/series_ntu.py`: actions A001-A010, at most 300 per class (drawn by the loader, so not
the exact same draw), cross-subject split; the `axis` mode (default) keeps the 11 long actions
(`NTU_LONG_ACTIONS`) and, as `ntu_axis_series`, only their sequences of at least 96 frames
with a body (`min_frames=96`, median 130 frames), so that a window of a third of the sequence
holds at least 2p = 32 frames: the loader excludes the 1 707 shorter sequences of these actions
and lists them in `excluded`. The coordinates of `axis` and
`part` are standardised with the training sequences, per joint and coordinate. The windows
are evenly spread over the sequence, so their overlap depends on its length: about 33 % for
the 4 windows of a third of `axis`, 60 % for the 6 windows of `part`, 58 % for the 8
windows of a quarter of `window_p45`. The windows of `part` last at least 2p = 24 frames
(with windows of a third of the sequence only, 39 % of its tokens were masked; `min_window=4`
gives the former windows back). For `part` and `window_p45`, the loader also stores the
sequences with fewer than 2p frames with a body (`min_frames=1`) and the series keep them
through `series_samples()` (the draw of 300 sequences per class is made on the longer list).
`window_p45` is the R23 series of 15 joints (`p = 45`, `n_t` about `T / 4`, below 2p):
Ledoit-Wolf and `allow_small_n=True`, and building it warns that `n_t / p < 2`.""",
    "pastis_r": """The parcels are those of scenario A of the loader (at least 30 pixels).
`s2_dates` reproduces `real.series.pastis_series`: the S2 acquisition of the tile nearest each
date of a 24-date calendar grid common to every patch (`PastisRDataset.s2_dates`), one token
per date (no overlap). The statistics below are measured on at most 300 parcels per
class (`max_samples_per_class=300`).""",
    "rices90": """The grain is read again in its bounding box (`Rices90Dataset.structured_raw`,
same segmentation as the loader, 64 binned bands, 0 outside the grain); the quadrants are
halves of the box. With the 64 bands, a quadrant has about 100 pixels for `2p = 128`, so
the `spatial` mode pools them into 16 (`CovarianceSeries("rices90", "spatial",
n_channels=None)` raises `ValueError` unless `allow_small_n=True`). `spatio_spectral` cuts
the box into 2 halves along its rows, the long axis of the grain (99.97 % of the boxes are
taller than wide; the 3 others are still cut along the rows; an odd height gives one shared
row), times 2 windows of 32 binned bands (no overlap): 4 tokens of p = 32, about 200 grain
pixels per half (n/p ≈ 6.3). It replaces the former quadrants × windows of 16 bands (16
tokens): with p = 32, a quadrant has too few pixels. Built by name, the loader
also stores the grains with fewer than 2p = 128 pixels (`min_pixels=1`) and the series keep
them through `series_samples()`, with the bundle splits rebuilt on the longer list.

```{warning}
For 73 of the 90 varieties both bundles come from the same session: the variety is
confounded with the session, and only the `cross_session` split (17 varieties) tests
across sessions.
```""",
    "deephsfruit": """Built by name, the loader is in `classification_mode="ripeness"` (the R2
cache: 3 states). The fruit is read from the ENVI sources (`DeepHSFruitDataset.structured_raw`,
224 bands, Otsu mask on the 760-880 nm mean as `real.series.deephs_series`), cropped to its
bounding box; quadrants are halves of the box.""",
    "pol_insar_island": """The `representation="logpower"` cells of the loader (`32 × 32` pixels, 12
log-powers), every pixel of the cell, as `real.series_sar.polinsar_logpower_series`: 4 × 4
patches of 8 × 8 pixels, each log-power standardised on the training cells, Ledoit-Wolf.""",
}


NOTES.update({
    "cpazmal": """The samples are the 12 × 12 pixel blocks of the parcels (loader `block=12`,
`n_dates=12`, `min_pixels=48`: at least 2p = 48 pixels valid on the loader's 12 dates), grouped
by parcel. `CPAZMaLDataset.date_stack(i, orbit="both")` reads from the HDF5 file every date
common to HH and HV of both orbits. `dates_both` (the only mode) cuts windows of 6 date
pairs at step 3 (50 % overlap). A pixel invalid on a date of a window (outside the polygon,
nodata) is left out of that token only, and a token with fewer than 48 valid pixels is masked.

`dates_both` mixes the two orbits. The geocoded stacks of the ascending and descending passes
share their grid to within 0.15 pixel (median 0.06, measured on the 66 parcels with both
orbits; the shapes differ by at most one row or column, cropped), so a block is read at the
same rows and columns of both. Each of the 21 ascending dates is paired with a distinct
descending date (`dataset.date_pairs`, `pair_dates`: 2 to 13 days apart, median 2), and the
orbit stays in the variables (HH and HV ascending, then descending), so that a variable keeps
one meaning: incidence, layover and shadow differ between the orbits. The 8 descending dates
after the last ascending HV acquisition (2020-10-11) are not used.""",
    "air_polsar_seg": """The tokens hold polarimetric descriptors of imagettes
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
without overlap.""",
    "moabb": """`MOABBCovariances` is built from a MOABB dataset and paradigm, so the series
wraps an instance (no loader name). The series is defined for Cho2017 only (C = 64,
512 Hz, epochs of 1 537 samples): with another MOABB dataset, `CovarianceSeries` raises a
`ValueError`, and the loader still gives its single covariances. `temporal` uses windows of
4C = 256 samples at 50 % overlap when that gives at least 4 windows, otherwise the window
that gives 4 (never below 2C); an epoch too short for 2 windows raises `ValueError`.
Measured on 5 subjects.""",
    "nilearn": """Dynamic connectivity: windows of 2p volumes at 50 % overlap over the region time
series of `NilearnConnectomes` (an instance: no loader name), estimated with Ledoit-Wolf. The
series is defined for the NKI enhanced dataset only (`NilearnConnectomes("nki")`, Destrieux
atlas, p = 148, scans of 895 volumes: 6 windows of 296 volumes); with another nilearn dataset,
`CovarianceSeries` raises a `ValueError`, and the loader still gives its single covariances.
A scan too short for 3 windows raises `ValueError`; shorter scans of the dataset are kept and
counted (`describe()["n_short"]`).""",
})

NOTES["aviris_ca_ml"] = """The series wrap the loader in `mode="series"`, `scenario="pure"`
(one class at least 75 % of the window in every year), `min_dates=10` (windows with at least 10
valid dates), with the four developed classes merged into one `developed` class
(`merge_classes`; unmerged, `developed_low` has no window in fold 4, `developed_medium` none
in fold 3 and `developed_open` none in fold 1): 9 classes. The scenario and the series mode
cannot be changed (`ValueError`); the other loader settings can (`loader_kwargs`). The
sample comes from `AVIRISCAMultilabelDataset.structured_raw`: `(14, 32, 32, 155)` float32
reflectance clipped to [−0.05, 1.5] as the loader's covariances, NaN pixels kept, every date
without a loader covariance (padding, failed QC, too few pixels) all NaN.

- `dates` (default, time series): one token per date, p = 155 bands, observations = the valid
  pixels of the window (up to 1 024), Ledoit-Wolf; the dates without a covariance are masked
  identity tokens, so T = 14 for every window. The tokens equal the loader's own
  covariances.
- `dates_blocks` (vision tokens): every date times 2 × 2 blocks of 16 × 16 pixels (no
  overlap), one band in two (p = 78), date-major: T = 56, n_t = 256 (n/p = 3.3).

Both modes mask a token whose number of **distinct** pixel rows is below 2p
(`count_distinct`): some windows hold duplicated or resampled pixels, and 0.27 % of the
`dates` tokens and 0.9 % of the `dates_blocks` tokens with at least 2p pixels were
rank-deficient. The column *SPD tokens* counts every token of the 14 dates: 11.4 % of them
are dates without data (padding or failed QC), so 88 % of the `dates` tokens are SPD, and
99.7 % of the tokens of the dates with data. Pass `loader_kwargs={"data_dir": ...}` for a local copy of the release (the
Hugging Face repository is private)."""

REPORT = "SPD transformer study, extended report of 2026-11-27"
LIMITS = {
    "esc50": f"""On ESC-50, GTZAN and BirdSet the SPD transformer has no advantage over its
Euclidean mirror (equal on GTZAN and BirdSet, mirror ahead by 1.8 points on ESC-50; {REPORT},
section 11.6, R10). The largest log10 κ of the tokens of the study reaches 7.3 on ESC-50 and
BirdSet ({REPORT}, section 11.3).""",
    "gtzan": f"""On ESC-50, GTZAN and BirdSet the SPD transformer has no advantage over its
Euclidean mirror (equal on GTZAN and BirdSet, mirror ahead by 1.8 points on ESC-50; {REPORT},
section 11.6, R10).""",
    "birdset_xcm": f"""On ESC-50, GTZAN and BirdSet the SPD transformer has no advantage over its
Euclidean mirror (equal on GTZAN and BirdSet; {REPORT}, section 11.6, R10). With the former
5 s excerpt the tokens of BirdSet were ill-conditioned: log10 κ up to 7.3 ({REPORT}, section
11.3); the 15 s excerpt and its longer windows were not evaluated in the report. `temporal`:
23 % of the recordings are shorter than 15 s: their series are shorter (down to one token)
and padded with masked tokens in a batch, and a few of their last windows hold fewer frames
(`n_t` down to 42 for `temporal`, 35 for `spectro_temporal`).""",
    "dopnet": f"""The gestures have different lengths: T varies from 1 to 21 tokens, so a model
needs padding and masks (`collate_series`; {REPORT}, sections 11.3 and E.7, R5).""",
    "ntu120": f"""`axis` was the best NTU construction of the transformer study: +1.7 points
over the Euclidean mirror on 49 classes (p < 0.001; {REPORT}, section 15.5, R52). A first
body-part version with a Calvo-Oller embedding was abandoned before any run ({REPORT},
section 15.4, R51); `part` is the later version, Ledoit-Wolf and standardised coordinates,
not evaluated in the report.""",
    "deephsfruit": f"""On the ripeness task, no model of the transformer study beats the majority
class: the covariances do not carry this task ({REPORT}, section E.4, R2).""",
    "chikusei": f"""On Chikusei the Euclidean mirror beats the SPD transformer by 6.0 points
({REPORT}, section 11.6, R10).""",
    "air_polsar_seg": """`descriptors_p16`: n/p = 3.1 only (49 imagettes for p = 16), below the
n/p ≥ 4 of the other modes; the imagettes of a token overlap by half (step 4 for 8 px), so the
observations are not independent. `descriptors_p48`: 359 cells only, "other" has 3 and "land
use" none: "other" has one cell in each part of the recommended split, and some other
folds have no "other" cell in a part; the 4 tokens make a short series. The guard band of the
split (training and validation cells touching a test cell are removed) leaves cells in no
part: 162 for `descriptors_p16` and 18 for `descriptors_p48` (`describe()["n_unassigned"]`).
Neither mode was evaluated in the transformer study (the GLCM bounds are fixed constants
measured on the `recommended` training cells).""",
    "aviris_ca_ml": f"""In the transformer study, p = 166 with T = 14 ran out of GPU memory
({REPORT}, section 15.6, R53), and p = 83 with T = 56 failed in float32 (Cholesky) and took
760 s per epoch in float64 ({REPORT}, sections 15.16 and 15.19, R62 and R62b). So `dates`
(p = 155) is for large-p studies, and `dates_blocks` (p = 78, T = 56) is the practical
one. 353 windows only, 9 classes of 28 to 77 windows: barren has a single window in fold 1 and
evergreen_forest 2 in fold 4, so a test or validation fold holds very few of them.""",
    "uav": """`spatio_spectral` (p = 32, n/p = 3.75): the two halves share a row, and the
mode was not evaluated in the transformer study (R23 evaluated the `spectral_w48` and
`spectral_w64` windows). Recommended split (fold 0): 6 663 / 3 104 / 3 140 windows; every
code is in train, but six codes lie in a single 480-pixel block and are in train only, and
nine codes are absent from validation and nine from test (see {doc}`/datasets/uav_hsi_crop`).""",
    "kaggle_wheat": """`spatio_spectral` (p = 48, n/p = 5.3): a few quadrants have fewer valid
pixels (101 at least, 2.1p); not evaluated in the transformer study (R23 evaluated the
`spectral_w48` and `spectral_w64` windows: +9.0 points over the mirror at p = 64).""",
    "placenta": """`spatio_spectral` (p = 24): the two band windows overlap by 46 %; with the
SCM about 0.5 % of the tokens are masked (measured below). Some windows are mostly background
or saturated: every token of 1 (`spectral`), 443 (`spatial`) and 43 (`spatio_spectral`)
windows is masked, and these windows are left out of the series (`describe()["n_empty"]`).
A few kept tokens are ill-conditioned but below the `1e12` threshold of `check_spd`: κ above
1e8 for 4 (`spectral`, largest 1.0e9), 15 (`spatial`, 1.6e10) and 5 (`spatio_spectral`,
6.9e8) tokens. Not evaluated in the transformer study.""",
    "rices90": """`spatio_spectral` (p = 32, S = 4): a short series; the smallest grains give
halves of fewer than 2p pixels (masked tokens), and the variety is confounded with the
session (warning above). Not evaluated in the transformer study.""",
    "hyperleaf": f"""With windows of p ≥ 45 bands, the SPD transformer diverges at learning
rate 1e-3 on 10 of the 12 caches of the study; use 1e-4 ({REPORT}, section 12.5, R23).""",
    "moabb": f"""The tokens of Cho2017 are ill-conditioned (κ median 6e7, 95 % quantile 5e8,
measured here). In the transformer study the EEG signal is weak: 50 to 55 % accuracy on the
UEA EEG sets MotorImagery and FingerMovements ({REPORT}, section 12.10, R22; not measured on
Cho2017).""",
    "nilearn": """Ledoit-Wolf is mandatory: with the SCM, every NKI window is masked (the
cleaned series of a 296-volume window have a numerical rank of 56 for p = 148; measured
here).""",
}

NO_SERIES = {
    "hdm05": """HDM05 has no covariance-series mode: the local export and the ETH archive hold
the 93 × 93 covariances only, without the joint trajectories that tokens would be cut from.""",
    "s1slc_cvdl": """S1SLC_CVDL has no covariance-series mode: the SAR patch datasets are
excluded from the series for now; the loader gives single covariances.""",
    "atrnet_star": """ATRNet-STAR has no covariance-series mode: the SAR patch datasets are
excluded from the series for now; the loader gives single covariances.""",
    "mstar": """MSTAR has no covariance-series mode: the SAR patch datasets are excluded from
the series for now; the loader gives single covariances.""",
}

EXAMPLE = {
    "esc50": ('"esc50"', '"esc50", "temporal", window=172, step=86', "2 s windows"),
    "gtzan": ('"gtzan"', '"gtzan", "temporal", window=129, step=129', "1.5 s windows, no overlap"),
    "birdset_xcm": ('"birdset_xcm"', '"birdset_xcm", "temporal", window=62, step=31', "1 s windows (28 tokens)"),
    "ci4r": ('"ci4r"', '"ci4r", "temporal", window=300, step=150, n_channels=32', "longer windows, 32 bands"),
    "mvdoppler": ('"mvdoppler"', '"mvdoppler", "temporal", window=128, step=64', "4 windows of 128 frames"),
    "dopnet": ('"dopnet"', '"dopnet", "temporal", window=64, step=32', "windows of 64 frames"),
    "gsoff": ('"gsoff"', '"gsoff", "spectral", band_window=21, band_step=21', "3 windows of 21 bands"),
    "chikusei": ('"chikusei"', '"chikusei", "spectral", band_window=32, band_step=16', "windows of 32 bands"),
    "uav": ('"uav"', '"uav", "spatial", window=(10, 10), step=(5, 5)', "4 windows of 10 x 10 pixels"),
    "kaggle_wheat": ('"kaggle_wheat"', '"kaggle_wheat", "spatial", window=(16, 16), step=(16, 16), n_channels=32', "4 quadrants, 32 bands"),
    "placenta": ('"placenta"', '"placenta", "spectral", band_window=12, band_step=6', "windows of 12 bands"),
    "hyperleaf": ('"hyperleaf"', '"hyperleaf", "spatio_spectral", band_window=51, band_n_windows=4', "4 windows of 51 bands, no overlap"),
    "ntu120": ('"ntu120"', '"ntu120", "part", n_windows=4, width=0.4', "4 windows of 40 % of the sequence"),
    "pastis_r": ('"pastis_r"', '"pastis_r", "s2_dates", loader_kwargs={"max_samples_per_class": 300}', "on a subsample"),
    "rices90": ('"rices90"', '"rices90", "spectral", band_window=8, band_step=8', "8 windows of 8 bands"),
    "deephsfruit": ('"deephsfruit"', '"deephsfruit", "spectral", band_window=32, band_step=16', "windows of 32 bands"),
    "pol_insar_island": ('"pol_insar_island"', '"pol_insar_island", "spatial", window=(16, 16), step=(8, 8)', "9 patches of 16 x 16 pixels"),
    "cpazmal": ('"cpazmal"', '"cpazmal", "dates_both", window=4, step=2', "windows of 4 date pairs (p = 16)"),
    "air_polsar_seg": ('"air_polsar_seg"', '"air_polsar_seg", "descriptors_p16", token=64, token_step=32', "3 x 3 tokens of 64 px, 50 % overlap"),
}


CODE = {
    "aviris_ca_ml": """from spdnet_datasets.series import CovarianceSeries, collate_series

release = {"data_dir": "~/aviris-ca-multilabel"}  # local copy of the release
series = CovarianceSeries("aviris_ca_ml", loader_kwargs=release)  # dates: 14 tokens, p = 155
series = CovarianceSeries("aviris_ca_ml", "dates_blocks", loader_kwargs=release)  # T = 56
series = CovarianceSeries("aviris_ca_ml", "dates_blocks", band_step=4,
                          loader_kwargs=release)  # p = 39
(tokens, mask), label = series[0]""",
    "moabb": """from moabb.datasets import Cho2017
from moabb.paradigms import LeftRightImagery
from spdnet_datasets.moabb import MOABBCovariances
from spdnet_datasets.series import CovarianceSeries, collate_series

epochs = MOABBCovariances(Cho2017(), LeftRightImagery(), subjects=[1, 2])
series = CovarianceSeries(epochs)  # windows of 4C = 256 samples: 12 tokens of 64 x 64
series = CovarianceSeries(epochs, window=512)  # windows of 1 s at 512 Hz
(tokens, mask), label = series[0]""",
    "nilearn": """from spdnet_datasets.nilearn import NilearnConnectomes
from spdnet_datasets.series import CovarianceSeries, collate_series

scans = NilearnConnectomes("nki")  # Destrieux atlas, p = 148, T = 895
series = CovarianceSeries(scans)  # windows of 2p = 296 volumes: 6 tokens
series = CovarianceSeries(scans, "temporal", window=444, step=148)  # 5 windows of 3p
(tokens, mask), label = series[0]""",
}


def fmt(x):
    return f"{x:,.0f}".replace(",", " ")


VARIANTS = {"moabb": "Cho2017", "nilearn": "nki"}  # the sub-dataset a series is defined for


def stats_table(name, modes):
    rows = [d for d in STATS if d["dataset"] == name and d["mode"] in modes
            and not d.get("variant") == "ascending orbit"
            and VARIANTS.get(name, "") in (d.get("variant") or "")]
    if not rows:
        return None
    lines = ["| Mode | Samples | S (max / median) | p | n_t (median, min) | n_t / p | SPD tokens | κ (5 / 50 / 95 %) |",
             "|---|---|---|---|---|---|---|---|"]
    for d in rows:
        label = f"`{d['mode']}`" + (f" ({d['variant']})" if d.get("variant") else "")
        if "error" in d:
            lines.append(f"| {label} | {d['error'][:120]} | | | | | | |")
            continue
        k = d["kappa"]
        n = fmt(d["n_samples"])
        if d.get("n_loader") not in (None, d["n_samples"] + d.get("n_empty", 0)):
            n += f" (loader {fmt(d['n_loader'])})"  # recovered by series_samples
        if d.get("n_empty"):
            n += f", {fmt(d['n_empty'])} all-masked left out"
        if d.get("n_unassigned"):
            n += f", {fmt(d['n_unassigned'])} in no part of the split"
        lines.append(
            f"| {label} | {n} | {d['S']} / {d['S_median']:g} | {d['p']} | "
            f"{fmt(d['n_t'])} ({fmt(d['n_t_min'])}) | {d['n_t_over_p']:.1f} | "
            f"{100 * d['spd_fraction']:.2f} % | {k[0]:.1e} / {k[1]:.1e} / {k[2]:.1e} |")
    return "\n".join(lines)


def title(page):
    """The title of a dataset page (its first heading)."""
    for line in (DOC / f"{page}.md").read_text().splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return page


def _setting(k, v):
    if isinstance(v, dict):
        return f"`{k}` (a mapping of {len(v)} classes)"
    if isinstance(v, list | tuple) and len(v) > 4:
        return f"`{k}` ({len(v)} values)"
    return f'`{k}="{v}"`' if isinstance(v, str) else f"`{k}={v!r}`"


def _restriction(mode):
    items = []
    if mode.loader_defaults:
        items.append("built by name, the loader gets " + ", ".join(
            _setting(k, v) for k, v in mode.loader_defaults.items()))
    if mode.allowed:
        allowed = ", ".join(f"`{k}` in ({', '.join(f'`{v}`' for v in values)})"
                            for k, values in mode.allowed.items())
        items.append(f"restricted to {allowed}: another value raises `ValueError` (the loader "
                     "still gives its single covariances)")
    if mode.allow_small_n:
        items.append("`allow_small_n=True` by default: tokens with `n_t < 2p`, Ledoit-Wolf "
                     "(a documented derogation)")
    if mode.min_tokens > 1:
        items.append(f"a sample with fewer than {mode.min_tokens} tokens raises `ValueError`")
    if mode.from_loader:
        items.append("read from the loader instance: " + ", ".join(
            f"`{k}`" for k in mode.from_loader))
    return "; ".join(items)


def restrictions(name, modes):
    """Loader settings, restrictions and derogations of the modes, read from the registry."""
    from spdnet_datasets.series import SERIES_MODES

    texts = {m: _restriction(SERIES_MODES[name][m]) for m in modes}
    if not any(texts.values()):
        return ("None: every mode works with the loader's default settings (built by name, the "
                "loader estimates its own covariance with Ledoit-Wolf, see {doc}`/guide/series`).")
    if len(modes) > 1 and len(set(texts.values())) == 1:
        return f"- every mode: {texts[modes[0]]}."
    return "\n".join(f"- `{m}`: {x or 'none'}." for m, x in texts.items())


def overlaps(name, modes):
    """Overlap of consecutive windows per cut axis, axes named as in the diagrams."""
    from spdnet_datasets.series import SERIES_MODES
    from spdnet_datasets.series.modes import format_overlap

    sys.path.insert(0, str(ROOT / "doc/tools"))
    import series_layout

    lines = []
    for m in modes:
        mode = SERIES_MODES[name][m]
        ov = {series_layout.display(name, a): v for a, v in mode.overlap().items()}
        lines.append(f"- `{m}`: {format_overlap(ov) if ov else 'no cut axis'}")
    return "\n".join(lines)


def page_text(name, modes):
    page = PAGES.get(name, name)
    default, override, what = EXAMPLE.get(name, (None, None, None))
    limits = (f"\n## Known limits\n\n{LIMITS[name]}\n" if name in LIMITS else "")
    figs = "\n\n".join(
        f"### `{m}`" + (" (default)" if i == 0 else "")
        + f"\n\n```{{dataset-figure}} {page}/series_{m}\n```" for i, m in enumerate(modes))
    stats = stats_table(name, modes)
    months = sorted({d["_month"] for d in STATS if d["dataset"] == name and d["mode"] in modes},
                    key=lambda m: m.startswith("December"))
    when = " and ".join(months) if months else DATE
    stats_text = (f"""Measured on the real data (BERTHA, {when}, default parameters of each mode,
`describe()`): number of samples, tokens per series, observations per token among the
unmasked tokens, fraction of SPD (unmasked) tokens and condition number κ of the unmasked
tokens. Samples: the series exposed (samples whose tokens are all masked are left out and
counted; samples in no part of the recommended split, such as a guard band, are counted).

{stats}""" if stats else "Not measured: no copy of the data can feed these modes.")
    usage = (f"""Every default can be overridden by name:

```python
from spdnet_datasets.series import CovarianceSeries, collate_series

series = CovarianceSeries({default})
series = CovarianceSeries({override})  # {what}
(tokens, mask), label = series[0]
```""" if name not in CODE else f"""{"The loader needs the release (pass its local copy); every default can be overridden:" if name == "aviris_ca_ml" else "The adapter is built from objects, so the series wraps an instance; every default" + chr(10) + "can be overridden:"}

```python
{CODE[name]}
```""")
    return f"""<!-- covariance-series page: generated by write_sections.py, edit that script -->
# {title(page)} covariance series

{{class}}`~spdnet_datasets.series.CovarianceSeries` cuts each {SAMPLE[name]} of
{{doc}}`{title(page)} </datasets/{page}>` into a series of covariance tokens. How the series
are built: {{doc}}`/guide/series`; every dataset with series: {{doc}}`index`.

## What a token is

The modes and their defaults come from the registry; the first one is the default.

```{{series-table}} {name}
```

{NOTES[name]}

## Diagrams

How to read them: {{ref}}`series-diagrams`. Blue: variables of the covariance (p); orange:
observations of a token (n_t); green: the token axis (S) and the windows; the highlighted
token is filled, and a real sample is drawn on the front face.

{figs}

## Overlap

Share of a window shared with the next one, per cut axis:

{overlaps(name, modes)}

## Measured statistics

{stats_text}

## Restrictions

{restrictions(name, modes)}
{limits}
## Usage

{usage}
"""


def pointer(name, modes):
    from spdnet_datasets.series import SERIES_MODES

    page = PAGES.get(name, name)
    default = SERIES_MODES[name][modes[0]]
    _, p, _ = default.nominal()
    n = len(modes)
    return f"""<!-- covariance-series: pointer generated by write_sections.py -->
## Covariance series

{{class}}`~spdnet_datasets.series.CovarianceSeries` cuts each {SAMPLE[name]} into a series of
covariance tokens: {n} mode{"s" if n > 1 else ""}, default `{modes[0]}` (tokens of {p} × {p}).
Modes, diagrams, measured statistics and usage: {{doc}}`/series/{page}`.
<!-- /covariance-series -->
"""


def no_series(name):
    return f"""<!-- covariance-series: generated section, edit write_sections.py -->
## Covariance series

{NO_SERIES[name]} See {{doc}}`/series/index` for the datasets with series.
<!-- /covariance-series -->
"""


def main():
    from spdnet_datasets.series import SERIES_MODES

    SERIES.mkdir(exist_ok=True)
    for name, modes in [*SERIES_MODES.items(), *((n, None) for n in NO_SERIES)]:
        page = PAGES.get(name, name)
        path = DOC / f"{page}.md"
        text = path.read_text()
        if modes is not None:
            modes = list(modes)
            spath = SERIES / f"{page}.md"
            if spath.exists() and spath.read_text().startswith(
                    "<!-- covariance-series page: written by hand"):
                print(spath.name, "(series page written by hand: left as is)")
            elif "<!-- covariance-series: written by hand" in text:
                raise SystemExit(f"{path}: move its hand-written block to {spath} first")
            else:
                spath.write_text(page_text(name, modes))
                print("series/" + spath.name)
            new = pointer(name, modes)
        else:
            new = no_series(name)
        if "<!-- covariance-series" in text:
            text = re.sub(r"<!-- covariance-series.*?<!-- /covariance-series -->\n", new, text,
                          flags=re.S)
        elif "\n## How to cite" in text:
            text = text.replace("\n## How to cite", "\n" + new + "\n## How to cite", 1)
        else:
            text = text.rstrip("\n") + "\n\n" + new
        path.write_text(text)
        print("datasets/" + path.name)


main()
