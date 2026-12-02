"""Registry of the covariance-series modes of each dataset.

``SERIES_MODES[dataset][mode]`` is a :class:`SeriesMode`; the first mode of a dataset is its
default. A mode says where the structured sample comes from (``source``, by default the
``structured_raw(i)`` hook of the loader), how it is cut into tokens (``tokenize``), and the
default parameters, chosen by rules only (no benchmark):

1. ``n_t >= 2p`` for every token, ``>= 4p`` when the data allow it;
2. tokens that cover the whole sample, with 0 or 50 % overlap;
3. a number of tokens S between 4 and 32;
4. ``p`` from the atlas or the user's recommendations when they exist;
5. a degenerate token (too few observations, constant, not SPD) becomes a masked identity token.

Every default can be overridden: ``CovarianceSeries(name, mode, **params)``.

Importing this module reads no data and imports no loader (the documentation builds the
tables of :doc:`/series/index` from it).
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from . import tokenizers as tok

__all__ = ["FAMILIES", "SERIES_MODES", "SeriesMode", "format_overlap", "get_mode",
           "window_overlap"]

FAMILIES = ("temporal", "vision")


def structured_raw(ds, i):
    """Default source: the ``structured_raw(i)`` hook of the wrapped loader."""
    return ds.structured_raw(i)


@dataclass(frozen=True)
class SeriesMode:
    """One way of cutting the samples of a dataset into a covariance series.

    Attributes
    ----------
    name : str
        Mode name (``"temporal"``, ``"spectral"``, ...).
    tokenize : callable
        ``tokenize(x, **params) -> (observations, positions)``,
        built on :mod:`spdnet_datasets.series.tokenizers`.
    axes : tuple of str
        Names of the axes of the structured sample (``("T", "F")``, ``("H", "W", "B")``).
    defaults : dict
        Default parameters of ``tokenize`` (all of them; any can be overridden).
    description : str
        One line: what a token is.
    example_shape : tuple of int
        Typical shape of a structured sample, used by the documentation tables and diagrams.
    loader_defaults : dict
        Loader arguments the mode needs (e.g. ``features="logmel"``): used when the loader is
        built by name, and checked against a loader instance.
    family : {"temporal", "vision"}
        ``"temporal"``: a time series of covariances (tokens ordered along time: audio frames,
        radar time windows, dates). ``"vision"``: tokens "as in a vision transformer", windows
        of one measurement (spatial and/or spectral windows of a hyperspectral cube, sub-bands
        of a whole recording). The two families are never mixed in the tables.
    estimator : str
        Default covariance estimator of the tokens.
    allow_small_n : bool
        Default of ``allow_small_n``: ``True`` only for the documented derogations of R23
        (large-p tokens with ``n_t < 2p``, Ledoit-Wolf).
    source : callable(ds, i) -> array
        Structured sample ``i`` of the wrapped loader (unscaled).
    prepare : callable(x) -> x, optional
        Per-sample transform applied before the standardisation and the tokenizer
        (skeleton centred on its root joint, rotated into the body frame...).
    standardize : {None, "last", "element"}
        Divide by standard deviations fitted on the training samples of the split (after
        removing the means): ``"last"`` one per variable of the last axis, ``"element"`` one
        per element of the trailing axes (per joint and coordinate).
    drop_invalid : bool
        Drop the observations that are all zero or not finite (image background) before
        estimating each token.
    min_n_over_p : float
        Smallest ``n_t / p`` accepted without ``allow_small_n``.
    min_tokens : int
        Fewest tokens of a typical sample: below, ``CovarianceSeries`` raises ``ValueError``
        (an EEG epoch or an fMRI scan too short for its windows).
    from_loader : tuple of str
        Tokenizer parameters read from the wrapped loader (attribute of the same name, e.g.
        the sampling rate ``sfreq``) unless passed explicitly; their ``defaults`` are typical
        values, used by the documentation only.
    allowed : dict
        Loader settings the mode is restricted to, ``{attribute: allowed values}``; the
        attribute may be a dotted path (``"dataset.code"`` for a MOABB dataset object).
        Checked against the loader built by name (before it is built) and against a loader
        instance; another value raises ``ValueError`` (the loader itself still gives its
        single covariances).
    count_distinct : bool
        Count the distinct observation rows of a token (after ``drop_invalid``) for the
        ``2p`` rule: a token with fewer than ``2p`` distinct rows is masked, however many
        duplicated rows it has (resampled pixels of AVIRIS).
    """

    name: str
    tokenize: Callable
    axes: tuple
    defaults: dict
    description: str
    example_shape: tuple
    family: str = "vision"
    estimator: str = "scm"
    allow_small_n: bool = False
    loader_defaults: dict = field(default_factory=dict)
    source: Callable = structured_raw
    prepare: Callable | None = None
    standardize: str | None = None
    drop_invalid: bool = False
    min_n_over_p: float = 2.0
    min_tokens: int = 1
    from_loader: tuple = ()
    allowed: dict = field(default_factory=dict)
    count_distinct: bool = False

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {self.family!r}")
        if self.standardize not in (None, "last", "element"):
            raise ValueError(f"standardize must be None, 'last' or 'element', got "
                             f"{self.standardize!r}")

    def resolve(self, **params):
        """Default parameters updated with ``params`` (unknown names raise ``ValueError``)."""
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"mode {self.name!r} has no parameter {sorted(unknown)}; "
                             f"parameters: {sorted(self.defaults)}")
        return {**self.defaults, **params}

    def nominal(self, shape=None, **params):
        """``(S, p, n_t)`` for a sample of ``shape`` (default ``example_shape``), every observation
        valid; ``n_t`` is the smallest token."""
        x = np.zeros(shape or self.example_shape, dtype=np.float32)
        if self.prepare is not None:
            x = self.prepare(x)
        obs, _ = self.tokenize(x, **self.resolve(**params))
        return len(obs), obs[0].shape[1], min(len(o) for o in obs)

    def overlap(self, shape=None, **params):
        """Overlap of consecutive token windows along each cut axis, ``{axis: fraction}``.

        Computed from the token positions of a sample of ``shape`` (default
        ``example_shape``) with the default parameters updated by ``params``: along each axis
        cut into several windows, the median over consecutive distinct windows of the shared
        length divided by the window length (``0.5`` for a window of 86 frames with a step of
        43; ``0.0`` for band windows whose step equals their width). Axes that are not cut,
        or cut into sets of indices (NTU body parts), are left out.
        """
        x = np.zeros(shape or self.example_shape, dtype=np.float32)
        if self.prepare is not None:
            x = self.prepare(x)
        _, pos = self.tokenize(x, **self.resolve(**params))
        return window_overlap(pos, self.axes)


def window_overlap(positions, axes):
    """``{axis: overlap}`` of token ``positions`` (see :meth:`SeriesMode.overlap`)."""
    out = {}
    for k, axis in enumerate(axes):
        spans = sorted({tuple(p[k]) for p in positions
                        if k < len(p) and not isinstance(p[k], list)})
        if len(spans) < 2:
            continue
        shared = [max(0, b0 - a1) / max(b0 - a0, 1)
                  for (a0, b0), (a1, _) in zip(spans[:-1], spans[1:], strict=True)]
        out[axis] = float(np.median(shared))
    return out


def format_overlap(overlap):
    """``"T 50 %, F 0 %"`` for ``{"T": 0.5, "F": 0.0}``; ``"--"`` when no axis is cut."""
    return ", ".join(f"{axis} {100 * v:.0f} %" for axis, v in overlap.items()) or "--"


# ---------------------------------------------------------------------------
# Tokenize functions of the modes (keyword parameters = the mode defaults)


def _temporal(x, *, window=None, step=None, n_windows=None, n_channels=None, cover=True):
    return tok.temporal(tok.pool_channels(x, n_channels), window, step, n_windows, cover)


def _spectral(x, *, band_window, band_step=None, n_windows=None, cover=True):
    return tok.spectral(x, band_window, band_step, n_windows, cover)


def _spectro_temporal(x, *, n_windows=4, window=None, step=None, band_window=16,
                      band_step=None):
    return tok.spectro_temporal(x, {"window": window, "step": step, "n_windows": n_windows},
                                {"band_window": band_window, "band_step": band_step})


def _spatial(x, *, window, step=None, n_windows=None, n_channels=None):
    return tok.spatial(tok.pool_channels(x, n_channels), window, step, n_windows)


def _spatio_spectral(x, *, window, step=None, n_windows=None, band_window, band_step=None,
                     band_n_windows=None):
    return tok.spatio_spectral(x, {"window": window, "step": step, "n_windows": n_windows},
                               {"band_window": band_window, "band_step": band_step,
                                "n_windows": band_n_windows})


# ---------------------------------------------------------------------------
# Families of datasets


def _overlap_text(window, step):
    """``"50 % overlap"`` for a window and its step (``"no overlap"`` when they are equal)."""
    share = 1 - step / window
    return "no overlap" if share <= 0 else f"{100 * share:.0f} % overlap"


def _spectrogram_modes(shape, *, window, step, n_channels, loader_spectral=None,
                       estimator="scm", unit="frames", cover=True):
    """Modes of a (T, F) sample: audio frames x MFCC / log-mel, micro-Doppler time x bins."""
    loader_spectral = loader_spectral or {}
    mel_shape = (shape[0], 64) if loader_spectral else shape
    cut = (f"window of {window} {unit} (step {step}, {_overlap_text(window, step)}"
           + (", end not padded)" if not cover else ")"))
    return {
        "temporal": SeriesMode(
            "temporal", _temporal, ("T", "F"),
            {"window": window, "step": step, "n_windows": None, "n_channels": n_channels,
             "cover": cover},
            f"{cut}; variables = the F channels"
            + (f" pooled into {n_channels}" if n_channels else ""), shape,
            family="temporal", estimator=estimator),
        "spectro_temporal": SeriesMode(
            "spectro_temporal", _spectro_temporal, ("T", "F"),
            {"n_windows": 4, "window": None, "band_window": 16, "band_step": 16},
            "4 time windows (50 % overlap in time) x sub-bands of 16 channels (no overlap "
            "between bands), time-major", mel_shape, family="temporal", estimator=estimator,
            loader_defaults=loader_spectral),
    }


def _patch_modes(shape, *, band_window=16, band_step=8, window, step, n_channels, half,
                 band_window_ss=16, estimator="scm"):
    """Modes of an (H, W, B) hyperspectral patch (all of the "vision" family)."""
    return {
        "spectral": SeriesMode(
            "spectral", _spectral, ("H", "W", "B"),
            {"band_window": band_window, "band_step": band_step, "n_windows": None,
             "cover": True},
            f"window of {band_window} bands (step {band_step}); observations = the pixels",
            shape, estimator=estimator, drop_invalid=True),
        "spatial": SeriesMode(
            "spatial", _spatial, ("H", "W", "B"),
            {"window": window, "step": step, "n_windows": None, "n_channels": n_channels},
            f"{window[0]} x {window[1]} sub-window (step {step[0]}); variables = the bands"
            + (f" pooled into {n_channels}" if n_channels else ""), shape,
            estimator=estimator, drop_invalid=True),
        "spatio_spectral": SeriesMode(
            "spatio_spectral", _spatio_spectral, ("H", "W", "B"),
            {"window": half, "step": half, "n_windows": None, "band_window": band_window_ss,
             "band_step": band_window_ss, "band_n_windows": None},
            f"{half[0]} x {half[1]} quadrant x window of {band_window_ss} bands, spatial-major",
            shape, estimator=estimator, drop_invalid=True),
    }


def _variant(mode, name, description, **changes):
    """Copy of ``mode`` under another name, with other defaults (``defaults=``) or attributes."""
    defaults = {**mode.defaults, **changes.pop("defaults", {})}
    return replace(mode, name=name, description=description, defaults=defaults, **changes)


def _large_p_spectral(modes, windows):
    """R23 (``real/series_large_p.py``, ``experiments/real_data.py``): spectral windows of
    48 / 64 / 96 bands, ``{p: band_step}``."""
    for p, step in windows.items():
        modes[f"spectral_w{p}"] = _variant(
            modes["spectral"], f"spectral_w{p}",
            f"R23 large p: window of {p} bands (step {step}, end not padded, as in R23); "
            "observations = the pixels",
            defaults={"band_window": p, "band_step": step, "cover": False})
    return modes


_AUDIO_LOGMEL = {"features": "logmel"}


def _dopnet_bands(ds, i):
    """Dop-NET source: 128 central Doppler bins in 16 bands (``real.series.dopnet_series``)."""
    return ds.doppler_bands(i)


# BirdSet: 15 s excerpt centred on the first detected event (loader crop_s=15, 934 frames);
# whole recordings last up to minutes. Ledoit-Wolf: the log-mel floor at -80 dB makes the SCM
# of 18 % of the spectro_temporal tokens singular. A fixed time window (not n_windows) keeps
# the windows of the short recordings (23 % last less than 15 s) as long as the others; such
# recordings give fewer tokens, padded with masked tokens by collate_series.
_BIRDSET = _spectrogram_modes((934, 20), window=124, step=62, n_channels=None,
                              loader_spectral=_AUDIO_LOGMEL, estimator="ledoit_wolf",
                              cover=False)
_BIRDSET["temporal"] = replace(
    _BIRDSET["temporal"],
    description="15 s excerpt: windows of 124 frames = 2 s (step 62, 50 % overlap, end not "
                "padded); variables = the 20 MFCC")
_BIRDSET["spectro_temporal"] = _variant(
    _BIRDSET["spectro_temporal"], "spectro_temporal",
    "15 s excerpt: time windows of 208 frames (step 104, 50 % overlap, the last one flush "
    "with the end: 8 windows) x 4 sub-bands of 16 log-mel bands (no overlap between bands), "
    "time-major", defaults={"n_windows": None, "window": 208, "step": 104},
    example_shape=(934, 64))
_BIRDSET = {name: replace(mode, loader_defaults={**mode.loader_defaults, "crop_s": 15})
            for name, mode in _BIRDSET.items()}

SERIES_MODES = {
    # audio: frames x 20 MFCC (temporal) or x 64 log-mel bands (spectro_temporal); windows of
    # 1 s / 3 s
    "esc50": _spectrogram_modes((427, 20), window=86, step=43, n_channels=None,
                                loader_spectral=_AUDIO_LOGMEL),
    "gtzan": _spectrogram_modes((2584, 20), window=258, step=129, n_channels=None,
                                loader_spectral=_AUDIO_LOGMEL),
    "birdset_xcm": _BIRDSET,  # 15 s excerpt, see above
    # micro-Doppler: time x Doppler bins of the loader
    # CI4R (real.series.ci4r_series): central half of the Doppler axis in 16 bands, 13 windows
    # of 200 columns, Ledoit-Wolf
    "ci4r": _spectrogram_modes((1475, 64), window=200, step=100, n_channels=16,
                               estimator="ledoit_wolf", unit="columns", cover=False),
    "mvdoppler": _spectrogram_modes((256, 64), window=64, step=32, n_channels=16),
    "dopnet": _spectrogram_modes((180, 48), window=48, step=24, n_channels=16, cover=False),
    # hyperspectral patches: H x W x bands of the loader
    "gsoff": _patch_modes((15, 15, 63), window=(8, 8), step=(4, 4), n_channels=16, half=(8, 8)),
    "chikusei": _patch_modes((15, 15, 64), window=(8, 8), step=(4, 4), n_channels=16,
                             half=(8, 8)),
    "uav": _large_p_spectral(
        _patch_modes((15, 15, 100), window=(8, 8), step=(4, 4), n_channels=16, half=(8, 8),
                     estimator="ledoit_wolf"), {48: 8, 64: 6}),
    "kaggle_wheat": _large_p_spectral(
        _patch_modes((32, 32, 107), window=(16, 16), step=(8, 8), n_channels=16,
                     half=(16, 16), estimator="ledoit_wolf"), {48: 8, 64: 8}),
    "placenta": _patch_modes((24, 24, 37), band_window=8, band_step=4, window=(12, 12),
                             step=(6, 6), n_channels=None, half=(12, 12), band_window_ss=8),
}

# Dop-NET temporal (real.series.dopnet_series): log power of the 128 central bins in 16 bands,
# read again from the .mat files; windows of 48 frames, step 24; identity padding
# (collate_series). spectro_temporal cuts the 48 energy-band channels of the loader.
SERIES_MODES["dopnet"]["temporal"] = _variant(
    SERIES_MODES["dopnet"]["temporal"], "temporal",
    "window of 48 frames (step 24, 50 % overlap, end not padded); variables = the 128 central "
    "Doppler bins in 16 bands",
    defaults={"n_channels": None}, source=_dopnet_bands, example_shape=(180, 16))

# spatio_spectral of UAV-HSI-Crop, Kaggle wheat and Placenta: larger p, shorter series (R23:
# the SPD advantage of spectral windows grows with p); band windows spread evenly over the
# bands (band_n_windows), measured on the real samples (November 2026)
SERIES_MODES["kaggle_wheat"]["spatio_spectral"] = _variant(
    SERIES_MODES["kaggle_wheat"]["spatio_spectral"], "spatio_spectral",
    "4 quadrants of 16 x 16 pixels (no overlap) x 3 windows of 48 bands spread evenly over "
    "the 107 (starts 0, 30, 59: about 39 % overlap), spatial-major",
    defaults={"band_window": 48, "band_step": None, "band_n_windows": 3})
SERIES_MODES["uav"]["spatio_spectral"] = _variant(
    SERIES_MODES["uav"]["spatio_spectral"], "spatio_spectral",
    "2 halves of 8 x 15 pixels (rows 0-8 and 7-15: one shared row) x 4 windows of 32 bands "
    "spread evenly over the 100 (starts 0, 23, 45, 68: about 28 % overlap), spatial-major",
    defaults={"window": (8, 15), "step": (8, 15), "band_window": 32, "band_step": None,
              "band_n_windows": 4})
SERIES_MODES["placenta"]["spatio_spectral"] = _variant(
    SERIES_MODES["placenta"]["spatio_spectral"], "spatio_spectral",
    "4 quadrants of 12 x 12 pixels (no overlap) x 2 windows of 24 bands (starts 0 and 13: "
    "46 % overlap) covering the 37, spatial-major",
    defaults={"band_window": 24, "band_step": None, "band_n_windows": 2})

# HyperLeaf: whole image 48 x 352 x 204, user example first (6 spatial x 4 band windows)
_HYPERLEAF = (48, 352, 204)
SERIES_MODES["hyperleaf"] = _large_p_spectral({
    "spatio_spectral": SeriesMode(
        "spatio_spectral", _spatio_spectral, ("H", "W", "B"),
        {"window": (48, 58), "step": None, "n_windows": (1, 6), "band_window": 48,
         "band_step": None, "band_n_windows": 5},
        "6 windows of 48 x 58 pixels along the leaf x 5 windows of 48 bands (starts 0, 39, "
        "78, 117, 156: the 204 bands covered), spatial-major; observations = the leaf pixels",
        _HYPERLEAF, drop_invalid=True),
    "spatial": SeriesMode(
        "spatial", _spatial, ("H", "W", "B"),
        {"window": (48, 58), "step": None, "n_windows": (1, 6), "n_channels": None},
        "6 windows of 48 x 58 pixels along the leaf, all 204 bands; observations = the leaf "
        "pixels", _HYPERLEAF, drop_invalid=True),
    "spectral": SeriesMode(
        "spectral", _spectral, ("H", "W", "B"),
        {"band_window": 16, "band_step": 8, "n_windows": None, "cover": True},
        "window of 16 bands (step 8); observations = the leaf pixels", _HYPERLEAF,
        drop_invalid=True),
}, {48: 16, 64: 16, 96: 16})


# ---------------------------------------------------------------------------
# Skeletons (NTU RGB+D 120): sample = (T, 25, 3) camera coordinates of body 0. Parameters of
# real/series_ntu.py and real/series_large_p.py. HDM05 has no series mode: its copies hold
# covariances only, no raw trajectories.

from ..real.series_large_p import NTU_JOINTS_15  # noqa: E402
from ..real.series_ntu import (  # noqa: E402
    NTU_JOINTS_16,
    NTU_LONG_ACTIONS,
    NTU_PARTS,
    body_frame,
)


def _root_centred_25(x):
    return x - x[:, :1]


def _body_frame_16(x):
    return body_frame(x - x[:, :1])[:, list(NTU_JOINTS_16)]


def _width_windows(T, width, n_windows, minimum=4):
    w = max(int(round(T * width)), minimum)
    return tok.axis_windows(T, w, n_windows=n_windows)


def _parts_in_windows(x, *, parts, width=1 / 3, n_windows=6, min_window=None):
    """Window-major: every body part of the first window, then of the second... A window
    lasts ``width`` of the sequence but at least ``min_window`` frames (default ``2p`` of the
    largest part, so that a short sequence gives overlapping windows rather than masked
    tokens; ``min_window=4`` gives the former windows)."""
    if min_window is None:
        min_window = 2 * 3 * max(len(j) for j in parts.values())
    obs, pos = [], []
    for a, b in _width_windows(len(x), width, n_windows, min(min_window, len(x))):
        w = x[a:b]
        for joints in parts.values():
            obs.append(w[:, list(joints)].reshape(b - a, -1))
            pos.append([(a, b), list(joints), (0, 3)])  # list: a set of joints
    return obs, pos


def _axis_covariance(x, *, width=1 / 3, n_windows=4):
    """Per window and per body axis (lateral, vertical, sagittal): covariance between joints."""
    obs, pos = [], []
    w = int(len(x) * width)
    for a, b in tok.axis_windows(len(x), max(w, 1), n_windows=n_windows):
        for axis in range(3):
            obs.append(x[a:b, :, axis])
            pos.append([(a, b), (0, x.shape[1]), (axis, axis + 1)])
    return obs, pos


def _windows_all_joints(x, *, joints=None, n_windows=8):
    """R23 ``ntu_window_series``: windows of a quarter of the sequence, evenly spread, over
    the 3 x J coordinates (camera axes, not centred)."""
    J = list(joints) if joints is not None else (0, x.shape[1])
    x = x if joints is None else x[:, list(joints)]
    obs, pos = tok.temporal(x.reshape(len(x), -1), max(len(x) // 4, 3), n_windows=n_windows)
    return obs, [[p[0], J, (0, 3)] for p in pos]


def _skeleton_modes(shape):
    return {
        "axis": SeriesMode(
            "axis", _axis_covariance, ("T", "J", "C"),
            {"width": 1 / 3, "n_windows": 4},
            "4 windows of a third of the sequence, evenly spread (about 33 % overlap) x 3 "
            "body axes (lateral, vertical, sagittal): covariance between 16 joints in the body "
            "frame, window-major", shape, family="temporal", estimator="ledoit_wolf",
            prepare=_body_frame_16, standardize="element"),
        "window_p45": SeriesMode(
            "window_p45", _windows_all_joints, ("T", "J", "C"),
            {"joints": NTU_JOINTS_15, "n_windows": 8},
            "R23 large p: 8 windows of a quarter of the sequence, evenly spread "
            "(about 58 % overlap), 15 joints (p = 45, n_t < 2p, Ledoit-Wolf)", shape,
            family="temporal", estimator="ledoit_wolf", allow_small_n=True),
        "part": SeriesMode(
            "part", _parts_in_windows, ("T", "J", "C"),
            {"parts": NTU_PARTS, "width": 1 / 3, "n_windows": 6, "min_window": None},
            "6 windows of a third of the sequence (at least 2p = 24 frames), evenly spread "
            "(about 60 % overlap) x 5 body parts of 4 joints (p = 12), root-centred and "
            "standardised coordinates, window-major", shape,
            family="temporal", estimator="ledoit_wolf", prepare=_root_centred_25,
            standardize="element"),
    }


# Sequences of real/series_ntu.py: actions A001-A010, at most 300 per class (median 76
# frames); the axis mode keeps the 11 long actions and, as ntu_axis_series, the sequences of at
# least 96 frames (median 130 frames): a window of a third of 96 frames holds 32 = 2p frames.
_NTU_SELECTION = {"classes": [f"A{a:03d}" for a in range(1, 11)], "max_samples_per_class": 300}
_NTU_LONG = {"classes": [f"A{a:03d}" for a in NTU_LONG_ACTIONS], "max_samples_per_class": None,
             "min_frames": 96}
SERIES_MODES["ntu120"] = {
    name: replace(mode, loader_defaults=_NTU_LONG if name == "axis" else _NTU_SELECTION,
                  example_shape=(130, 25, 3) if name == "axis" else mode.example_shape)
    for name, mode in _skeleton_modes((76, 25, 3)).items()}

# ---------------------------------------------------------------------------
# PASTIS-R parcels: (dates or periods, pixels, variables)


def _pastis_s2(ds, i):
    return ds.s2_dates(i, 24)


SERIES_MODES["pastis_r"] = {
    "s2_dates": SeriesMode(
        "s2_dates", _temporal, ("T", "N", "B"),
        {"window": 1, "step": 1, "n_windows": None, "n_channels": None, "cover": False},
        "one token per date of a 24-date calendar grid (nearest S2 acquisition of the tile, "
        "no overlap): covariance of the 10 bands over the parcel pixels", (24, 66, 10),
        family="temporal",
        estimator="ledoit_wolf", source=_pastis_s2),
}

# ---------------------------------------------------------------------------
# Objects (rice grains, fruits): bounding box (h, w, B), 0 outside the object

SERIES_MODES["rices90"] = {
    "spectral": SeriesMode(
        "spectral", _spectral, ("H", "W", "B"),
        {"band_window": 16, "band_step": 8, "n_windows": None, "cover": True},
        "window of 16 binned bands (step 8); observations = the grain pixels", (21, 17, 64),
        drop_invalid=True),
    "spatial": SeriesMode(
        "spatial", _spatial, ("H", "W", "B"),
        {"window": (0.5, 0.5), "step": (0.5, 0.5), "n_windows": None, "n_channels": 16},
        "4 quadrants of the grain box, the 64 bands pooled into 16 (p = 64 gives about 100 "
        "pixels for 2p = 128)", (21, 17, 64), drop_invalid=True),
    "spatio_spectral": SeriesMode(
        "spatio_spectral", _spatio_spectral, ("H", "W", "B"),
        {"window": (0.5, 1.0), "step": (0.5, 1.0), "n_windows": None, "band_window": 32,
         "band_step": 32, "band_n_windows": None},
        "2 halves of the grain box along its rows, the long axis of the grain (one shared row "
        "when the height is odd) x 2 windows of 32 binned bands (no overlap), spatial-major",
        (21, 17, 64), drop_invalid=True),
}
# ---------------------------------------------------------------------------
# HyperPistachio (HyperPistachioDataset.structured_raw: the cube cropped to the pistachio,
# 0 outside its mask, 462 bands): tokens = the windows of 32 x 32 pixels on a grid of
# step 16 that lie entirely in the nut (2 541 in all, 20 to 71 per pistachio, as the
# window unit of the loader), one band in 6 kept (p = 77): the patches of a vision
# transformer. S varies with the size of the nut: padded with masked tokens.


def _inner_windows(x, *, window=32, step=None, decimate=6):
    """Windows of ``window`` pixels on a grid of step ``step`` (default ``window // 2``) whose
    pixels are all non-zero (inside the object), row-major; variables = one band in
    ``decimate``. A sample without background (no zero pixel) is covered entirely."""
    step = step or max(window // 2, 1)
    inside = np.any(x != 0, axis=-1)
    if not inside.any():
        inside = np.ones(x.shape[:2], dtype=bool)
    S = np.zeros((inside.shape[0] + 1, inside.shape[1] + 1), dtype=np.int64)
    S[1:, 1:] = np.cumsum(np.cumsum(inside, axis=0), axis=1)
    full = (S[window:, window:] - S[:-window, window:] - S[window:, :-window]
            + S[:-window, :-window]) == window * window
    bands = np.arange(x.shape[-1])[::decimate]
    obs, pos = [], []
    for r0 in range(0, full.shape[0], step):
        for c0 in range(0, full.shape[1], step):
            if full[r0, c0]:
                obs.append(x[r0:r0 + window, c0:c0 + window][..., bands].reshape(-1, len(bands)))
                pos.append([(r0, r0 + window), (c0, c0 + window), (0, x.shape[-1])])
    return obs, pos


SERIES_MODES["hyperpistachio"] = {
    "inner_windows": SeriesMode(
        "inner_windows", _inner_windows, ("H", "W", "B"),
        {"window": 32, "step": 16, "decimate": 6},
        "windows of 32 x 32 pixels (step 16) entirely inside the pistachio, one band in 6 "
        "(p = 77): 20 to 71 tokens per nut (median 49); classification tasks only",
        (128, 280, 462), loader_defaults={"unit": "pistachio"},
        allowed={"task": ("coarse", "fine")}),
}

SERIES_MODES["deephsfruit"] = {
    "spectral": SeriesMode(
        "spectral", _spectral, ("H", "W", "B"),
        {"band_window": 16, "band_step": 8, "n_windows": None, "cover": True},
        "window of 16 bands (step 8, T = 27); observations = the fruit pixels",
        (250, 192, 224), drop_invalid=True,
        loader_defaults={"classification_mode": "ripeness"}),
    "spatio_spectral": SeriesMode(
        "spatio_spectral", _spatio_spectral, ("H", "W", "B"),
        {"window": (0.5, 0.5), "step": (0.5, 0.5), "n_windows": None, "band_window": 32,
         "band_step": 32, "band_n_windows": None},
        "4 quadrants of the fruit box x windows of 32 bands, spatial-major", (250, 192, 224),
        drop_invalid=True, loader_defaults={"classification_mode": "ripeness"}),
}

# ---------------------------------------------------------------------------
# Pol-InSAR-Island (real.series_sar.polinsar_logpower_series): 4 x 4 patches of 8 x 8 m of
# a 32 x 32 cell, the 12 log-powers (6 per band, L and S), standardised, Ledoit-Wolf

SERIES_MODES["pol_insar_island"] = {
    "spatial": SeriesMode(
        "spatial", _spatial, ("H", "W", "F"),
        {"window": (8, 8), "step": (8, 8), "n_windows": None, "n_channels": None},
        "4 x 4 patches of 8 x 8 pixels, row-major; variables = the 12 log-powers (L and S)",
        (32, 32, 12), estimator="ledoit_wolf", standardize="last"),
}

# ---------------------------------------------------------------------------
# CPAZMaL: 12 x 12 pixel blocks of a parcel, every common dual-polarisation date
# (CPAZMaLDataset.date_stack: (dates, block pixels, polarisations), invalid pixel-dates NaN)


def _date_windows(x, *, window=12, step=6, cover=True):
    """Windows of dates on ``x`` (T, N, V); variables = the V channels on the dates of the
    window, channel-major (HH dates, then HV dates); observations = the N pixels."""
    obs, pos = [], []
    for a, b in tok.axis_windows(x.shape[0], window, step, cover=cover):
        obs.append(np.transpose(x[a:b], (1, 2, 0)).reshape(x.shape[1], -1))
        pos.append([(a, b), (0, x.shape[1]), (0, x.shape[2])])
    return obs, pos


def _cpazmal_both(ds, i):
    return ds.date_stack(i, orbit="both")


_CPAZMAL_BLOCKS = {"block": 12, "n_dates": 12, "min_pixels": 48}
SERIES_MODES["cpazmal"] = {
    "dates_both": SeriesMode(
        "dates_both", _date_windows, ("T", "N", "P"), {"window": 6, "step": 3, "cover": True},
        "both orbits: the 21 ascending dates, each paired with a distinct descending date "
        "(2 to 13 days apart, median 2); windows of 6 pairs (step 3, 50 % overlap); "
        "variables = HH and HV of both orbits on the 6 pairs (p = 24); observations = the "
        "block pixels valid in both orbits",
        (21, 144, 4), family="temporal", source=_cpazmal_both, drop_invalid=True,
        loader_defaults=_CPAZMAL_BLOCKS),
}

# ---------------------------------------------------------------------------
# AIR-PolSAR-Seg: polarimetric descriptors of imagettes (AIRPolSARSegDataset.descriptors,
# spdnet_datasets.sar.polsar_descriptors): the source is the grid (R, C, p) of the descriptor
# vectors of the imagettes of a cell, standardised on the training imagettes; a token is a
# square window of the cell and its observations are the imagettes entirely inside it.
# S1SLC_CVDL, ATRNet-STAR and MSTAR have no series mode.

#: Imagette size and step (pixels) of each descriptor set (polsar_descriptors.SETTINGS).
_AIR_IMAGETTES = {"p16": (8, 4), "p48": (16, 8)}


def _imagette_windows(kind):
    size, istep = _AIR_IMAGETTES[kind]

    def _imagette_windows(x, *, token, token_step=None):
        """Windows of ``token`` pixels (step ``token_step``, default ``token``) on the grid of
        imagette descriptors ``x`` (R, C, p), row-major; observations = the imagettes
        entirely inside the window. Positions are in imagette-grid units."""
        token_step = token_step or token
        if (token - size) % istep or token_step % istep or token < size:
            raise ValueError(f"token ({token}) and token_step ({token_step}) must fit the "
                             f"imagettes of {size} px at step {istep}")
        w, st = (token - size) // istep + 1, token_step // istep
        return tok.spatial(x, (w, w), (st, st))

    return _imagette_windows


def _air_p16(ds, i):
    return ds.descriptors(i, "p16")


def _air_p48(ds, i):
    return ds.descriptors(i, "p48")


SERIES_MODES["air_polsar_seg"] = {
    "descriptors_p16": SeriesMode(
        "descriptors_p16", _imagette_windows("p16"), ("H", "W", "F"),
        {"token": 32, "token_step": 32},
        "cells of 128 px: 4 x 4 tokens of 32 x 32 px (no overlap), row-major; observations = "
        "the 49 imagettes of 8 x 8 px (step 4) inside the token; variables = 16 polarimetric "
        "descriptors (dB statistics of HH, X = (HV + VH) / 2 and VV, ratios, SPAN, GLCM of "
        "SPAN, HH-VV correlation), standardised on the training imagettes",
        (31, 31, 16), estimator="ledoit_wolf", standardize="last", source=_air_p16,
        loader_defaults={"cell": 128, "return_raw": True}),
    "descriptors_p48": SeriesMode(
        "descriptors_p48", _imagette_windows("p48"), ("H", "W", "F"),
        {"token": 128, "token_step": 128},
        "cells of 256 px: 2 x 2 tokens of 128 x 128 px (no overlap), row-major; observations "
        "= the 225 imagettes of 16 x 16 px (step 8) inside the token; variables = 48 "
        "descriptors (intensity statistics, ratios, SPAN, GLCM of 4 channels, Gabor energy, "
        "pixel correlations), standardised on the training imagettes",
        (31, 31, 48), estimator="ledoit_wolf", standardize="last", source=_air_p48,
        loader_defaults={"cell": 256, "return_raw": True}),
}
# ---------------------------------------------------------------------------
# AVIRIS-C California (AVIRISCAMultilabelDataset.structured_raw: (14 dates, 32, 32, 155 bands)
# reflectance, dates without a loader covariance all NaN): scenario "pure" (one class >= 75 %
# of the window in every year), windows with at least 10 valid dates, the 4 developed classes
# merged (each of them is missing from a fold otherwise). A token with fewer than 2p distinct
# pixel rows is masked (duplicated or resampled pixels).

_AVIRIS_DEVELOPED = dict.fromkeys(("developed_high", "developed_low", "developed_medium",
                                   "developed_open"), "developed")
_AVIRIS = {"mode": "series", "scenario": "pure", "min_dates": 10,
           "merge_classes": _AVIRIS_DEVELOPED}
_AVIRIS_ALLOWED = {"scenario": ("pure",), "mode": ("series",)}


def _date_blocks(x, *, blocks=2, band_step=2):
    """Date-major: the ``blocks x blocks`` spatial blocks of each date of ``x`` (T, H, W, B),
    one band in ``band_step``; observations = the pixels of the block."""
    xb = x[..., ::band_step]
    T, H, W, _ = xb.shape
    size = (H // blocks, W // blocks)
    obs, pos = [], []
    for t in range(T):
        for o, (r, c, _) in zip(*tok.spatial(xb[t], size, size), strict=True):
            obs.append(o)
            pos.append([(t, t + 1), r, c, (0, x.shape[-1])])
    return obs, pos


SERIES_MODES["aviris_ca_ml"] = {
    "dates": SeriesMode(
        "dates", _temporal, ("T", "H", "W", "B"),
        {"window": 1, "step": 1, "n_windows": None, "n_channels": None, "cover": False},
        "one token per date (14, no overlap): covariance of the 155 bands over the valid "
        "pixels of the window; a date without a loader covariance (padding, failed QC) is a "
        "masked token", (14, 32, 32, 155), family="temporal", estimator="ledoit_wolf",
        drop_invalid=True, count_distinct=True, loader_defaults=_AVIRIS,
        allowed=_AVIRIS_ALLOWED),
    "dates_blocks": SeriesMode(
        "dates_blocks", _date_blocks, ("T", "H", "W", "B"),
        {"blocks": 2, "band_step": 2},
        "date-major: each date x 2 x 2 blocks of 16 x 16 pixels (no overlap), one band in two "
        "(p = 78); observations = the valid pixels of the block", (14, 32, 32, 155),
        estimator="ledoit_wolf", drop_invalid=True, count_distinct=True,
        loader_defaults=_AVIRIS, allowed=_AVIRIS_ALLOWED),
}

# ---------------------------------------------------------------------------
# EEG epochs (MOABBCovariances.structured_raw: (T, C)) and fMRI scans
# (NilearnConnectomes.structured_raw: (T, regions)); no loader name: pass an instance. One
# sub-dataset each: MOABB Cho2017 (C = 64, epochs of 1 537 samples at 512 Hz) and nilearn
# NKI enhanced (Destrieux, 148 regions, scans of 895 volumes); the other sub-datasets keep
# their single covariances.


def _p_windows(x, *, window=None, step=None, window_over_p=4.0, min_windows=None):
    """Windows over the first axis of ``x`` (T, p), 50 % overlap by default. Without
    ``window``: ``window_over_p * p`` samples, shrunk (never below ``2p``) to the window that
    gives ``min_windows`` windows when it gives fewer."""
    T, p = x.shape
    if window is None:
        window = int(np.ceil(window_over_p * p))
        if min_windows and tok.n_windows(T, window, step) < min_windows:
            window = max(2 * p, int(np.ceil(2 * T / (min_windows + 1))))
    return tok.temporal(x, window, step)


SERIES_MODES["moabb"] = {
    "temporal": SeriesMode(
        "temporal", _p_windows, ("T", "C"),
        {"window": None, "step": None, "window_over_p": 4.0, "min_windows": 4},
        "windows of 4C samples (50 % overlap), shrunk to give 4 windows when the epoch is "
        "short, never below 2C; variables = the C channels; MOABB Cho2017 only", (1537, 64),
        family="temporal", min_tokens=2, allowed={"dataset.code": ("Cho2017",)}),
}
SERIES_MODES["nilearn"] = {
    "temporal": SeriesMode(
        "temporal", _p_windows, ("T", "R"),
        {"window": None, "step": None, "window_over_p": 2.0, "min_windows": None},
        "dynamic connectivity: windows of 2p volumes (50 % overlap); variables = the p "
        "regions; at least 3 windows; nilearn NKI (Destrieux atlas) only", (895, 148),
        family="temporal",
        estimator="ledoit_wolf", min_tokens=3, allowed={"dataset": ("nki",)}),
}


def get_mode(dataset, mode=None):
    """The :class:`SeriesMode` ``mode`` of ``dataset`` (its default mode when ``None``)."""
    if dataset not in SERIES_MODES:
        raise ValueError(f"No covariance-series mode for {dataset!r}; available: "
                         f"{sorted(SERIES_MODES)}")
    modes = SERIES_MODES[dataset]
    if mode is None:
        return next(iter(modes.values()))
    if mode not in modes:
        raise ValueError(f"{dataset!r} has no mode {mode!r}; modes: {list(modes)}")
    return modes[mode]
