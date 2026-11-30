"""Modes of the SAR, EEG and fMRI covariance series: tokenizers, features, loader hooks."""

import numpy as np
import pytest

from spdnet_datasets.manager import DatasetManager
from spdnet_datasets.sar._common import log_amplitude, texture_features, tuzel_features
from spdnet_datasets.sar.cpazmal import pair_dates
from spdnet_datasets.series import CovarianceSeries, get_mode
from spdnet_datasets.series import dataset as series_dataset
from spdnet_datasets.series.modes import (
    SERIES_MODES,
    _date_windows,
    _p_windows,
)


def test_date_windows_cover_the_calendar_channel_major():
    x = np.arange(30 * 5 * 2, dtype=float).reshape(30, 5, 2)  # dates, pixels, (HH, HV)
    obs, pos = _date_windows(x, window=12, step=6)
    assert [p[0] for p in pos] == [(0, 12), (6, 18), (12, 24), (18, 30)]
    assert all(o.shape == (5, 24) for o in obs)
    # pixel 3, window 2: HH on dates 6..17, then HV on the same dates
    np.testing.assert_array_equal(obs[1][3], np.r_[x[6:18, 3, 0], x[6:18, 3, 1]])
    obs, pos = _date_windows(np.zeros((21, 4, 2)), window=12, step=6)
    assert [p[0] for p in pos] == [(0, 12), (6, 18), (9, 21)]  # last window flush with the end


def test_cpazmal_modes_nominal_sizes():
    assert list(SERIES_MODES["cpazmal"]) == ["dates_both"]  # both orbits: the default
    assert SERIES_MODES["cpazmal"]["dates_both"].nominal() == (6, 24, 144)
    assert SERIES_MODES["cpazmal"]["dates_both"].overlap() == {"T": 0.5}


def test_pair_dates_is_one_to_one_in_time_order():
    a = ["20200110", "20200121", "20200212"]
    b = ["20200108", "20200119", "20200130", "20200210", "20200221"]
    out = pair_dates(a, b)
    assert out == ["20200108", "20200119", "20200210"]
    assert len(set(out)) == len(out) and out == sorted(out)
    # nearest-date matching would use 20200119 twice here; the pairing keeps dates distinct
    assert pair_dates(["20200110", "20200118"], ["20200117", "20200130"]) == ["20200117",
                                                                             "20200130"]
    with pytest.raises(ValueError):
        pair_dates(b, a)


def test_texture_features():
    rng = np.random.default_rng(0)
    amp = rng.rayleigh(size=(16, 16, 2))
    amp[0, 0, 0] = 0.0  # a zero amplitude stays finite
    logs = log_amplitude(amp)
    assert np.isfinite(logs).all()
    f = texture_features(logs)
    assert f.shape == (16, 16, 4)
    np.testing.assert_allclose(f[..., :2], logs)
    ramp = np.tile(np.arange(8.0), (8, 1))[..., None]  # increases along columns (x)
    g = texture_features(ramp)
    np.testing.assert_allclose(g[2:-2, 2:-2, 1], 2.0)  # |[1, 0, -1] * ramp| = 2
    np.testing.assert_allclose(g[..., 2], 0.0)


def test_tuzel_features():
    H, W = 6, 8
    z = (np.arange(W)[None] * np.ones((H, 1)) + 1.0) * np.exp(1j * 0.3)
    f = tuzel_features(z)
    assert f.shape == (H, W, 9)
    np.testing.assert_array_equal(f[2, 5, :2], [5, 2])  # x = column, y = row
    np.testing.assert_allclose(f[..., 2], np.abs(z))
    np.testing.assert_allclose(f[:, 2:-2, 3], 2.0)  # |dI/dx| of a ramp
    np.testing.assert_allclose(f[..., 4], 0.0)
    np.testing.assert_allclose(f[:, 2:-2, 5], 0.0, atol=1e-12)  # second derivative of a ramp
    np.testing.assert_allclose(f[..., 7:], np.broadcast_to([np.cos(0.3), np.sin(0.3)], (H, W, 2)))


def test_sar_grid_nominal():
    mode = SERIES_MODES["air_polsar_seg"]["spatial"]
    S, p, n_t = mode.nominal()
    assert (S, p) == (64, 6)
    side = mode.defaults["window"][0]
    assert n_t == side * side and mode.loader_defaults["return_raw"] is True
    assert mode.standardize == "last"


def test_p_windows_rules():
    # 4C when it gives at least 4 windows (BNCI2014_001: C = 22, 1001 samples)
    obs, pos = _p_windows(np.zeros((1001, 22)), window_over_p=4, min_windows=4)
    assert pos[0][0] == (0, 88) and len(obs) == 22
    # shrunk to 4 windows on a short epoch (PhysionetMI: C = 64, 481 samples) ...
    obs, _ = _p_windows(np.zeros((481, 64)), window_over_p=4, min_windows=4)
    assert len(obs) == 4 and len(obs[0]) == 193
    # ... never below 2C
    obs, _ = _p_windows(np.zeros((300, 64)), window_over_p=4, min_windows=4)
    assert len(obs[0]) == 128 and len(obs) == 4  # 0, 64, 128 and 172 (flush)
    # fMRI: 2p volumes at 50 % (NKI: p = 148, T = 895)
    obs, _ = _p_windows(np.zeros((895, 148)), window_over_p=2)
    assert len(obs) == 6 and all(len(o) == 296 for o in obs)


class _MOABBData:
    """Stand-in for a MOABB dataset object: only its ``code`` is read."""

    def __init__(self, code="Cho2017"):
        self.code = code


class _Epochs:
    """Fake adapter (named as the MOABB one) with a sampling rate and short epochs."""

    split, subset, task = None, None, "fine"
    classes = ["a", "b"]

    def __init__(self, n_times=400, sfreq=100.0, passband=(1.0, 45.0), code="Cho2017"):
        self.n_times, self.sfreq, self.passband = n_times, sfreq, passband
        self.dataset = _MOABBData(code)
        self.labels = np.arange(8) % 2
        self.groups = np.repeat([0, 1], 4)
        idx = np.arange(8)
        self.splits = {"recommended": {"train": idx[:4], "val": idx[:0], "test": idx[4:]}}

    def __len__(self):
        return 8

    def structured_raw(self, i):
        return np.random.default_rng(i).standard_normal((self.n_times, 3))


_Epochs.__name__ = "MOABBCovariances"


def test_adapter_instance_and_too_short_epochs(tmp_path):
    assert list(SERIES_MODES["moabb"]) == ["temporal"]
    s = CovarianceSeries(_Epochs(), "temporal", cache_dir=tmp_path, verbose=False)
    assert s.name == "moabb" and s.split == "recommended"
    assert s.describe()["S"] == 66  # 4C = 12 samples, step 6, over 400 samples
    with pytest.raises(ValueError, match="too short"):  # a single window of 5 samples
        CovarianceSeries(_Epochs(n_times=5), "temporal", cache_dir=tmp_path, verbose=False,
                         allow_small_n=True)
    with pytest.raises(ValueError, match="adapter"):
        series_dataset._build_loader("moabb", SERIES_MODES["moabb"]["temporal"], None)


def test_nilearn_needs_three_windows(tmp_path):
    class Scans(_Epochs):
        short = ()

        def __init__(self, **kw):
            super().__init__(**kw)
            self.dataset = "nki"

        def structured_raw(self, i):
            n = 12 if i in self.short else self.n_times
            return np.random.default_rng(i).standard_normal((n, 5))

    Scans.__name__ = "NilearnConnectomes"
    s = CovarianceSeries(Scans(n_times=40), "temporal", cache_dir=tmp_path, verbose=False)
    assert s.name == "nilearn" and s.describe()["S"] == 7  # windows of 2p = 10 volumes
    assert s.describe()["n_short"] == 0
    scans = Scans(n_times=40)
    scans.short = (5,)  # one short scan (2 windows): kept and counted, not an error
    d = CovarianceSeries(scans, "temporal", cache_dir=tmp_path / "b", verbose=False).describe()
    assert d["n_short"] == 1 and d["S"] == 7
    with pytest.raises(ValueError, match="fewer than 3"):
        CovarianceSeries(Scans(n_times=14), "temporal", cache_dir=tmp_path, verbose=False)


def test_source_key_covers_the_mode_loader_settings():
    class L:
        def __init__(self):
            self.cell, self.labels = 512, np.zeros(2)

        def __len__(self):
            return 2

    a = series_dataset._source_key(L(), SERIES_MODES["air_polsar_seg"]["spatial"])
    b = L()
    b.cell = 256
    assert a != series_dataset._source_key(b, SERIES_MODES["air_polsar_seg"]["spatial"])


def test_sar_modes_are_registered_loaders():
    from spdnet_datasets import sar  # noqa: F401  (registration)

    for name in ("cpazmal", "air_polsar_seg", "pol_insar_island"):
        assert name in DatasetManager.DATASETS and name in SERIES_MODES
    # loaders without series (single covariances only): FUSAR-Ship by decision, the other SAR
    # patch loaders excluded for now
    for name in ("fusar_ship", "s1slc_cvdl", "atrnet_star", "mstar"):
        assert name in DatasetManager.DATASETS and name not in SERIES_MODES


def test_ntu_part_windows_last_at_least_2p_frames():
    part = SERIES_MODES["ntu120"]["part"]
    x = np.random.default_rng(0).standard_normal((40, 25, 3))  # 40 frames: a third is 13
    obs, pos = part.tokenize(part.prepare(x), **part.defaults)
    assert len(obs) == 30 and all(len(o) == 24 for o in obs)  # 6 windows of 2p = 24 frames
    obs, _ = part.tokenize(part.prepare(x), **{**part.defaults, "min_window": 4})
    assert all(len(o) == 13 for o in obs)  # the former windows: masked tokens (13 < 24)


def test_hyperleaf_band_windows_cover_every_band():
    mode = SERIES_MODES["hyperleaf"]["spatio_spectral"]
    _, pos = mode.tokenize(np.zeros(mode.example_shape, np.float32), **mode.defaults)
    bands = sorted({tuple(p[2]) for p in pos})
    assert bands == [(0, 48), (39, 87), (78, 126), (117, 165), (156, 204)]


def test_pistachio_inner_windows_match_the_window_unit(tmp_path, monkeypatch):
    from spdnet_datasets.hyperspectral import hyperpistachio as HP
    from tests.unit.test_hsi_hyperpistachio import N_BANDS, _write_cube

    mode = SERIES_MODES["hyperpistachio"]["inner_windows"]
    x = np.zeros((40, 48, 12), np.float32)
    x[8:30, 10:32] = 1.0 + np.arange(12)  # square of 22 at (8, 10)
    obs, pos = mode.tokenize(x, window=8, step=4, decimate=3)
    assert len(obs) == 16 and obs[0].shape == (64, 4)
    np.testing.assert_array_equal(obs[0][0], [1.0, 4.0, 7.0, 10.0])  # bands 0, 3, 6, 9
    assert all(r0 % 4 == 0 and c0 % 4 == 0 for (r0, _), (c0, _), _ in pos)
    # the loader hook gives the same tokens as the window unit of the loader
    monkeypatch.setattr(HP, "N_BANDS", N_BANDS)
    root = tmp_path / "HyperPistachio"
    rng = np.random.default_rng(1)
    for level in range(1, 27):
        (root / f"Level {level:02d}").mkdir(parents=True)
        for index in (1, 2):
            cube = rng.integers(100, 110, size=(40, 48, N_BANDS)).astype(np.uint16)
            cube[8:32, 10:34] = rng.integers(3000, 6000, size=(24, 24, N_BANDS))
            _write_cube(root / f"Level {level:02d}" / f"L{level:02d}_{index:04d}.bil", cube,
                        14.74)
    ds = HP.HyperPistachioDataset(root, cache_dir=tmp_path / "c", verbose=False,
                                  normalize=False)
    win = HP.fetch_hyperpistachio(root, cache_dir=tmp_path / "c", unit="window", window=8,
                                  decimate=6)
    obs, _ = mode.tokenize(ds.structured_raw(0), window=8, step=4, decimate=6)
    first = win.meta.cube == ds.meta.cube[0]
    assert len(obs) == int(first.sum())
    np.testing.assert_allclose(np.cov(obs[0].T, bias=True),
                               win.covariances[int(np.flatnonzero(first)[0])], rtol=1e-4)


# -- restrictions of a mode to some loader settings (SeriesMode.allowed) -------------------


def test_moabb_series_only_for_cho2017(tmp_path):
    assert SERIES_MODES["moabb"]["temporal"].allowed == {"dataset.code": ("Cho2017",)}
    with pytest.raises(ValueError, match=r"dataset\.code in \('Cho2017',\), got 'BNCI2014-001'"
                       r".*single covariances"):
        CovarianceSeries(_Epochs(code="BNCI2014-001"), cache_dir=tmp_path, verbose=False)
    epochs = _Epochs()
    del epochs.dataset
    with pytest.raises(ValueError, match="no such setting"):
        CovarianceSeries(epochs, cache_dir=tmp_path, verbose=False)


def test_nilearn_series_only_for_nki(tmp_path):
    class Scans(_Epochs):
        def structured_raw(self, i):
            return np.random.default_rng(i).standard_normal((40, 5))

    Scans.__name__ = "NilearnConnectomes"
    scans = Scans()
    scans.dataset = "adhd"
    with pytest.raises(ValueError, match=r"nilearn/temporal is only defined for dataset in "
                                         r"\('nki',\), got 'adhd'"):
        CovarianceSeries(scans, cache_dir=tmp_path, verbose=False)
    scans.dataset = "nki"
    assert CovarianceSeries(scans, cache_dir=tmp_path, verbose=False).name == "nilearn"


def test_pistachio_series_refuse_the_regression_task(tmp_path, monkeypatch):
    built = []
    monkeypatch.setitem(DatasetManager.DATASETS, "hyperpistachio",
                        lambda **kw: built.append(kw))
    mode = SERIES_MODES["hyperpistachio"]["inner_windows"]
    assert mode.allowed == {"task": ("coarse", "fine")}
    with pytest.raises(ValueError, match=r"task in \('coarse', 'fine'\), got 'regression'"):
        series_dataset._build_loader("hyperpistachio", mode, {"task": "regression"})
    assert built == []  # refused before the loader (and its cubes) is built
    series_dataset._build_loader("hyperpistachio", mode, {"task": "fine"})
    assert built and built[0]["task"] == "fine" and built[0]["unit"] == "pistachio"


# -- registry contents and overlaps ---------------------------------------------------------

REGISTRY = {
    "esc50": ["temporal", "spectro_temporal"],
    "gtzan": ["temporal", "spectro_temporal"],
    "birdset_xcm": ["temporal", "spectro_temporal"],
    "ci4r": ["temporal", "spectro_temporal"],
    "mvdoppler": ["temporal", "spectro_temporal"],
    "dopnet": ["temporal", "spectro_temporal"],
    "gsoff": ["spectral", "spatial", "spatio_spectral"],
    "chikusei": ["spectral", "spatial", "spatio_spectral"],
    "uav": ["spectral", "spatial", "spatio_spectral", "spectral_w48", "spectral_w64"],
    "kaggle_wheat": ["spectral", "spatial", "spatio_spectral", "spectral_w48",
                     "spectral_w64"],
    "placenta": ["spectral", "spatial", "spatio_spectral"],
    "hyperleaf": ["spatio_spectral", "spatial", "spectral", "spectral_w48", "spectral_w64",
                  "spectral_w96"],
    "ntu120": ["axis", "window_p45", "part"],
    "pastis_r": ["s2_dates"],
    "rices90": ["spectral", "spatial", "spatio_spectral"],
    "hyperpistachio": ["inner_windows"],
    "deephsfruit": ["spectral", "spatio_spectral"],
    "pol_insar_island": ["spatial"],
    "cpazmal": ["dates_both"],
    "air_polsar_seg": ["spatial"],
    "moabb": ["temporal"],
    "nilearn": ["temporal"],
}


def test_registry_contents():
    """Datasets and modes kept (2026-11-30 review), in order: the first mode is the default."""
    assert {name: list(modes) for name, modes in SERIES_MODES.items()} == REGISTRY
    for name in ("hdm05", "s1slc_cvdl", "atrnet_star", "mstar"):
        with pytest.raises(ValueError, match="No covariance-series mode"):
            get_mode(name)


def test_adapters_use_the_shape_of_their_single_sub_dataset():
    assert SERIES_MODES["moabb"]["temporal"].nominal() == (12, 64, 256)  # Cho2017, C = 64
    assert SERIES_MODES["nilearn"]["temporal"].nominal() == (6, 148, 296)  # NKI, Destrieux
