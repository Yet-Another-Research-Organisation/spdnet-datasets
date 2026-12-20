"""MUESLI on the real data (skipped when absent): counts, SPD, leakage of the site folds."""

import collections

import numpy as np
import pytest

from spdnet_datasets.core import assert_no_leakage
from spdnet_datasets.hyperspectral import muesli as M
from tests.conftest import dataset_dir, skip_if_missing

pytestmark = pytest.mark.real_data
ROOT = dataset_dir("HYPERSPECTRAL", "MUESLI")
# polygon-pure 8 x 8 windows of the 24 fine classes (labels only, before estimation)
FINE_WINDOWS = {"B": 913, "CA": 266, "CB": 17682, "CI": 219, "CL": 3413, "CM": 1923,
                "CO": 2116, "CP": 971, "CS": 2663, "CSO": 527, "CT": 5226, "CTRI": 1485,
                "FF": 8867, "FRA": 594, "FRJ": 240, "PPF": 1800, "PPI": 6428, "PPP": 5037,
                "PTFG": 3720, "PTFL": 1069, "PTFM": 1071, "PTIG": 413, "PTIM": 512, "PTPL": 192}


@pytest.fixture(scope="module")
def bunch():
    pytest.importorskip("rasterio")
    pytest.importorskip("geopandas")
    skip_if_missing(ROOT)
    return M.fetch_muesli()


def test_windows_sites_and_exclusions(bunch):
    info = bunch.info
    assert info["n_windows"] == 68176 and info["n_sites"] == 23 and info["n_polygons"] == 2970
    assert info["windows_with_nodata"] == 0
    # two CL windows are numerically singular (condition number > 1e12) and dropped
    assert info["excluded_not_spd"] == 2 and info["excluded_n_lt_2p_at_estimation"] == 0
    meta_all = bunch.meta  # estimated windows only
    counts = collections.Counter(meta_all["label"])
    assert sum(counts[c] for c in M.FINE) + 2 == sum(FINE_WINDOWS.values()) == 67347
    assert all(counts[c] <= n for c, n in FINE_WINDOWS.items())
    assert bunch.covariances.shape[1:] == (32, 32)


def test_site_folds_have_no_leakage(bunch):
    sp = bunch.splits["recommended"]
    fine = np.isin(bunch.labels, M.FINE)
    assert [int(fine[sp[k]].sum()) for k in ("train", "val", "test")] == [31774, 17497, 18074]
    polygons = bunch.meta["polygon"].to_numpy()
    for a, c in (("train", "val"), ("train", "test"), ("val", "test")):
        assert_no_leakage(bunch.groups[sp[a]], bunch.groups[sp[c]], what="site")
        assert_no_leakage(polygons[sp[a]], polygons[sp[c]], what="polygon")


def test_dataset_is_spd_and_normalised():
    pytest.importorskip("rasterio")
    skip_if_missing(ROOT)
    ds = M.MUESLIDataset(verbose=False)
    assert len(ds) == 67345 and len(ds.classes) == 24
    train = ds.splits["recommended"]["train"]
    rows = np.unique(ds._rows[ds._index[train[::50]]])
    ev = np.linalg.eigvalsh(np.asarray(ds.fetched.covariances[rows]) * ds.scale)
    assert ev.min() > 0
    assert abs(np.log(ev).mean()) < 0.5  # subsample of the training part: about 0
