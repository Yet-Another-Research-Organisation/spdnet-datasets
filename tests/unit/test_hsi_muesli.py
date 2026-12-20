"""MUESLI on a tiny synthetic release (same file layout: tiles in a zip, VRT, shapefile)."""

import zipfile

import numpy as np
import pytest
import torch

from spdnet_datasets.core import assert_no_leakage
from spdnet_datasets.hyperspectral import muesli as M

pytest.importorskip("rasterio")
pytest.importorskip("geopandas")

X0, Y0, PX = 500_000.0, 6_000_000.0, 2.0
H, W, TH, TW = 96, 320, 32, 64  # scene and tile sizes (pixels)
SITE_X = (8, 88, 168, 248)  # four sites of 24 columns, 56 columns apart (> 2 x 25 px)
NODATA_PIXEL = (16, 168)  # nodata in one pixel of a window of the third site


def _box(r0, r1, c0, c1):
    from shapely.geometry import box

    return box(X0 + PX * c0, Y0 - PX * r1, X0 + PX * c1, Y0 - PX * r0)


@pytest.fixture
def release(tmp_path):
    """MUESLI folder; returns (root, cube (H, W, 438) int16)."""
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin

    root = tmp_path / "MUESLI"
    root.mkdir()
    rng = np.random.default_rng(0)
    cube = rng.integers(500, 4000, size=(H, W, M.N_BANDS), dtype=np.int16)
    cube[NODATA_PIXEL] = M.NODATA
    polys, codes = [], []
    for x in SITE_X:  # wheat (CB) and broad-leaved forest (FF) side by side
        polys += [_box(16, 40, x, x + 12), _box(16, 40, x + 12, x + 24)]
        codes += ["Cb", "Ff"]
    polys.append(_box(44, 52, 88, 96))  # a generic code (PTF): level 1 only
    codes.append("PTF")
    gpd.GeoDataFrame({"acronym": codes, "classes": np.arange(len(codes))}, geometry=polys,
                     crs="EPSG:2154").to_file(root / "gt.shp")
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    with zipfile.ZipFile(root / M.TILES_ZIP, "w") as z:
        for r in range(0, H, TH):
            for c in range(0, W, TW):
                if r == 64 and c == 0:
                    continue  # missing tile (no label there), as tile_1_1 of the release
                name = f"tile_{c + 1}_{r + 1}.tif"
                with rasterio.open(tiles / name, "w", driver="GTiff", height=TH, width=TW,
                                   count=M.N_BANDS, dtype="int16", nodata=M.NODATA,
                                   crs="EPSG:2154",
                                   transform=from_origin(X0 + PX * c, Y0 - PX * r, PX, PX)) as d:
                    d.write(np.moveaxis(cube[r:r + TH, c:c + TW], -1, 0))
                z.write(tiles / name, f"{M.TILES_DIR}/{name}")
        z.writestr(f"{M.TILES_DIR}/mosaic.vrt",
                   f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">\n'
                   f"  <GeoTransform> {X0}, {PX}, 0.0, {Y0}, 0.0, {-PX}</GeoTransform>\n"
                   "</VRTDataset>\n")
    return root, cube


@pytest.fixture(autouse=True)
def site_folds(monkeypatch):
    monkeypatch.setattr(M, "SITE_FOLDS", {1: 0, 2: 1, 3: 2, 4: 3})


def _fetch(root, tmp_path, **kw):
    return M.fetch_muesli(root, cache_dir=tmp_path / "cache", **{"window": 4, "n_bands": 8, **kw})


def test_bands_and_wavelengths():
    assert len(M.USEFUL_BANDS) == 394
    # the 32 bands of the measurements (39 constant and 5 noisy bands removed)
    assert M.select_bands(32).tolist() == [
        1, 14, 26, 39, 52, 64, 77, 90, 102, 115, 128, 140, 153, 166, 178, 191, 204, 217,
        241, 254, 267, 279, 292, 305, 339, 352, 365, 377, 390, 403, 415, 428]
    assert len(M.WAVELENGTHS) == 438
    np.testing.assert_allclose(M.WAVELENGTHS[[0, 153, 154, 437]],
                               [414.681622, 971.400391, 977.281135, 2523.546462], atol=1e-4)
    with pytest.raises(ValueError):
        M.select_bands(395)


def test_class_sets():
    assert len(M.FINE) == 24 and len(M.FINE_STRICT) == 20
    assert sum(len(v) for v in M.LEVEL1.values()) == 42
    assert M.class_of("PTIG", "fine") == "PTIG" and M.class_of("PTIG", "fine_strict") is None
    assert M.class_of("PTF", "fine") is None
    assert M.class_of("PTF", "level1") == "non_permanent_meadows"
    with pytest.raises(ValueError):
        M.class_of("CB", "level2")


def test_fetch_windows_and_exclusions(release, tmp_path):
    root, _ = release
    b = _fetch(root, tmp_path)
    # 4 sites x (18 CB + 18 FF windows of 4 x 4) + 4 PTF windows
    assert b.info["n_windows"] == 148 and b.info["n_sites"] == 4
    assert b.info["windows_with_nodata"] == 1
    assert b.info["excluded_n_lt_2p_at_estimation"] == 1  # 15 valid pixels < 2p = 16
    assert b.covariances.shape == (147, 8, 8)
    assert sorted(set(b.labels)) == ["CB", "FF", "PTF"]
    assert np.all(b.n_obs >= 16)
    assert np.all(np.linalg.eigvalsh(np.asarray(b.covariances))[:, 0] > 0)


def test_extracted_tile_folder(release, tmp_path):
    root, _ = release
    with zipfile.ZipFile(root / M.TILES_ZIP) as z:
        z.extractall(root)
    (root / M.TILES_ZIP).unlink()  # only the extracted Hyper_2m_Tiles/ folder is left
    b = _fetch(root, tmp_path)
    assert b.root == root and b.covariances.shape == (147, 8, 8)


def test_windows_straddling_tiles(release, tmp_path):
    root, cube = release
    b = _fetch(root, tmp_path, window=6)  # 6 does not divide the 32-row tiles
    windows = np.load(b.processed_path / "windows.npy")
    meta = b.meta
    straddle = (meta["row"] % TH + 6 > TH) | (meta["col"] % TW + 6 > TW)
    assert straddle.any()
    for k in np.flatnonzero(straddle):
        r, c = int(meta["row"].iloc[k]), int(meta["col"].iloc[k])
        expected = cube[r:r + 6, c:c + 6][..., b.bands]
        np.testing.assert_array_equal(windows[int(meta["proc_index"].iloc[k])], expected)


def test_standardisation_uses_training_sites_only(release, tmp_path):
    root, cube = release
    b = _fetch(root, tmp_path, fold=1)
    train = b.splits["recommended"]["train"]
    sites = set(b.meta["site"].iloc[train])
    assert sites == {1, 4}  # test = fold 1 (site 2), val = fold 2 (site 3)
    # mean / std of the training windows' pixels, read from the cube (nodata excluded)
    windows = np.load(b.processed_path / "windows.npy")
    px = np.concatenate([M._valid(windows[i]) for i in b.meta["proc_index"].iloc[train]])
    np.testing.assert_allclose(b.standardization["mean"], px.mean(0), rtol=1e-12)
    np.testing.assert_allclose(b.standardization["std"], px.std(0), rtol=1e-10)
    # covariance of a window = SCM (normalised by n) of its standardised pixels
    k = 0
    r, c = int(b.meta["row"].iloc[k]), int(b.meta["col"].iloc[k])
    X = cube[r:r + 4, c:c + 4][..., b.bands].reshape(-1, 8).astype(np.float64)
    Z = (X - b.standardization["mean"]) / b.standardization["std"]
    np.testing.assert_allclose(b.covariances[k], np.cov(Z.T, bias=True), rtol=1e-10, atol=1e-12)
    other = _fetch(root, tmp_path, fold=0)
    assert not np.allclose(other.standardization["mean"], b.standardization["mean"])


@pytest.mark.parametrize("fold", range(4))
def test_split_has_no_leakage(release, tmp_path, fold):
    root, _ = release
    b = _fetch(root, tmp_path, fold=fold)
    sp = b.splits[f"fold{fold}"]
    assert sp is b.splits["recommended"]
    assert sum(len(v) for v in sp.values()) == len(b.labels)
    polygons = b.meta["polygon"].to_numpy()
    for a, c in (("train", "val"), ("train", "test"), ("val", "test")):
        assert_no_leakage(b.groups[sp[a]], b.groups[sp[c]])  # sites
        assert_no_leakage(polygons[sp[a]], polygons[sp[c]])
    assert set(b.meta["fold"].iloc[sp["test"]]) == {fold}
    assert set(b.meta["fold"].iloc[sp["val"]]) == {(fold + 1) % 4}


def test_unknown_site_is_an_error(release, tmp_path, monkeypatch):
    root, _ = release
    monkeypatch.setattr(M, "SITE_FOLDS", {1: 0, 2: 1, 3: 2})
    with pytest.raises(ValueError, match="no fold"):
        _fetch(root, tmp_path)


def test_dataset_class_sets_scale_and_outputs(release, tmp_path):
    root, _ = release
    kw = {"cache_dir": tmp_path / "cache", "window": 4, "n_bands": 8, "verbose": False}
    ds = M.MUESLIDataset(root, return_mean=True, return_raw=True, **kw)
    assert ds.classes == ["CB", "FF"] and len(ds) == 143  # the 4 PTF windows are not fine
    level1 = M.MUESLIDataset(root, class_set="level1", **kw)
    assert level1.classes == ["crops", "non_permanent_meadows", "forest"]
    assert len(level1) == 147
    assert len(M.MUESLIDataset(root, class_set="fine_strict", **kw)) == 143
    # geometric scale: eigenvalues of the scaled training covariances have geometric mean 1
    train = ds.splits["recommended"]["train"]
    C = np.stack([ds[int(i)][0][0].numpy() for i in train])
    assert abs(np.log(np.linalg.eigvalsh(C)).mean()) < 1e-10
    (cov, mean, raw), y = ds[0]
    assert cov.shape == (8, 8) and cov.dtype == torch.float64 and mean.shape == (8,)
    assert raw.shape == (4, 4, 8) and raw.dtype == torch.float32 and y in (0, 1)
    # raw = standardised window x sqrt(s), consistent with the covariance
    x = raw.numpy().reshape(-1, 8).astype(np.float64)
    np.testing.assert_allclose(np.cov(x.T, bias=True), cov.numpy(), rtol=1e-4, atol=1e-6)
    assert np.allclose(x.mean(0), mean.numpy(), atol=1e-5)
    test = M.MUESLIDataset(root, subset="test", **kw)
    assert set(test.groups) == {1} and test.splits == {}


def test_registered():
    from spdnet_datasets import DatasetManager

    assert DatasetManager.DATASETS["muesli"] is M.MUESLIDataset
