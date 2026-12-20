"""MUESLI: airborne hyperspectral scene of an agricultural landscape, pure windows of parcels.

One airborne hyperspectral scene of the MUESLI project (south-west France,
Lambert-93), 2 m pixels, 438 bands from 414.7 to 2523.5 nm (VNIR + SWIR), int16
reflectance (x 10 000), distributed as 512 x 512 GeoTIFF tiles
(``Hyper_2m_Tiles/tile_<col+1>_<row+1>.tif``) with a GDAL virtual mosaic
(``mosaic.vrt``, 12 800 x 7 680 pixels) inside ``Hyper_2m_Tiles.zip``. The ground
truth ``gt.shp`` holds 2 970 polygons (parcels, woods, buildings, hedges) with 42
land-cover codes (``classes.org``). The LiDAR rasters of the record
(``LiDAR_MUESLI.zip``) are not loaded.

Construction
------------
1. ``gt.shp`` is rasterised on the mosaic grid twice: polygon id (1-based, in the
   order of the shapefile; where polygons overlap, the last one wins) and class.
2. Windows: non-overlapping ``window x window`` cells of a grid anchored at the
   mosaic origin (default 8 x 8 pixels, 16 m) that lie entirely inside one
   polygon (*polygon-pure*): 68 176 windows over the 42 codes, 67 347 for the 24
   fine classes.
3. Bands: the 39 bands constant at 9 000 (water absorption: 223-234, 308-329,
   429-433) and the noisy edge bands 0 and 434-437 are removed, which leaves 394
   bands; ``n_bands`` (default 32) of them are taken evenly spaced
   (:func:`select_bands`). Values are not clipped (clipping creates constant
   columns and singular covariances). Pixels with the nodata value -10 000 in a
   band are dropped.
4. Per-band standardisation: mean and standard deviation of the bands over the
   valid pixels of every window of the **training sites of** ``fold`` (all codes).
5. One covariance per window, ``estimator="scm"`` by default: n = 64 pixels for
   p = 32 (n / p = 2). Windows with fewer than ``2p`` valid pixels or a non-SPD
   estimate are dropped and counted in ``info``.

Classes (``class_set``)
-----------------------
- ``"fine"`` (default): the 24 codes of :data:`FINE`; the other codes are
  generic or undescribed (F, PTF, PTFI, PTI, PTL), linear objects without pure
  windows (H hedges, R roads), or have fewer than 100 windows or windows in a
  single site;
- ``"fine_strict"``: the 20 codes of :data:`FINE_STRICT`, without the codes of
  unknown crop or management (CI, PPI, PTIG, PTIM);
- ``"level1"``: the 7 classes of level 1 of ``classes.org`` (:data:`LEVEL1`),
  every code mapped (68 176 windows).

Splits
------
The polygons form 23 disjoint sampling disks of about 1.2 km. A *site* is a
connected component of the labelled mask dilated by 50 m (25 pixels): two sites
are more than 100 m apart. The sites are assigned to 4 folds (:data:`SITE_FOLDS`);
``fold`` k gives test = sites of fold k, validation = fold k + 1 (mod 4),
train = the two other folds, exposed as ``"fold<k>"`` = ``"recommended"``.
``groups`` = site. No polygon and no site is in two parts. The per-band
standardisation is fitted on the training part of this fold, so an instance
serves one fold: build another instance for another fold. ``"random"`` is
sample-level and leaky (neighbouring windows of one parcel on both sides).

Download
--------
Direct (Zenodo record 5793191, doi:10.5281/zenodo.5793191, CC BY 4.0, no
account). Without a local copy, ``fetch_muesli`` downloads ``Hyper_2m_Tiles.zip``
(33.6 GB), ``gt.*``, ``classes.org`` and ``README.org`` (md5 of the record
checked) into ``<cache_dir>/MUESLI/downloads/``. The tiles are read inside the zip
(GDAL ``/vsizip/``), without extraction; an extracted ``Hyper_2m_Tiles/`` folder
next to ``gt.shp`` is read instead when present.

Needs ``rasterio`` and ``geopandas`` (``pip install 'spdnet-datasets[muesli]'``).
"""

import re
import urllib.parse
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.config import dataset_path
from ..core.estimators import check_sample_size
from ..core.fetch import Bunch, check_local, download, run_pipeline
from ..core.normalize import geometric_scale
from ..manager import DatasetManager
from ..utils.sources import downloads_dir, existing_dir
from ._common import HSIDataset, covariance_stage, load_covariance_dir, write_json

DOMAIN, NAME = "HYPERSPECTRAL", "MUESLI"
PAGE = "https://zenodo.org/records/5793191"
ZENODO = PAGE + "/files/"
TILES_ZIP = "Hyper_2m_Tiles.zip"
TILES_DIR = "Hyper_2m_Tiles"
SOURCES = {  # name: (md5 of the Zenodo record, size in bytes); LiDAR_MUESLI.zip is not used
    TILES_ZIP: ("7dbca704e97668cc69041c343d2560e4", 33_623_633_323),
    "gt.shp": ("b465d63b4f9b3681c1ea0c8b45d073c5", 1_112_880),
    "gt.shx": ("3fc2de546c64fbabb6cbc25a8311fc0f", 23_860),
    "gt.dbf": ("1a10c27a99714403b25bdb415736faab", 478_268),
    "gt.prj": ("b438cb1f1020099dcea299f9064ebb90", 452),
    "gt.cpg": ("0e4bb4efc30ec129e5003a18ea2103cf", 10),
    "classes.org": ("e69a58f01614db654f7f1d9aed6e17d4", 4_059),
    "README.org": ("eb2d574f09af149890e9049fc67dbc2f", 1_645),
}
FILES = {ZENODO + urllib.parse.quote(name) + "?download=1": md5
         for name, (md5, _) in SOURCES.items()}
GROUND_TRUTH = ("gt.shp", "gt.shx", "gt.dbf", "gt.prj")

N_BANDS = 438
NODATA = -10000
#: Bands constant at 9 000 in the whole scene (water absorption).
CONSTANT_BANDS = (*range(223, 235), *range(308, 330), *range(429, 434))
#: Edge bands with more than 5 % of negative values in the training pixels.
NOISY_BANDS = (0, 434, 435, 436, 437)
USEFUL_BANDS = tuple(b for b in range(N_BANDS) if b not in CONSTANT_BANDS + NOISY_BANDS)
#: Centre wavelengths (nm) of the 438 bands: two linear segments (VNIR, SWIR) that
#: match the ``wavelength`` list of the record's description to 1e-4 nm.
WAVELENGTHS = np.r_[414.681622 + 3.638685 * np.arange(154),
                    977.281135 + 5.463835 * np.arange(N_BANDS - 154)]

#: The 24 fine classes (code order of ``classes.org``).
FINE = ("B", "CA", "CB", "CI", "CL", "CM", "CO", "CP", "CS", "CSO", "CT", "CTRI", "FF",
        "FRA", "FRJ", "PPF", "PPI", "PPP", "PTFG", "PTFL", "PTFM", "PTIG", "PTIM", "PTPL")
#: Codes whose crop or management is unknown (siblings of documented classes).
AMBIGUOUS = ("CI", "PPI", "PTIG", "PTIM")
FINE_STRICT = tuple(c for c in FINE if c not in AMBIGUOUS)
#: Level 1 of ``classes.org``: every code of ``gt.shp``.
LEVEL1 = {
    "crops": ("CA", "CB", "CC", "CF", "CI", "CL", "CM", "CO", "CP", "CS", "CSO", "CT", "CTRI"),
    "non_permanent_meadows": ("PTF", "PTFG", "PTFI", "PTFL", "PTFM", "PTI", "PTIG", "PTIL",
                              "PTIM", "PTL", "PTPG", "PTPL", "PTPM"),
    "permanent_meadows": ("PPF", "PPI", "PPP"),
    "wasteland": ("FRA", "FRG", "FRJ"),
    "forest": ("F", "FF", "FM"),
    "hedgerow": ("H",),
    "others": ("B", "E", "M", "R", "VE", "VI"),
}
CLASS_SETS = ("fine", "fine_strict", "level1")
N_FOLDS = 4
SITE_MARGIN_PX = 25  # 50 m: dilation of the labelled mask that defines the sampling sites
#: Fold of each sampling site (label of the connected component, scan order of
#: ``scipy.ndimage.label``). Best of 50 000 random balanced assignments of the 23
#: sites to 4 folds (numpy ``default_rng(0)``, iteration 5426), scored on the window
#: counts of the candidate classes only: no class without training window in any
#: fold, then fewest empty test / validation cells, then the most even test shares.
SITE_FOLDS = {1: 3, 2: 3, 3: 2, 4: 0, 5: 0, 6: 2, 7: 0, 8: 3, 9: 3, 10: 1, 11: 1, 12: 0,
              13: 1, 14: 2, 15: 2, 16: 3, 17: 1, 18: 1, 19: 2, 20: 0, 21: 0, 22: 2, 23: 1}


def select_bands(n_bands=32):
    """``n_bands`` indices evenly spaced among the 394 :data:`USEFUL_BANDS`."""
    useful = np.asarray(USEFUL_BANDS)
    if not 1 <= n_bands <= len(useful):
        raise ValueError(f"n_bands must be in 1..{len(useful)}, got {n_bands}")
    return useful[np.round(np.linspace(0, len(useful) - 1, n_bands)).astype(int)]


def class_of(code, class_set="fine"):
    """Class of a ``gt.shp`` acronym in ``class_set``, or ``None`` if it is not in it."""
    if class_set == "level1":
        return next((name for name, codes in LEVEL1.items() if code in codes), None)
    members = {"fine": FINE, "fine_strict": FINE_STRICT}.get(class_set)
    if members is None:
        raise ValueError(f"class_set must be one of {CLASS_SETS}")
    return code if code in members else None


# ---------------------------------------------------------------- tiles and labels
def _tiles(root):
    """GDAL prefix of the tile folder, names of the tiles and head of ``mosaic.vrt``."""
    folder = Path(root) / TILES_DIR
    if (folder / "mosaic.vrt").exists():
        names = sorted(p.name for p in folder.glob("tile_*.tif"))
        with open(folder / "mosaic.vrt", "rb") as f:
            return str(folder), names, f.read(8192)
    zpath = Path(root) / TILES_ZIP
    with zipfile.ZipFile(zpath) as z:
        names = sorted(Path(n).name for n in z.namelist()
                       if n.startswith(f"{TILES_DIR}/tile_") and n.endswith(".tif"))
        with z.open(f"{TILES_DIR}/mosaic.vrt") as f:
            head = f.read(8192)
    return f"/vsizip/{zpath}/{TILES_DIR}", names, head


def vrt_grid(head):
    """``(height, width, geotransform)`` of the mosaic, from the head of ``mosaic.vrt``."""
    head = head.decode("utf-8", "replace")
    w = re.search(r'rasterXSize="(\d+)"', head)
    h = re.search(r'rasterYSize="(\d+)"', head)
    gt = re.search(r"<GeoTransform>([^<]+)</GeoTransform>", head)
    if not (w and h and gt):
        raise ValueError("mosaic.vrt: raster size or GeoTransform not found in its header")
    return int(h.group(1)), int(w.group(1)), tuple(float(v) for v in gt.group(1).split(","))


def rasterize_polygons(gt, shape, geotransform):
    """Polygon id raster (int32, 0 = unlabelled): id ``i + 1`` for row ``i`` of ``gt``,
    the last polygon winning where polygons overlap."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    return rasterize(((g, i + 1) for i, g in enumerate(gt.geometry)), out_shape=shape,
                     transform=Affine.from_gdal(*geotransform), fill=0, dtype="int32")


def pure_windows(pid, window):
    """Top-left ``(rows, cols)`` and polygon id of the grid cells inside one polygon."""
    hb, wb = pid.shape[0] // window, pid.shape[1] // window
    cells = pid[:hb * window, :wb * window].reshape(hb, window, wb, window)
    lo, hi = cells.min(axis=(1, 3)), cells.max(axis=(1, 3))
    ii, jj = np.nonzero((lo == hi) & (lo > 0))
    return ii * window, jj * window, lo[ii, jj]


def sampling_sites(pid, n_polygons):
    """Site of each polygon (index = polygon id, 0 unused) and the number of sites.

    A site is a connected component (4-connectivity) of the labelled mask dilated
    by :data:`SITE_MARGIN_PX` pixels (square structuring element).
    """
    from scipy import ndimage

    size = 2 * SITE_MARGIN_PX + 1
    mask = ndimage.maximum_filter1d((pid > 0).astype(np.uint8), size, axis=0)
    mask = ndimage.maximum_filter1d(mask, size, axis=1)
    site_map, n_sites = ndimage.label(mask)
    site_of = np.zeros(n_polygons + 1, np.int32)
    rr, cc = np.nonzero(pid)
    site_of[pid[rr, cc]] = site_map[rr, cc]
    return site_of, int(n_sites)


def read_windows(prefix, names, rows, cols, window, bands, vrt_geotransform, out):
    """Fill ``out`` (N, w, w, p) int16 with the windows read tile by tile.

    The offset of a tile in the mosaic comes from its geotransform; each tile
    overlapping a window is read once, and a window that straddles tiles is
    assembled from them. Pixels outside every tile keep their value (nodata).
    """
    import rasterio

    x0, dx, _, y0, _, dy = vrt_geotransform
    for name in names:
        with rasterio.open(f"{prefix}/{name}") as src:
            if src.count != N_BANDS:
                raise ValueError(f"{name}: {src.count} bands, expected {N_BANDS}")
            tc = int(round((src.transform.c - x0) / dx))
            tr = int(round((src.transform.f - y0) / dy))
            th, tw = src.height, src.width
            hit = np.flatnonzero((rows < tr + th) & (rows + window > tr)
                                 & (cols < tc + tw) & (cols + window > tc))
            if not len(hit):
                continue
            data = src.read([int(b) + 1 for b in bands])  # (p, th, tw)
        for k in hit:
            r, c = int(rows[k]), int(cols[k])
            r0, r1 = max(r, tr), min(r + window, tr + th)
            c0, c1 = max(c, tc), min(c + window, tc + tw)
            out[k, r0 - r:r1 - r, c0 - c:c1 - c] = np.moveaxis(
                data[:, r0 - tr:r1 - tr, c0 - tc:c1 - tc], 0, -1)


def _process(root, out_dir, *, window, bands):
    """Processed stage: ``windows.npy`` (N, w, w, p) int16, ``meta.csv``, ``info.json``."""
    import geopandas as gpd

    out_dir = Path(out_dir)
    prefix, names, head = _tiles(root)
    height, width, geotransform = vrt_grid(head)
    gt = gpd.read_file(Path(root) / "gt.shp")
    codes = gt["acronym"].str.upper().to_numpy()
    pid = rasterize_polygons(gt, (height, width), geotransform)
    site_of, n_sites = sampling_sites(pid, len(gt))
    unknown = sorted(set(np.unique(site_of[1:][site_of[1:] > 0]).tolist()) - set(SITE_FOLDS))
    if unknown:
        raise ValueError(f"Sites {unknown} have no fold in SITE_FOLDS: gt.shp or the mosaic "
                         "grid differ from the release")
    rows, cols, poly = pure_windows(pid, window)
    del pid
    site = site_of[poly]
    windows = np.lib.format.open_memmap(out_dir / "windows.npy", mode="w+", dtype=np.int16,
                                        shape=(len(rows), window, window, len(bands)))
    windows[:] = NODATA
    read_windows(prefix, names, rows, cols, window, bands, geotransform, windows)
    n_valid = np.array([int((w != NODATA).all(-1).sum()) for w in windows])
    windows.flush()
    meta = pd.DataFrame({"row": rows, "col": cols, "polygon": poly, "label": codes[poly - 1],
                         "site": site, "fold": [SITE_FOLDS[int(s)] for s in site],
                         "n_valid": n_valid})
    meta.to_csv(out_dir / "meta.csv", index=False)
    write_json(out_dir / "info.json", {
        "n_polygons": len(gt), "n_sites": n_sites, "n_windows": len(meta), "window": window,
        "bands": [int(b) for b in bands], "mosaic_shape": [height, width],
        "windows_with_nodata": int((n_valid < window * window).sum())})


# ---------------------------------------------------------------- covariances and splits
def fold_split(folds, fold):
    """``{"train", "val", "test"}`` indices: test = fold ``fold``, val = ``fold + 1``."""
    folds = np.asarray(folds)
    val_fold = (fold + 1) % N_FOLDS
    return {"train": np.flatnonzero((folds != fold) & (folds != val_fold)),
            "val": np.flatnonzero(folds == val_fold), "test": np.flatnonzero(folds == fold)}


def _valid(window):
    X = np.asarray(window).reshape(-1, window.shape[-1])
    return X[(X != NODATA).all(1)].astype(np.float64)


def band_statistics(windows, index):
    """Mean and standard deviation of each band over the valid pixels of ``windows[index]``."""
    p = windows.shape[-1]
    s, q, n = np.zeros(p), np.zeros(p), 0
    for i in index:
        X = _valid(windows[i])
        s, q, n = s + X.sum(0), q + (X ** 2).sum(0), n + len(X)
    if n == 0:
        raise ValueError("No valid training pixel: the bands cannot be standardised")
    mean = s / n
    std = np.sqrt(np.maximum(q / n - mean ** 2, 0.0))
    if np.any(std <= 0):
        raise ValueError("A band is constant over the training pixels")
    return mean, std


def _covariances(proc_dir, out_dir, *, estimator, fold):
    proc_dir, out_dir = Path(proc_dir), Path(out_dir)
    meta = pd.read_csv(proc_dir / "meta.csv")
    windows = np.load(proc_dir / "windows.npy", mmap_mode="r")
    mean, std = band_statistics(windows, fold_split(meta["fold"], fold)["train"])

    def pixels(_, meta):
        for i in range(len(meta)):
            yield (_valid(windows[i]) - mean) / std

    covariance_stage(proc_dir, out_dir, pixels, estimator)
    np.savez(out_dir / "standardization.npz", mean=mean, std=std)


def fetch_muesli(data_dir=None, cache_dir=None, keep=None, estimator="scm", force=False,
                 verify="size", *, window=8, n_bands=32, fold=0):
    """Covariances of the polygon-pure windows of MUESLI (all 42 codes).

    Parameters
    ----------
    data_dir : path, optional
        Folder holding ``gt.*`` and ``Hyper_2m_Tiles.zip`` or the extracted
        ``Hyper_2m_Tiles/`` folder (default ``<root>/HYPERSPECTRAL/MUESLI``);
        without them, the files are downloaded from Zenodo into
        ``<cache_dir>/MUESLI/downloads/``.
    window : int
        Side of the square windows in pixels (default 8: n = 64).
    n_bands : int
        Bands kept, evenly spaced among the 394 useful ones (default 32);
        ``window ** 2 >= 2 * n_bands`` is required.
    fold : int
        Fold (0-3) whose training sites fit the per-band standardisation.
    estimator, cache_dir, keep, force
        See :func:`spdnet_datasets.core.fetch.run_pipeline`; default SCM.
    verify : {"size", "md5", None}
        Check of a local copy against its manifest.

    Returns
    -------
    Bunch with ``covariances`` (B, p, p) memory-mapped, unscaled, of the
    standardised pixels, ``means`` (B, p), ``n_obs``, ``labels`` (acronyms),
    ``groups`` (site), ``meta`` (``row``, ``col``, ``polygon``, ``label``,
    ``site``, ``fold``, ``n_valid``, ``proc_index``), ``info``, ``splits``
    (``"fold<k>"`` = ``"recommended"``), ``standardization`` (``mean``,
    ``std`` per band), ``bands``, ``wavelengths`` (nm), ``window``, ``root``
    and the stage paths.
    """
    if fold not in range(N_FOLDS):
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}, got {fold}")
    bands = select_bands(n_bands)
    check_sample_size(window * window, len(bands))
    root = dataset_path(DOMAIN, NAME, data_dir)
    tiles = next((t for t in (TILES_ZIP, f"{TILES_DIR}/mosaic.vrt") if (root / t).exists()), None)
    if tiles is not None and all((root / r).exists() for r in GROUND_TRUTH):
        check_local(root, verify=verify, required=(tiles, *GROUND_TRUTH))
    else:
        root = downloads_dir(NAME, cache_dir)
        for name, (md5, size) in SOURCES.items():
            download(ZENODO + urllib.parse.quote(name) + "?download=1", root / name,
                     checksum=md5, algo="md5", size=size)
    params = {"window": window, "bands": [int(b) for b in bands],
              "source": str(root.resolve()), "version": 1}
    res = run_pipeline(
        NAME, params=params,
        process_fn=lambda _, out: _process(root, out, window=window, bands=bands),
        covariance_fn=lambda proc, out: _covariances(proc, out, estimator=estimator,
                                                     fold=fold),
        covariance_params={"estimator": estimator, "fold": fold},
        cache_dir=cache_dir, keep=keep, force=force)
    out = load_covariance_dir(res.covariance_dir)
    meta = out.meta
    split = fold_split(meta["fold"], fold)
    std = np.load(Path(res.covariance_dir) / "standardization.npz")
    return Bunch(
        covariances=out.covariances, means=out.means, n_obs=out.n_obs,
        labels=meta["label"].to_numpy(str), groups=meta["site"].to_numpy(np.int64),
        meta=meta, info=out.info, splits={f"fold{fold}": split, "recommended": split},
        standardization={"mean": std["mean"], "std": std["std"]}, bands=bands,
        wavelengths=WAVELENGTHS[bands], window=window, root=root,
        processed_path=res.processed_dir, covariance_path=res.covariance_dir)


class _RowView:
    """Rows ``rows`` of an array, indexed lazily (no copy of a memory-mapped array)."""

    def __init__(self, array, rows):
        self.array, self.rows = array, rows

    def __getitem__(self, k):
        return self.array[self.rows[k]]

    def __len__(self):
        return len(self.rows)


@DatasetManager.register_dataset("muesli")
class MUESLIDataset(HSIDataset):
    """MUESLI pure 8 x 8 windows (p = 32 bands), agricultural land cover, site folds.

    Parameters
    ----------
    data_dir : path, optional
        Dataset folder (default ``<SPDNET_DATA_ROOT>/HYPERSPECTRAL/MUESLI``);
        without it, the files are downloaded from Zenodo.
    class_set : {"fine", "fine_strict", "level1"}
        24 fine classes (default), 20 without the codes of unknown crop or
        management, or the 7 classes of level 1 (every code).
    window, n_bands, fold
        See :func:`fetch_muesli`. ``fold`` also selects the split:
        ``"fold<k>"`` = ``"recommended"``.
    split : str
        Split used for the normalisation and balancing (``"recommended"``,
        ``"fold<k>"`` or ``"random"``).
    subset : {None, "train", "val", "test"}
        Restrict the dataset to one part of ``split``.
    **kwargs
        :class:`~spdnet_datasets.base.BaseDataset` options (``return_mean``,
        ``return_raw``, ``estimator`` (default ``"scm"``), ``classes``,
        ``balance``, ``normalize``...).

    The pixels are standardised per band with the statistics of the training
    sites of ``fold``. With ``normalize=True`` the covariances are then multiplied
    by the geometric scale ``s`` of the training covariances (eigenvalues of
    geometric mean 1), the mean and the raw window by ``sqrt(s)``. ``groups`` =
    site; ``meta`` has ``row``, ``col``, ``polygon``, ``label`` (acronym),
    ``site`` and ``fold``; ``raw`` is the standardised window (w, w, p) float32,
    NaN at nodata pixels. With ``split="random"`` the standardisation still comes
    from the training sites of ``fold``.
    """

    def __init__(self, data_dir=None, *, class_set="fine", window=8, n_bands=32, fold=0,
                 split="recommended", subset=None, cache_dir=None, keep=None, force=False,
                 verify="size", **kwargs):
        if class_set not in CLASS_SETS:
            raise ValueError(f"class_set must be one of {CLASS_SETS}")
        root = dataset_path(DOMAIN, NAME, data_dir)
        super().__init__(data_dir=str(existing_dir(root, cache_dir)), **kwargs)
        b = fetch_muesli(root, cache_dir, keep, self.estimator, force, verify,
                         window=window, n_bands=n_bands, fold=fold)
        self.fetched, self.class_set, self.fold = b, class_set, fold
        self.data_dir = Path(b.root)
        self.bands, self.wavelengths = b.bands, b.wavelengths
        names = np.array([class_of(c, class_set) for c in b.labels], dtype=object)
        rows = np.flatnonzero([n is not None for n in names])
        pos = np.full(len(names), -1)
        pos[rows] = np.arange(len(rows))
        splits = {s: {part: pos[idx][pos[idx] >= 0] for part, idx in parts.items()}
                  for s, parts in b.splits.items()}
        order = FINE if class_set == "fine" else FINE_STRICT if class_set == "fine_strict" \
            else tuple(LEVEL1)
        bunch = Bunch(
            covariances=None,  # scale fitted below on the kept training rows
            means=_RowView(b.means, rows), labels=names[rows].astype(str),
            class_order=list(order), groups=b.groups[rows],
            meta=b.meta.iloc[rows].reset_index(drop=True), info=b.info, splits=splits,
            processed_path=b.processed_path)
        self._rows = rows
        self._setup(bunch, split, None)
        self.bunch.covariances = _RowView(b.covariances, rows)
        train = self._index[self.splits[self.split]["train"]]
        if self.normalize and len(train):
            self.scale = geometric_scale(np.asarray(b.covariances[np.unique(rows[train])]))
        elif self.normalize:
            warnings.warn("Empty training part: covariances are not normalised", UserWarning,
                          stacklevel=2)
        if subset is not None:
            self._restrict(subset)
        if self.verbose:
            print(f"MUESLI ({class_set}, fold {fold}, w={window}, p={len(self.bands)}): "
                  f"{len(self)} windows, {len(self.classes)} classes, scale {self.scale:.3e}")

    def _restrict(self, subset):
        parts = self.splits[self.split]
        if subset not in parts:
            raise ValueError(f"subset must be one of {sorted(parts)}")
        sel = np.asarray(parts[subset])
        self._index, self.labels = self._index[sel], self.labels[sel]
        self.groups = self.groups[sel]
        self.meta = self.meta.iloc[sel].reset_index(drop=True)
        self.samples = [self.samples[i] for i in sel]
        self.splits, self.subset = {}, subset

    def _load_raw(self, k):
        """Standardised window (w, w, p) float32 of kept row ``k``, NaN at nodata pixels."""
        if self.fetched.processed_path is None:
            raise ValueError("return_raw needs the processed stage (keep != 'keep_covariance')")
        windows = np.load(Path(self.fetched.processed_path) / "windows.npy", mmap_mode="r")
        w = np.asarray(windows[int(self.meta_all["proc_index"].iloc[k])])
        std = self.fetched.standardization
        x = ((w - std["mean"]) / std["std"]).astype(np.float32)
        x[(w == NODATA).any(-1)] = np.nan
        return x


__all__ = ["CLASS_SETS", "FINE", "FINE_STRICT", "LEVEL1", "SITE_FOLDS", "MUESLIDataset",
           "class_of", "fetch_muesli", "fold_split", "select_bands"]
