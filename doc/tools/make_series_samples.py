"""Write the data image under each covariance-series diagram (needs the data).

For every dataset of :data:`spdnet_datasets.series.SERIES_MODES`, one representative sample
is read the way the series read it (the loader built by name as ``CovarianceSeries`` builds
it, the mode's ``source`` and ``prepare``; no token is computed), and the front face of its
diagram (``series_layout.face_axes``) is saved as a small PNG:

- hyperspectral and SAR cells: a false-colour composite of the ``Ny × Nx`` face, background
  (pixels all zero or not finite) transparent;
- spectrograms, EEG and fMRI: the ``T × C`` face, one grey level per value;
- skeletons: no image; the joint coordinates of the sample (``T × J × 3``) are saved as
  ``series_skeleton.json`` and drawn as a strip of poses;
- satellite and SAR time series, AVIRIS: the ``T × C`` profile (mean over the pixels, each
  channel stretched over time; a date without data is transparent).

The image is stored as it is drawn: column 0 on the left of the ``x`` axis, row 0 at the
top of the face. ``doc/_static/figures/<page>/series_sample.png`` is the image of the
default mode; ``series_sample_<mode>.png`` is written only for a mode whose face differs
(MFCC and log-mel modes of audio, Dop-NET, NTU ``axis``, AIR-PolSAR-Seg ``p48``).
``make_series_schemas.py`` reads them; it never needs the data::

    PYTHONPATH=src python doc/tools/make_series_samples.py --loader-cache <dir>     # all
    PYTHONPATH=src python doc/tools/make_series_samples.py esc50 ntu120 --loader-cache <dir>

MOABB and nilearn need their extras and data folders (``--nilearn-dir``, ``MNE_DATA``);
AVIRIS-C California needs ``--aviris-dir`` (the local copy of the release).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import series_layout as L  # noqa: E402

DOC = Path(__file__).resolve().parents[1]
OUT = DOC / "_static" / "figures"
PAGES = {"uav": "uav_hsi_crop"}
MAX_SIDE = 480  # longest side of a stored image (pixels)


def _stretch(a, lo=1, hi=99, axis=None):
    a = np.asarray(a, dtype=np.float64)
    if axis is not None:  # per row of a profile
        return np.stack([_stretch(r, lo, hi) for r in np.moveaxis(a, axis, 0)], axis)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros_like(a)
    p0, p1 = np.percentile(finite, [lo, hi])
    return np.clip((a - p0) / (p1 - p0 + 1e-12), 0, 1)


def _rgb_channels(name, mode, C):
    if name == "air_polsar_seg":  # mean dB of HH, X and VV
        from spdnet_datasets.sar.polsar_descriptors import P16, P48

        names = P16 if C == len(P16) else P48
        return [names.index(f"mdB_{c}") for c in ("HH", "X", "VV")]
    if name == "pol_insar_island":
        return [0, 1, 2]
    return [int(round(f * (C - 1))) for f in (0.42, 0.25, 0.12)]


def face(name, mode, x):
    """The front face of sample ``x`` (axes ``mode.axes``) as an RGBA float image."""
    k = L.kind(name)
    x = np.asarray(x, dtype=np.float64)
    if k in ("hsi", "polsar", "air"):  # (Ny, Nx, C) -> false colour, rows down
        valid = np.isfinite(x).all(-1) & (np.abs(np.nan_to_num(x)).sum(-1) > 0)
        rgb = np.stack([_stretch(np.where(valid, x[..., c], np.nan), 2, 98)
                        for c in _rgb_channels(name, mode, x.shape[-1])], -1)
        return np.dstack([np.nan_to_num(rgb), valid.astype(float)])
    if k == "skeleton":  # (T, J, 3) -> J x T heatmap of the vertical coordinate, joints down
        g = _stretch(x[:, :, 1].T, 2, 98)
        return np.dstack([g, g, g, np.ones_like(g)])
    if k in ("sits", "sar_dates", "aviris"):  # profile (T, C): mean over the pixels
        if k == "aviris":
            prof = np.nanmean(x.reshape(x.shape[0], -1, x.shape[-1]), axis=1)
        else:
            v = np.where(np.isfinite(x), x, np.nan)
            if k == "sar_dates":
                v = 10 * np.log10(np.clip(v, 1e-6, None))
            prof = np.nanmean(v, axis=1)
        img = _stretch(prof.T, 2, 98, axis=0)  # (C, T), each channel over time
        alpha = np.isfinite(prof.T).astype(float)
        _, down = L.layout(name)
        if not down:
            img, alpha = img[::-1], alpha[::-1]
        img = np.nan_to_num(img)
        return np.dstack([img, img, img, alpha])
    # (T, C): spectrogram, EEG, fMRI -> C x T
    g = x.T
    if k in ("eeg", "fmri"):
        g = g - np.nanmean(g, axis=1, keepdims=True)
    g = _stretch(g, 2, 98)
    _, down = L.layout(name)
    if not down:
        g = g[::-1]
    return np.dstack([g, g, g, np.ones_like(g)])


def save(img, path, grey, exact=False):
    from PIL import Image

    a = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    im = Image.fromarray(a[..., 0] if grey and a[..., 3].min() == 255 else a,
                         "L" if grey and a[..., 3].min() == 255 else "RGBA")
    h, w = a.shape[:2]
    if not exact and max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    im.save(path, optimize=True)
    return path.stat().st_size


def pick(mode, get, n, candidates=24):
    """Index of a sample whose shape is closest to ``mode.example_shape`` and with the
    fewest background pixels (among ``candidates`` evenly spread samples), and the sample."""
    target = np.array(mode.example_shape, dtype=float)
    best = None
    for i in np.unique(np.linspace(0, n - 1, min(n, candidates)).round().astype(int)):
        try:
            x = np.asarray(get(int(i)))
        except Exception:  # noqa: BLE001 (a sample without data)
            continue
        if x.ndim != len(target) or not np.isfinite(x).any():
            continue
        d = float(np.abs(np.log(np.maximum(x.shape, 1) / target)).sum())
        rows = np.nan_to_num(x.reshape(-1, x.shape[-1]))
        d -= 0.5 * float((np.abs(rows).sum(-1) > 0).mean())  # prefer few background pixels
        if best is None or d < best[0]:
            best = (d, int(i), x)
    if best is None:
        raise RuntimeError("no usable sample")
    return best[1], best[2]


def loaders(name, args):
    """{mode name: (loader, mode)} built as CovarianceSeries builds them."""
    from spdnet_datasets.series import SERIES_MODES
    from spdnet_datasets.series.dataset import _build_loader

    out = {}
    if name == "moabb":
        import moabb.datasets as D
        import moabb.paradigms as P

        from spdnet_datasets.moabb import MOABBCovariances

        ds = MOABBCovariances(D.Cho2017(), P.LeftRightImagery(fmin=1, fmax=45), subjects=[1, 2, 3, 4, 5],
                              cache_dir=args.loader_cache)
        return {m: (ds, mode) for m, mode in SERIES_MODES[name].items()}
    if name == "nilearn":
        from spdnet_datasets.nilearn import NilearnConnectomes

        ds = NilearnConnectomes("nki", data_dir=args.nilearn_dir, cache_dir=args.loader_cache)
        return {m: (ds, mode) for m, mode in SERIES_MODES[name].items()}
    built = {}
    for m, mode in SERIES_MODES[name].items():
        kw = {"cache_dir": args.loader_cache, "verbose": False}
        if name == "aviris_ca_ml":
            kw["data_dir"] = args.aviris_dir
        key = repr(sorted(mode.loader_defaults.items()))
        if key not in built:
            built[key] = _build_loader(name, mode, kw)
        out[m] = (built[key], mode)
    return out


def run(name, args):
    folder = OUT / PAGES.get(name, name)
    folder.mkdir(parents=True, exist_ok=True)
    for old in [*folder.glob("series_sample*.png"), *folder.glob("series_skeleton.json")]:
        old.unlink()
    first = None
    if L.kind(name) == "skeleton":  # coordinates of the default mode's sample
        ds, mode = next(iter(loaders(name, args).values()))
        i, x = pick(mode, lambda i: np.asarray(mode.source(ds, i)), len(ds))
        (folder / "series_skeleton.json").write_text(json.dumps(
            {"shape": list(x.shape), "xyz": np.round(np.asarray(x, float), 3).tolist()}))
        print(f"  {name}: sample {i}, shape {x.shape} -> series_skeleton.json")
        return
    for m, (ds, mode) in loaders(name, args).items():
        def get(i, ds=ds, mode=mode):
            x = np.asarray(mode.source(ds, i))
            return mode.prepare(x) if mode.prepare is not None else x

        i, x = pick(mode, get, len(ds))
        img = face(name, mode, x)
        grey = L.kind(name) not in ("hsi", "polsar", "air")
        exact = (name, m) in L.DATA_CUT
        if first is None:
            first = img
            path = folder / "series_sample.png"
        elif img.shape == first.shape and np.allclose(img, first):
            print(f"  {name}/{m}: same face as the default mode")
            continue
        else:
            path = folder / f"series_sample_{m}.png"
        size = save(img, path, grey, exact)
        print(f"  {name}/{m}: sample {i}, shape {x.shape} -> {path.name} ({size // 1024} KB)")


def main(argv=None):
    from spdnet_datasets.series import SERIES_MODES

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("datasets", nargs="*", help="registry names (default: all)")
    parser.add_argument("--loader-cache", help="cache_dir of the loaders")
    parser.add_argument("--aviris-dir", help="local copy of the AVIRIS-C California release")
    parser.add_argument("--nilearn-dir", help="nilearn data folder")
    args = parser.parse_args(argv)
    for name in args.datasets or SERIES_MODES:
        try:
            run(name, args)
        except Exception:  # noqa: BLE001 (missing data or extra: report and go on)
            traceback.print_exc()
            print(f"{name}: FAILED")


if __name__ == "__main__":
    main()
