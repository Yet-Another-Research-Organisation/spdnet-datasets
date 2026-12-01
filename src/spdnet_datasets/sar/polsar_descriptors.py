"""Polarimetric descriptors of the imagettes of a quad-pol amplitude cell.

Source of the ``descriptors_p16`` and ``descriptors_p48`` covariance-series modes of
AIR-PolSAR-Seg (:data:`spdnet_datasets.series.SERIES_MODES`). A cell of amplitudes
``(H, W, 4)`` (HH, HV, VH, VV) is turned into intensities ``I = A^2``, floored at 1 (amplitude
1 DN) before any dB value; the cross-polarisation channel is ``X = (HV + VH) / 2`` (HV and VH
are near-duplicates by reciprocity: their dB values correlate with a median of 0.85 over the
pixels of a cell) and ``SPAN = HH + HV + VH + VV``. Imagettes of ``s x s`` pixels on a grid of
step ``step`` cover the cell; :func:`imagette_descriptors` returns one descriptor vector per
imagette, as a grid ``(R, C, p)`` with ``R = (H - s) // step + 1``.

``p16`` (:data:`P16`, imagettes of 8 x 8, step 4): mean and standard deviation of the dB
values of HH, X and VV; the ratios X/HH, X/VV and HV/VH of the imagette mean intensities, in
dB; the SPAN mean and standard deviation in dB; the GLCM contrast, entropy, homogeneity and
correlation of the SPAN dB (16 levels); the pixel correlation of the HH and VV dB values.
VV/HH is left out: in dB it equals X/HH - X/VV, so the 17 features would be rank-deficient.

``p48`` (:data:`P48`, imagettes of 16 x 16, step 8): mean dB, std dB, coefficient of
variation, skewness and kurtosis of the intensities of HH, X and VV (15); the three ratios (3);
the SPAN mean and std dB (2); the 4 GLCM properties of HH, X, VV and SPAN, 32 levels (16);
the log mean Gabor energy of the SPAN dB at frequencies 0.1 and 0.25 and 4 orientations,
filtered once on the whole cell (8); the same on X, averaged over the orientations (2); the
pixel correlations of HH and VV, and of HV and VH, in dB (2).

GLCM: distance 1, offsets at 0, 45, 90 and 135 degrees, symmetric and normalised, the four
properties averaged over the offsets (as ``skimage.feature.graycomatrix``); the dB values are
quantised between fixed bounds (:data:`GLCM_BOUNDS`: the 1 and 99 % quantiles of the training
cells of the ``recommended`` split, cells of 128 px for ``p16`` and of 256 px for ``p48``).
Gabor kernels: those of ``skimage.filters.gabor_kernel`` (bandwidth 1, 3 standard deviations),
ported to numpy. Constant imagettes give finite values (a zero standard deviation gives a zero
correlation, skewness and kurtosis, and a GLCM correlation of 1).
"""

import numpy as np
from scipy import ndimage

__all__ = ["GLCM_BOUNDS", "P16", "P48", "SETTINGS", "gabor_kernel", "glcm_properties",
           "imagette_descriptors", "intensities"]

EPS = 1.0  # intensity floor (amplitude 1 DN) before dB and in the ratios
OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))  # 0, 45, 90, 135 degrees, distance 1
FREQUENCIES = (0.1, 0.25)
THETAS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)

P16 = ("mdB_HH", "mdB_X", "mdB_VV", "sdB_HH", "sdB_X", "sdB_VV", "r_X/HH", "r_X/VV",
       "r_HV/VH", "SPAN_mdB", "SPAN_sdB", "glcm_con_SPAN", "glcm_ent_SPAN", "glcm_hom_SPAN",
       "glcm_cor_SPAN", "rho_HH_VV")
P48 = (tuple(f"{s}_{c}" for c in ("HH", "X", "VV")
             for s in ("mdB", "sdB", "cv", "skew", "kurt"))
       + ("r_X/HH", "r_X/VV", "r_HV/VH", "SPAN_mdB", "SPAN_sdB")
       + tuple(f"glcm_{g}_{c}" for c in ("HH", "X", "VV", "SPAN")
               for g in ("con", "ent", "hom", "cor"))
       + tuple(f"gabor_SPAN_f{f}_t{t}" for f in FREQUENCIES for t in (0, 45, 90, 135))
       + ("gabor_X_f0.1", "gabor_X_f0.25", "rho_HH_VV", "rho_HV_VH"))

#: Quantisation bounds (dB) of the GLCM channels: 1 and 99 % quantiles of the training cells
#: (``recommended`` split; 2 000 pixels drawn per cell) of AIR-PolSAR-Seg, measured on BERTHA
#: in November 2026 with cells of 128 px (``p16``) and 256 px (``p48``).
GLCM_BOUNDS = {
    "p16": {"SPAN": (35.11, 64.97)},
    "p48": {"HH": (23.52, 57.28), "X": (26.93, 58.18), "VV": (25.11, 56.64),
            "SPAN": (35.08, 63.60)},
}
#: Imagette size, step and GLCM levels of each descriptor set.
SETTINGS = {"p16": {"size": 8, "step": 4, "levels": 16},
            "p48": {"size": 16, "step": 8, "levels": 32}}


def intensities(amplitudes):
    """``{"HH", "HV", "VH", "VV", "X", "SPAN"}`` intensity maps of an ``(H, W, 4)`` amplitude
    cell (HH, HV, VH, VV), float64."""
    A = np.asarray(amplitudes, dtype=np.float64)
    if A.ndim != 3 or A.shape[-1] != 4:
        raise ValueError(f"expected (H, W, 4) amplitudes HH, HV, VH, VV, got {A.shape}")
    power = A * A
    out = {k: power[..., j] for j, k in enumerate(("HH", "HV", "VH", "VV"))}
    out["X"] = (out["HV"] + out["VH"]) / 2
    out["SPAN"] = power.sum(-1)
    return out


def _db(intensity):
    return 10 * np.log10(np.maximum(intensity, EPS))


def _windows(img, size, step):
    """``(R, C, size, size)`` view of the imagettes of ``img`` (H, W)."""
    v = np.lib.stride_tricks.sliding_window_view(img, (size, size))
    return v[::step, ::step]


def _central(w):
    return w - w.mean(axis=(-2, -1), keepdims=True)


def _moments(w):
    """Mean and population standard deviation over the last two axes."""
    d = _central(w)
    return w.mean(axis=(-2, -1)), np.sqrt((d * d).mean(axis=(-2, -1)))


def _pixel_correlation(a, b):
    """Pearson correlation of the pixels of each pair of imagettes (0 if one is constant)."""
    da, db = _central(a), _central(b)
    sa = np.sqrt((da * da).mean(axis=(-2, -1)))
    sb = np.sqrt((db * db).mean(axis=(-2, -1)))
    cov = (da * db).mean(axis=(-2, -1))
    ok = (sa > 1e-12) & (sb > 1e-12)
    return np.where(ok, cov / np.where(ok, sa * sb, 1.0), 0.0)


def _shape_statistics(w):
    """Coefficient of variation, skewness and kurtosis (Fisher, biased, as scipy.stats) of
    the intensities of each imagette; 0 for a constant imagette."""
    m = w.mean(axis=(-2, -1))
    d = _central(w)
    m2 = (d ** 2).mean(axis=(-2, -1))
    m3 = (d ** 3).mean(axis=(-2, -1))
    m4 = (d ** 4).mean(axis=(-2, -1))
    sd = np.sqrt(m2)
    ok = sd > 1e-12 * np.maximum(np.abs(m), 1.0)
    safe = np.where(ok, m2, 1.0)
    return (sd / np.maximum(m, EPS), np.where(ok, m3 / safe ** 1.5, 0.0),
            np.where(ok, m4 / safe ** 2 - 3.0, 0.0))


def quantize(db, bounds, levels):
    """Grey levels ``0..levels-1`` of dB values between fixed ``bounds`` (clipped)."""
    lo, hi = bounds
    q = np.floor((np.asarray(db) - lo) / (hi - lo) * levels)
    return np.clip(q, 0, levels - 1).astype(np.int64)


def glcm_properties(q, levels):
    """Contrast, entropy, homogeneity and correlation of the GLCM of each imagette.

    ``q``: ``(N, s, s)`` grey levels. Symmetric normalised co-occurrence matrices at distance
    1 for the four offsets of 0, 45, 90 and 135 degrees (as ``skimage.feature.graycomatrix``
    with ``symmetric=True, normed=True``); each property is averaged over the offsets.
    Returns ``(N, 4)``.
    """
    q = np.asarray(q, dtype=np.int64)
    N, s, _ = q.shape
    L = levels
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    out = np.zeros((N, 4))
    for dr, dc in OFFSETS:
        a = q[:, :s - dr, max(0, -dc):s - max(0, dc)]
        b = q[:, dr:, max(0, dc):s + min(0, dc)]
        codes = (np.arange(N)[:, None] * L * L + (a * L + b).reshape(N, -1)).ravel()
        P = np.bincount(codes, minlength=N * L * L).reshape(N, L, L).astype(np.float64)
        P = P + P.transpose(0, 2, 1)
        P /= np.maximum(P.sum(axis=(1, 2), keepdims=True), 1.0)
        con = (P * (i - j) ** 2).sum(axis=(1, 2))
        hom = (P / (1.0 + (i - j) ** 2)).sum(axis=(1, 2))
        ent = -(P * np.log(np.where(P > 0, P, 1.0))).sum(axis=(1, 2))
        mi, mj = (P * i).sum(axis=(1, 2)), (P * j).sum(axis=(1, 2))
        si = np.sqrt((P * (i - mi[:, None, None]) ** 2).sum(axis=(1, 2)))
        sj = np.sqrt((P * (j - mj[:, None, None]) ** 2).sum(axis=(1, 2)))
        num = (P * (i - mi[:, None, None]) * (j - mj[:, None, None])).sum(axis=(1, 2))
        ok = si * sj >= 1e-12
        cor = np.where(ok, num / np.where(ok, si * sj, 1.0), 1.0)
        out += np.stack([con, ent, hom, cor], -1)
    return out / len(OFFSETS)


def gabor_kernel(frequency, theta=0.0, bandwidth=1.0, n_stds=3):
    """Complex Gabor kernel, as ``skimage.filters.gabor_kernel`` (no offset, equal sigmas)."""
    b = bandwidth
    sigma = (np.sqrt(np.log(2) / 2.0) / np.pi * (2.0 ** b + 1) / (2.0 ** b - 1)) / frequency
    ct, st = np.cos(theta), np.sin(theta)
    x0 = np.ceil(max(abs(n_stds * sigma * ct), abs(n_stds * sigma * st), 1))
    y0 = np.ceil(max(abs(n_stds * sigma * ct), abs(n_stds * sigma * st), 1))
    y, x = np.meshgrid(np.arange(-y0, y0 + 1), np.arange(-x0, x0 + 1), indexing="ij")
    rotx = x * ct + y * st
    roty = -x * st + y * ct
    g = np.exp(-0.5 * (rotx ** 2 + roty ** 2) / sigma ** 2) / (2 * np.pi * sigma * sigma)
    return g * np.exp(1j * 2 * np.pi * frequency * rotx)


_KERNELS = {(f, t): gabor_kernel(f, theta=t) for f in FREQUENCIES for t in THETAS}


def _gabor_energy(img, frequency, theta):
    k = _KERNELS[(frequency, theta)]
    re = ndimage.convolve(img, np.real(k), mode="reflect")
    im = ndimage.convolve(img, np.imag(k), mode="reflect")
    return re * re + im * im


def imagette_descriptors(amplitudes, kind="p16", *, size=None, step=None):
    """Descriptor grid ``(R, C, p)`` of an ``(H, W, 4)`` amplitude cell (see the module).

    ``kind``: ``"p16"`` (:data:`P16`) or ``"p48"`` (:data:`P48`); ``size`` and ``step`` of
    the imagettes default to :data:`SETTINGS`.
    """
    if kind not in SETTINGS:
        raise ValueError(f"kind must be one of {sorted(SETTINGS)}, got {kind!r}")
    cfg = SETTINGS[kind]
    s, st, L = size or cfg["size"], step or cfg["step"], cfg["levels"]
    inten = intensities(amplitudes)
    D = {k: _db(v) for k, v in inten.items()}
    W = {k: _windows(v, s, st) for k, v in D.items()}
    R, C = W["HH"].shape[:2]
    bounds = GLCM_BOUNDS[kind]

    def mean_intensity(k):
        return np.maximum(_windows(inten[k], s, st).mean(axis=(-2, -1)), EPS)

    m = {k: mean_intensity(k) for k in ("HH", "X", "VV", "HV", "VH")}
    ratios = [10 * np.log10(m["X"] / m["HH"]), 10 * np.log10(m["X"] / m["VV"]),
              10 * np.log10(m["HV"] / m["VH"])]

    def glcm(k):
        q = quantize(D[k], bounds[k], L)
        return glcm_properties(_windows(q, s, st).reshape(R * C, s, s), L).reshape(R, C, 4)

    feats = []
    if kind == "p16":
        mdb, sdb = zip(*(_moments(W[k]) for k in ("HH", "X", "VV")), strict=True)
        feats += [*mdb, *sdb, *ratios, *_moments(W["SPAN"])]
        feats += list(np.moveaxis(glcm("SPAN"), -1, 0))
        feats.append(_pixel_correlation(W["HH"], W["VV"]))
    else:
        for k in ("HH", "X", "VV"):
            feats += [*_moments(W[k]), *_shape_statistics(_windows(inten[k], s, st))]
        feats += [*ratios, *_moments(W["SPAN"])]
        for k in ("HH", "X", "VV", "SPAN"):
            feats += list(np.moveaxis(glcm(k), -1, 0))
        for f in FREQUENCIES:
            for t in THETAS:
                e = _windows(_gabor_energy(D["SPAN"], f, t), s, st).mean(axis=(-2, -1))
                feats.append(np.log(e + 1e-12))
        for f in FREQUENCIES:
            e = np.mean([_gabor_energy(D["X"], f, t) for t in THETAS], axis=0)
            feats.append(np.log(_windows(e, s, st).mean(axis=(-2, -1)) + 1e-12))
        feats += [_pixel_correlation(W["HH"], W["VV"]), _pixel_correlation(W["HV"], W["VH"])]
    out = np.stack(feats, -1)
    expected = len(P16 if kind == "p16" else P48)
    assert out.shape[-1] == expected, (out.shape, expected)
    return out
