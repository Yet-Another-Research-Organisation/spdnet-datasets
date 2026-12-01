"""Draw the covariance-series diagrams (no data needed).

For every dataset and mode of :data:`spdnet_datasets.series.SERIES_MODES`, the mode cuts a
sample of its ``example_shape`` and the diagram shows exactly the token positions the code
returns:

- the sample as a box (oblique projection; a 2-D sample is a flat slab), its three drawn
  axes named as in :mod:`series_layout` (``Nx``, ``Ny``, ``T``, ``C``, ``J``), each edge and
  label coloured by its role: variables of the covariance (p, blue), observations of a
  token (n_t, orange), token axis (S, green: one index per token);
- every token window as a thin outline and one token highlighted (filled);
- next to every cut axis, its windows as green bars numbered along the axis (the series
  order when one axis is cut; the caption gives the order of a product of windows);
- parts of an axis that no token uses, hatched, and named in the legend (end of an axis
  that no window reaches, joints outside the body parts);
- on the front face, a real sample in transparency (``series_sample[_<mode>].png``, written
  by ``make_series_samples.py`` on a machine that holds the data): a false-colour
  composite, or one value per pixel on the ``turbo`` colour scale shown in the legend;
  skeletons instead get a strip of poses of the sample (``series_skeleton.json``), joints
  coloured by body part when the joints are cut;
- on the right, the highlighted token: ``n_t`` observations of ``p`` variables, its
  ``p × p`` covariance and the ``S × p × p`` series; a caption gives S, p, n_t, the overlap
  and the series order.

Long axes are drawn on a compressed scale (drawn length grows with the logarithm of the
size, so it stays monotone), positions are linear within an axis, and the labels give the
true sizes. HyperPistachio windows depend on the nut: its diagram tokenizes the nut mask of
the sample image.

Output: ``doc/_static/figures/<page>/series_<mode>.png`` and ``series_<mode>_dark.png``,
embedded by the ``dataset-figure`` directive::

    PYTHONPATH=src python doc/tools/make_series_schemas.py            # every dataset
    PYTHONPATH=src python doc/tools/make_series_schemas.py esc50       # some of them
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import series_layout as L  # noqa: E402
from figures_io import THEMES  # noqa: E402

DOC = Path(__file__).resolve().parents[1]
OUT = DOC / "_static" / "figures"
PAGES = {"uav": "uav_hsi_crop"}
ANGLE = math.radians(35)  # depth direction
DEPTH = 0.5  # drawn depth per unit of compressed length
SLAB = 0.32  # depth of a 2-D sample
ROW = 0.21  # spacing of the window bars
W_CANVAS, H_CANVAS = 16.0, 6.4
STRIP = 1.9  # height added below the skeleton diagrams for the strip of poses
CMAP = "turbo"  # one-value samples (spectrograms, profiles, EEG, fMRI)
#: Kind -> what the colour of a one-value sample stands for.
SAMPLE_VALUE = {
    "audio": "feature value (MFCC or log-mel)", "radar": "Doppler spectrogram value",
    "eeg": "potential, centred per electrode", "fmri": "BOLD signal, centred per region",
    "sits": "reflectance, per band over time", "aviris": "reflectance, per band over time",
    "sar_dates": "backscatter (dB), per channel over time",
}
#: Okabe-Ito colours of the body parts on the skeleton strip.
PART_COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"]
#: NTU RGB+D joint pairs (0-based) of the 25-joint skeleton.
NTU_BONES = [(0, 1), (1, 20), (2, 20), (3, 2), (4, 20), (5, 4), (6, 5), (7, 6), (8, 20),
             (9, 8), (10, 9), (11, 10), (12, 0), (13, 12), (14, 13), (15, 14), (16, 0),
             (17, 16), (18, 17), (19, 18), (21, 22), (22, 7), (23, 24), (24, 11)]


def _fmt(n):
    return f"{int(n):,}".replace(",", " ")


def _rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _length(n):
    """Compressed, monotone drawn length of an axis of ``n`` positions."""
    return 1.0 + 1.3 * math.log10(max(n, 1))


def _runs(v):
    """``(start, stop)`` spans of one axis position; a list of indices -> runs."""
    if not isinstance(v, list):
        return [tuple(int(a) for a in v)]
    out = []
    for i in sorted(v):
        if out and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return out


def _union(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def _rows(windows):
    """Greedy rows so that overlapping or touching windows never share a row."""
    ends, rows = [], []
    for w in windows:
        a, b = w[0][0], w[-1][1]
        for r, e in enumerate(ends):
            if a >= e:
                ends[r] = b
                rows.append(r)
                break
        else:
            ends.append(b)
            rows.append(len(ends) - 1)
    return rows


class Axis:
    """One drawn axis: its registry axes, size, name, role and the span of every token."""

    def __init__(self, letters, mode, shape, positions, name, var_letters):
        self.letters = letters
        idx = [mode.axes.index(a) for a in letters]
        names = L.axis_names(name, mode)
        if len(idx) == 1:
            k = idx[0]
            self.size = shape[k]
            self.label, self.meaning = names[letters[0]]
            spans = [_runs(p[k]) for p in positions]
            pooled = mode.defaults.get("n_channels")
            if pooled and k == len(mode.axes) - 1 and pooled < self.size:
                f = self.size / pooled  # positions refer to the pooled channels
                spans = [[(round(a * f), round(b * f)) for a, b in s] for s in spans]
                self.meaning += f" → {pooled} pooled"
        else:  # several axes drawn as one (AVIRIS Ny x Nx): blocks taken one after another
            self.size = int(np.prod([shape[k] for k in idx]))
            self.label = "·".join(names[a][0] for a in letters)
            dims = " × ".join(str(shape[k]) for k in idx)
            self.meaning = f"pixels ({dims})"
            keys = [tuple(tuple(p[k]) for k in idx) for p in positions]
            distinct = sorted(set(keys))
            seg = self.size // len(distinct)
            spans = [[(distinct.index(key) * seg, (distinct.index(key) + 1) * seg)]
                     for key in keys]
            if len(distinct) > 1:
                self.meaning = f"pixels ({dims}, block by block)"
        self.spans = spans
        windows = sorted({tuple(s) for s in spans})
        self.windows = windows if len(windows) > 1 else []
        unit = bool(self.windows) and all(b - a == 1 for s in spans for a, b in s)
        variable = any(a in var_letters for a in letters)
        self.role = "S" if unit else ("p" if variable else "n")
        self.cut = bool(self.windows)
        gaps, at = [], 0
        for a, b in _union([r for s in spans for r in s]):
            if a > at:
                gaps.append((at, a))
            at = b
        if at < self.size:
            gaps.append((at, self.size))
        self.gaps = gaps

    def text(self):
        return f"{self.label} = {_fmt(self.size)} {self.meaning}"


class Box:
    """Oblique projection of a box of drawn lengths (lx, ly, lz) at (x0, y0)."""

    def __init__(self, x0, y0, lx, ly, lz, axes, down):
        self.x0, self.y0, self.l = x0, y0, (lx, ly, lz)
        self.axes, self.down = axes, down

    def pt(self, u, v, w):
        """Point at fractions (u, v, w) of the x, y and z axes (v = 0 at the bottom)."""
        lx, ly, lz = self.l
        return (self.x0 + u * lx + w * lz * math.cos(ANGLE),
                self.y0 + v * ly + w * lz * math.sin(ANGLE))

    def frac(self, k, a, b):
        """Fractions of span (a, b) on drawn axis k (y measured from the bottom)."""
        ax = self.axes[k]
        n = ax.size if ax is not None else 1
        lo, hi = a / n, b / n
        if k == 1 and self.down:
            lo, hi = 1 - hi, 1 - lo
        return lo, hi

    def faces(self, u, v, w):
        """Front, top and right faces of the sub-box of fraction spans u, v, w."""
        P = self.pt
        return [[P(u[0], v[0], w[0]), P(u[1], v[0], w[0]), P(u[1], v[1], w[0]),
                 P(u[0], v[1], w[0])],
                [P(u[0], v[1], w[0]), P(u[1], v[1], w[0]), P(u[1], v[1], w[1]),
                 P(u[0], v[1], w[1])],
                [P(u[1], v[0], w[0]), P(u[1], v[0], w[1]), P(u[1], v[1], w[1]),
                 P(u[1], v[1], w[0])]]

    def footprints(self, u, v, w):
        """The sub-box of fraction spans u, v, w seen on the three visible faces of the
        whole box (front, top, right)."""
        P = self.pt
        return [[P(u[0], v[0], 0), P(u[1], v[0], 0), P(u[1], v[1], 0), P(u[0], v[1], 0)],
                [P(u[0], 1, w[0]), P(u[1], 1, w[0]), P(u[1], 1, w[1]), P(u[0], 1, w[1])],
                [P(1, v[0], w[0]), P(1, v[0], w[1]), P(1, v[1], w[1]), P(1, v[1], w[0])]]

    def token_faces(self, k_token, surface=False):
        out = []
        spans = [ax.spans[k_token] if ax is not None else [(0, 1)] for ax in self.axes]
        draw = self.footprints if surface else self.faces
        for su in spans[0]:
            for sv in spans[1]:
                for sw in spans[2]:
                    out += draw(self.frac(0, *su), self.frac(1, *sv), self.frac(2, *sw))
        return out


def _sample_image(folder, mode_name):
    for f in (folder / f"series_sample_{mode_name}.png", folder / "series_sample.png"):
        if f.is_file():
            from PIL import Image

            return np.asarray(Image.open(f).convert("RGBA"), dtype=np.float64) / 255
    return None


def _example(name, mode, folder):
    """The sample the diagram cuts: zeros of ``example_shape`` (ones inside the object
    mask of the sample image for the modes whose windows depend on the data)."""
    shape = tuple(mode.example_shape)
    if (name, mode.name) in L.DATA_CUT:
        img = _sample_image(folder, mode.name)
        if img is not None:
            mask = img[..., 3] > 0.5
            shape = (*mask.shape, shape[-1])
            return np.broadcast_to(mask[..., None], shape).astype(np.float32), shape
    x = np.zeros(shape, dtype=np.float32)
    if mode.prepare is not None:
        x = mode.prepare(x)
    return x, tuple(x.shape)


def _check(name, mode, axes, obs, k):
    """The highlighted token: product of its spans on the p (n_t) axes against the shape
    of its observations; a mismatch is printed (pooling, decimation, imagettes)."""
    def size(role):
        n = 1
        for ax in axes:
            if ax is not None and ax.role == role:
                n *= sum(b - a for a, b in ax.spans[k])
        return n

    got = (size("p"), size("n"))
    want = (obs[k].shape[1], obs[k].shape[0])
    if got != want:
        print(f"    note {name}/{mode.name}: drawn (p, n_t) = {got}, tokens {want}")


def _collisions(fig, ax, theme, label):
    """Print the labels that overlap another one or leave the figure (bar numbers, drawn
    in the surface colour inside their bars, are left out)."""
    from matplotlib.colors import to_hex

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(x.get_text(), x.get_window_extent(renderer)) for x in ax.texts
             if x.get_text() and to_hex(x.get_color()) != to_hex(theme["surface"])]
    for i, (a, ba) in enumerate(boxes):
        if not fig.bbox.contains(ba.x0, ba.y0) or not fig.bbox.contains(ba.x1, ba.y1):
            print(f"    OUTSIDE {label}: {a!r}")
        for b, bb in boxes[i + 1:]:
            if ba.overlaps(bb):
                print(f"    OVERLAP {label}: {a!r} / {b!r}")


def _skeleton_strip(ax, t, folder, joints, Rectangle):
    """Poses of the sample (``series_skeleton.json``, frames x joints x xyz) in a strip
    below the diagram; joints coloured by their window when the joint axis is cut."""
    f = folder / "series_skeleton.json"
    if not f.is_file():
        return
    x = np.asarray(json.loads(f.read_text())["xyz"], dtype=np.float64)
    n_show = 9
    frames = np.unique(np.linspace(0, len(x) - 1, n_show).round().astype(int))
    # frontal view: horizontal axis along the shoulders (joints 4 -> 8), vertical y
    d = np.nanmean(x[:, 8, [0, 2]] - x[:, 4, [0, 2]], axis=0)
    d = d / (np.linalg.norm(d) or 1.0)
    sel = x[frames]
    xy = np.stack([sel[..., 0] * d[0] + sel[..., 2] * d[1], sel[..., 1]], -1)
    lo, hi = np.nanmin(xy.reshape(-1, 2), 0), np.nanmax(xy.reshape(-1, 2), 0)
    x0, x1, y0, y1 = 0.4, 15.6, -STRIP + 0.32, -0.42
    slot = (x1 - x0) / len(frames)
    s = min((y1 - y0) / max(hi[1] - lo[1], 1e-9), 0.8 * slot / max(hi[0] - lo[0], 1e-9))
    part, cut = {}, joints is not None and joints.cut
    if cut:
        for i, w in enumerate(joints.windows):
            for a, b in w:
                for j in range(a, b):
                    part[j] = i
    elif joints is not None and joints.gaps and joints.size == x.shape[1]:
        part = {j: None for j in range(joints.size)
                if not any(g0 <= j < g1 for g0, g1 in joints.gaps)}
    for k, fr in enumerate(frames):
        cx = x0 + slot * (k + 0.5)
        px = cx + (xy[k, :, 0] - (lo[0] + hi[0]) / 2) * s
        py = y0 + (xy[k, :, 1] - lo[1]) * s
        for a, b in NTU_BONES:
            if a < len(px) and b < len(px):
                ax.plot([px[a], px[b]], [py[a], py[b]], color=t["muted"], lw=1.2, zorder=3)
        for j in range(len(px)):
            c = (PART_COLOURS[part[j] % len(PART_COLOURS)] if cut and j in part
                 else t["ink"] if j in part or not part else t["muted"])
            ax.plot(px[j], py[j], "o", ms=4.2 if j in part or not part else 3.2,
                    mfc=c if j in part or not part else "none", mec=c, mew=0.6, zorder=4)
        ax.text(cx, y0 - 0.06, f"t = {fr}", ha="center", va="top", fontsize=6.2,
                color=t["muted"])
    title = "sample: one pose every few frames along T"
    if cut:
        title += "; joint colour = J window:"
        for i in sorted(set(part.values())):
            ax.text(x0 + 5.5 + 0.3 * i, y1 + 0.12, str(i + 1),
                    fontsize=7.4, color=PART_COLOURS[i % len(PART_COLOURS)],
                    fontweight="bold", va="bottom", ha="center")
    if part:
        title += "" if cut else "; hollow: joints no token uses"
    ax.text(x0, y1 + 0.12, title, fontsize=7.0, color=t["muted"], va="bottom")


def draw(name, mode, path, theme, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.patches import Polygon, Rectangle

    from spdnet_datasets.series.modes import format_overlap

    t = THEMES[theme]
    role = L.ROLE_COLOURS[theme]
    data_cut = (name, mode.name) in L.DATA_CUT
    x, shape = _example(name, mode, folder)
    obs, positions = mode.tokenize(x, **mode.defaults)
    S, p, n_t = len(obs), obs[0].shape[1], min(len(o) for o in obs)
    (lx_, ly_, lz_), down = L.layout(name)
    var = L.variables(name, mode.name, mode.axes)

    def make(letters):
        if letters is None:
            return None
        letters = letters if isinstance(letters, tuple) else (letters,)
        return Axis(letters, mode, shape, positions, name, var)

    axes = [make(lx_), make(ly_), make(lz_)]
    k_hi = S // 2 if S > 2 else 0
    _check(name, mode, axes, obs, k_hi)

    extra = STRIP if L.kind(name) == "skeleton" else 0.0  # strip of poses below
    fig = plt.figure(figsize=(11.0, 11.0 * (H_CANVAS + extra) / W_CANVAS), dpi=120)
    fig.patch.set_facecolor(t["surface"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_CANVAS)
    ax.set_ylim(-extra, H_CANVAS)
    ax.set_aspect("equal")
    ax.axis("off")

    # -- geometry ---------------------------------------------------------------------------
    rows = [_rows(a.windows) if a is not None and a.cut else [] for a in axes]
    nrows = [max(r, default=-1) + 1 for r in rows]
    x0 = 0.4 + 0.75 + ROW * nrows[1] + 0.3
    y0 = 1.0 + 0.75 + ROW * nrows[0] + 0.2
    y0 += ROW * max(nrows[2] - 2, 0) * math.cos(ANGLE)  # many staggered depth bars
    lx, ly = _length(axes[0].size), _length(axes[1].size)
    lz = DEPTH * _length(axes[2].size) if axes[2] is not None else SLAB
    zc, zs = math.cos(ANGLE), math.sin(ANGLE)
    wav, hav = 7.4 - x0, H_CANVAS - 1.05 - y0
    if axes[2] is None:
        s = min((wav - SLAB * zc) / lx, (hav - SLAB * zs) / ly, 1.2)
        lx, ly = lx * s, ly * s
    else:
        s = min(wav / (lx + lz * zc), hav / (ly + lz * zs), 1.2)
        lx, ly, lz = lx * s, ly * s, lz * s
    box = Box(x0, y0, lx, ly, lz, axes, down)
    whole = box.faces((0, 1), (0, 1), (0, 1))
    P = box.pt

    # -- box, data image, hatched parts -------------------------------------------------------
    for f in whole:
        ax.add_patch(Polygon(f, closed=True, facecolor=t["mid"], edgecolor="none", zorder=1))
    kind = L.kind(name)
    img = None if kind == "skeleton" else _sample_image(folder, mode.name)
    scale = False
    if img is not None:
        grey = np.allclose(img[..., 0], img[..., 1]) and np.allclose(img[..., 0], img[..., 2])
        small = max(img.shape[:2]) < 96
        if grey:  # one value per pixel: colour scale, shown in the legend
            rgba = colormaps[CMAP](img[..., 0])
            rgba[..., 3] = img[..., 3]
            img, scale = rgba, True
        img = img.copy()
        if kind in ("hsi", "polsar", "air") and not data_cut:
            # background pixels are observations of the tokens too: the image covers the
            # whole face, background in black
            img[..., :3] *= img[..., 3:]
            img[..., 3] = 1.0
        img[..., 3] *= 0.5
        ax.imshow(img, extent=(x0, x0 + lx, y0, y0 + ly), origin="upper", zorder=2,
                  interpolation="nearest" if small else "antialiased", aspect="auto")
    hatched = []  # (drawn axis, what is hatched)
    if not data_cut:
        for k, a in enumerate(axes):
            if a is None or not a.gaps:
                continue
            if all(g1 == a.size and g0 > 0 for g0, g1 in a.gaps):
                hatched.append(f"{a.label}: end that no window reaches")
            elif all(g0 == 0 or g1 == a.size for g0, g1 in a.gaps):
                hatched.append(f"{a.label}: edges that no window reaches")
            else:
                hatched.append(f"{a.label}: {a.meaning.split(' →')[0]} that no token uses")
            for g0, g1 in a.gaps:
                spans = [(0, 1), (0, 1), (0, 1)]
                spans[k] = box.frac(k, g0, g1)
                faces = box.footprints(*spans)
                for j in {0: (0, 1), 1: (0, 2), 2: (1, 2)}[k]:  # faces that show axis k
                    ax.add_patch(Polygon(faces[j], closed=True, hatch="////", lw=0,
                                         facecolor=(*_rgb(t["muted"]), 0.12),
                                         edgecolor=(*_rgb(t["muted"]), 0.7), zorder=3))

    # -- tokens -------------------------------------------------------------------------------
    for k in range(S):
        if k != k_hi:
            for f in box.token_faces(k, surface=True):
                ax.add_patch(Polygon(f, closed=True, facecolor="none", edgecolor=t["muted"],
                                     lw=0.45, alpha=0.6, zorder=4))
    for f in box.token_faces(k_hi):
        ax.add_patch(Polygon(f, closed=True, facecolor=(*_rgb(role["S"]), 0.3),
                             edgecolor=role["S"], lw=1.4, zorder=5))
    for f in whole:
        ax.add_patch(Polygon(f, closed=True, facecolor="none", edgecolor=t["muted"], lw=0.9,
                             zorder=6))

    # -- role edges and window bars --------------------------------------------------------
    edges = [(P(0, 0, 0), P(1, 0, 0)), (P(0, 0, 0), P(0, 1, 0)), (P(1, 0, 0), P(1, 0, 1))]
    for k, a in enumerate(axes):
        if a is not None:
            (xa, ya), (xb, yb) = edges[k]
            ax.plot([xa, xb], [ya, yb], color=role[a.role], lw=2.8, solid_capstyle="butt",
                    zorder=7)

    def offset(k, pt, off):
        if k == 0:
            return pt[0], pt[1] - off
        if k == 1:
            return pt[0] - off, pt[1]
        return pt[0] + zs * off, pt[1] - zc * off

    def ends(k, f0, f1):
        if k == 0:
            return P(f0, 0, 0), P(f1, 0, 0)
        if k == 1:
            return P(0, f0, 0), P(0, f1, 0)
        return P(1, 0, f0), P(1, 0, f1)

    numbered = set()
    for k, a in enumerate(axes):
        if a is None or not a.cut:
            continue
        n = len(a.windows)
        shown = set(range(n)) if n <= 16 else {0, 1, 2, n - 1}
        for i, (w, r) in enumerate(zip(a.windows, rows[k], strict=True)):
            for g, (s0, s1) in enumerate(w):
                pa, pb = ends(k, *box.frac(k, s0, s1))
                off = 0.22 + ROW * r
                pa, pb = offset(k, pa, off), offset(k, pb, off)
                vx, vy = pb[0] - pa[0], pb[1] - pa[1]
                d = math.hypot(vx, vy) or 1.0
                gap = min(0.025, d / 6)
                pa = (pa[0] + gap * vx / d, pa[1] + gap * vy / d)
                pb = (pb[0] - gap * vx / d, pb[1] - gap * vy / d)
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=role["S"], lw=6.0,
                        solid_capstyle="butt", zorder=7)
                if i in shown and g == 0 and d > (0.3 if k == 2 else 0.15):
                    numbered.add(id(a))
                    ax.text((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, str(i + 1),
                            ha="center", va="center", fontsize=5.4, color=t["surface"],
                            fontweight="bold", zorder=8)

    # -- axis labels --------------------------------------------------------------------------
    def windows_text(a):
        if a.role == "S":
            return f"{len(a.windows)} windows of one index each"
        return f"{len(a.windows)} windows" + (", numbered along the axis" if id(a) in numbered
                                              else "")

    a = axes[0]
    yl = y0 - 0.22 - ROW * nrows[0] - 0.1
    ax.text(x0 + lx / 2, yl, a.text(), ha="center", va="top", fontsize=8.6,
            color=role[a.role])
    if a.cut:
        ax.text(x0 + lx / 2, yl - 0.32, windows_text(a), ha="center", va="top", fontsize=7.2,
                color=role["S"])
    a = axes[1]
    xl = x0 - 0.22 - ROW * nrows[1] - 0.1
    ax.text(xl, y0 + ly / 2, a.text(), ha="right", va="center", rotation=90, fontsize=8.6,
            color=role[a.role])
    if a.cut:
        ax.text(xl - 0.32, y0 + ly / 2, windows_text(a), ha="right", va="center",
                rotation=90, fontsize=7.2, color=role["S"])
    a = axes[2]
    if a is not None:
        mx, my = P(1, 0, 0.5)
        off = 0.3 + ROW * nrows[2]
        tx, ty = mx + zs * off + 0.05, my - zc * off
        ax.text(tx, ty, a.text(), ha="left", va="top", fontsize=8.6, color=role[a.role])
        if a.cut:
            ax.text(tx, ty - 0.32, windows_text(a), ha="left", va="top", fontsize=7.2,
                    color=role["S"])

    # -- title, legend --------------------------------------------------------------------
    family = {"temporal": "time series of covariances", "vision": "vision tokens"}[mode.family]
    ax.text(0.3, H_CANVAS - 0.22, f"{name} · {mode.name}", fontsize=10.5, color=t["ink"],
            fontweight="bold", va="top")
    ax.text(0.3, H_CANVAS - 0.66, family, fontsize=8, color=t["muted"], va="top")
    lg_x, lg_y = 10.1, H_CANVAS - 0.4
    for j, r in enumerate(("p", "n", "S")):
        y = lg_y - 0.34 * j
        ax.plot([lg_x, lg_x + 0.42], [y, y], color=role[r], lw=3, solid_capstyle="butt")
        ax.text(lg_x + 0.55, y, L.ROLE_LABELS[r], fontsize=7.6, color=t["ink"], va="center")
    y = lg_y - 0.34 * 3
    if hatched:
        ax.add_patch(Rectangle((lg_x, y - 0.1), 0.42, 0.2, hatch="////", lw=0.6,
                               facecolor=(*_rgb(t["muted"]), 0.12),
                               edgecolor=(*_rgb(t["muted"]), 0.7)))
        for j, h in enumerate(hatched):
            ax.text(lg_x + 0.55, y - 0.28 * j, ("hatched, " if j == 0 else "") + h,
                    fontsize=7.6, color=t["ink"], va="center")
        y -= 0.34 + 0.28 * (len(hatched) - 1)
    if scale:  # the colour scale of the sample, as drawn (half transparent on the box)
        ramp = colormaps[CMAP](np.linspace(0, 1, 64))[None]
        ramp[..., 3] = 0.5
        ax.add_patch(Rectangle((lg_x, y - 0.09), 0.9, 0.18, facecolor=t["mid"], lw=0))
        ax.imshow(ramp, extent=(lg_x, lg_x + 0.9, y - 0.09, y + 0.09), aspect="auto",
                  zorder=2)
        ax.text(lg_x - 0.06, y, "low", fontsize=6.4, color=t["muted"], va="center",
                ha="right")
        ax.text(lg_x + 0.96, y, "high", fontsize=6.4, color=t["muted"], va="center")
        ax.text(lg_x + 1.42, y, f"sample: {SAMPLE_VALUE.get(kind, 'value')}",
                fontsize=7.6, color=t["ink"], va="center")
    if kind == "skeleton":
        _skeleton_strip(ax, t, folder, axes[1], Rectangle)

    # -- the highlighted token, its covariance and the series ------------------------------------
    green = role["S"]
    bx, by, th, tw = 10.6, 1.75, 1.75, 0.62
    ax.add_patch(Rectangle((bx, by), tw, th, facecolor=(*_rgb(green), 0.3), edgecolor=green,
                           lw=1.2))
    ax.plot([bx - 0.1, bx - 0.1], [by, by + th], color=role["n"], lw=2.6,
            solid_capstyle="butt")
    ax.plot([bx, bx + tw], [by + th + 0.1, by + th + 0.1], color=role["p"], lw=2.6,
            solid_capstyle="butt")
    ax.text(bx - 0.22, by + th / 2, f"n_t = {_fmt(len(obs[k_hi]))}", rotation=90,
            ha="right", va="center", fontsize=8, color=role["n"])
    ax.text(bx + tw / 2, by + th + 0.22, f"p = {p}", ha="center", va="bottom", fontsize=8,
            color=role["p"])
    ax.text(bx + tw / 2, by - 0.12, f"token {k_hi + 1}", ha="center", va="top",
            fontsize=7.6, color=green)
    mid = by + th / 2
    ax.annotate("", (bx + tw + 0.75, mid), (bx + tw + 0.12, mid),
                arrowprops={"arrowstyle": "->", "color": t["muted"], "lw": 0.9})
    ax.text(bx + tw + 0.43, mid + 0.08, "cov", ha="center", va="bottom", fontsize=7.6,
            color=t["muted"])
    cx, side = bx + tw + 0.85, 1.05
    cy = mid - side / 2
    ax.add_patch(Rectangle((cx, cy), side, side, facecolor=(*_rgb(role["p"]), 0.18),
                           edgecolor=role["p"], lw=1.2))
    ax.text(cx + side / 2, cy - 0.12, f"{p} × {p}", ha="center", va="top", fontsize=7.6,
            color=role["p"])
    ax.annotate("", (cx + side + 0.65, mid), (cx + side + 0.1, mid),
                arrowprops={"arrowstyle": "->", "color": t["muted"], "lw": 0.9})
    sx, n_show, st, sq = cx + side + 0.78, min(S, 6), 0.13, 0.85
    for j in range(n_show):
        hi = j == min(k_hi, n_show - 1)
        ax.add_patch(Rectangle((sx + st * j, cy + st * j * 0.7), sq, sq,
                               facecolor=(*_rgb(green), 0.55 if hi else 0.16),
                               edgecolor=green, lw=0.9, zorder=2 + j))
    ax.text(sx + (sq + st * (n_show - 1)) / 2, cy - 0.12, f"S = {S} tokens", ha="center",
            va="top", fontsize=7.6, color=green)

    # -- caption -----------------------------------------------------------------------------
    cut = [a for a in axes if a is not None and a.cut]
    overlap = {} if data_cut else mode.overlap()
    overlap = {L.display(name, a): v for a, v in overlap.items()}
    if len(cut) > 1:
        changes = [a for a in cut if a.spans[0] != a.spans[1]]
        inner = changes[0] if changes else cut[-1]
        rank = {a: min(mode.axes.index(x) for x in a.letters) for a in cut}
        outer = " × ".join(a.label for a in sorted(cut, key=rank.get) if a is not inner)
        order = f"series order: {outer} windows outer, {inner.label} windows inner"
    elif cut:
        order = f"series order: along {cut[0].label}"
    else:
        order = "a single token"
    if data_cut:
        overlap_text = "50 % between neighbouring windows (step = half a window)"
        note = "windows of this nut: those entirely inside it"
    else:
        overlap_text = format_overlap(overlap) if overlap else "none"
        note = "typical sample, every observation valid"
    n_text = (f"n_t = {_fmt(n_t)}" if len({len(o) for o in obs}) == 1
              else f"n_t = {_fmt(n_t)} to {_fmt(max(len(o) for o in obs))}")
    line1 = f"S = {S} tokens  ·  p = {p}  ·  {n_text}  ·  overlap: {overlap_text}"
    drawn_p = 1
    for a in axes:
        if a is not None and a.role == "p":
            drawn_p *= sum(b - a_ for a_, b in a.spans[k_hi])
    if drawn_p > p and not mode.defaults.get("n_channels"):
        note += f"  ·  one variable in {round(drawn_p / p)} kept (p = {p})"
    line2 = f"{order}  ·  {note}"
    ax.text(0.3, 0.62, line1, fontsize=8.4, color=t["ink"], va="center")
    ax.text(0.3, 0.27, line2, fontsize=7.6, color=t["muted"], va="center")

    _collisions(fig, ax, t, f"{name}/{mode.name}")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=t["surface"])
    plt.close(fig)
    buf.seek(0)
    from PIL import Image

    Image.open(buf).convert("RGB").quantize(colors=160, method=Image.Quantize.MEDIANCUT,
                                            dither=Image.Dither.NONE).save(path, optimize=True)


def main(argv=None):
    from spdnet_datasets.series import SERIES_MODES

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("datasets", nargs="*", help="registry names (default: all)")
    args = parser.parse_args(argv)
    for name in args.datasets or SERIES_MODES:
        folder = OUT / PAGES.get(name, name)
        folder.mkdir(parents=True, exist_ok=True)
        keep = set()
        for mode in SERIES_MODES[name].values():
            for theme, suffix in (("light", ""), ("dark", "_dark")):
                path = folder / f"series_{mode.name}{suffix}.png"
                draw(name, mode, path, theme, folder)
                keep.add(path.name)
        for old in sorted(folder.glob("series_*.png")):  # modes that no longer exist
            if old.name not in keep and not old.name.startswith("series_sample"):
                old.unlink()
                print(f"  removed {old.name}")
        print(f"{name}: {len(SERIES_MODES[name])} modes -> {folder}")


if __name__ == "__main__":
    main()
