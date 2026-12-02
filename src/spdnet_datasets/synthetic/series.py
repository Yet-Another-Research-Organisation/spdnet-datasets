"""
Synthetic series of SPD matrices (covariance series) for sequence models.

Generation, step by step:

1. Trajectory. ``G(0) = random_SPD(p, cond)``; a random tangent vector of norm
   ``trajectory_norm`` (in orthonormal coordinates at ``G(0)``) gives
   ``G(T-1) = Exp_{G(0)}(v)``; the centres ``G(t)`` are sampled along the
   affine-invariant geodesic ``G(0) -> G(T-1)``.
2. Class centres. ``N`` tangent vectors ``u_i`` of norm ``class_radius``, at angles
   ``360°/N`` (by default) in a random plane orthogonal to ``v``, with their mean
   removed. They are parallel-transported along the trajectory, so the class
   configuration is the same at every ``t``: ``G_i(t) = Exp_{G(t)}(u_i(t))``.
   Optional tangent noise (centred over the classes, so that ``G(t)`` stays the
   centre of the centres) adds variability over time.
3. Samples. A sequence of class ``i`` is ``(Sigma_0, ..., Sigma_{T-1})`` with
   ``Sigma_t`` drawn independently around ``G_i(t)`` from a Wishart (or inverse
   Wishart) distribution whose arithmetic mean is ``G_i(t)``, with ``df`` per class.

Scenarios (``SeriesConfig.scenario``):

- ``"static"`` (default, the steps above): the class is readable at every step.
- ``"rotating"``: only the temporal order carries the class. Each series ``n`` of
  class ``i`` has its own class vector ``u_{i,n}(t) = r (cos a e1 + sin a e2)`` with
  ``a = phi_n + c_i omega t``: a random phase ``phi_n`` (uniform) and a class-specific
  angular speed ``c_i`` (``class_speeds``, default +1, -1, +2, ...), ``omega = pi / (T - 1)``.
  At any fixed step, the class vector is uniform on the circle of radius ``r`` for every
  class: a single token says nothing about the class, its direction of rotation does.
  The centre of the centres is ``G(t)`` in expectation over the phase. ``target``, ``match_log_det`` and
  ``class_angles`` are not defined for this scenario: setting them raises ``ValueError``.
- ``"per_position"``: as ``"static"``, but the plane of the class vectors is drawn
  independently at each step (orthogonal to ``v``): ``u_i(t) = r (cos a_i e1(t) + sin a_i e2(t))``.
  The class is readable at every step, but its signature differs from one position to the
  next, as for spectral windows or calendar dates: each position has its own identity.

Continuous target (``SeriesConfig.target = "continuous"``, regression), with the plane of
``"static"`` or ``"per_position"``: each series ``n`` draws ``y_n ~ U[-1, 1]`` and its centres are
``Exp_{G(t)}(r y_n e1(t))``. The label is ``y_n``; ``G(t)`` is the centre of the centres in
expectation over ``y``. ``n_series_per_class * n_classes`` series are drawn, as for classes.

Options, all off by default (the default outputs do not change):

- geometry: ``class_layout="orthogonal"`` (one orthonormal tangent direction per class,
  equidistant classes), ``trajectory="random_walk"`` (G(t) drifts by steps
  of norm ``trajectory_norm / (T - 1)`` in a new random direction at each step, the class
  vectors are parallel-transported step by step);
- tokens: ``token_estimator`` (SCM or Ledoit-Wolf estimated from ``n_obs`` Gaussian
  observations around G_i(t), instead of a Wishart draw);
- dispersion per class: ``df``, ``n_obs`` and ``tangent_noise_std`` take one value or one value
  per class (the class radius is common to all classes);
- corruptions, applied in this order after sampling, each from its own random stream (a token
  that is not corrupted is the token of the uncorrupted dataset): additive SPD noise
  (``noise_level``, ``noise_fraction``), ill-conditioned tokens (``ill_conditioned_fraction``,
  ``ill_conditioned_kappa``), masked tokens (``mask_mode``, ``mask_fraction``, ``min_tokens``:
  identity tokens and a boolean ``SeriesData.mask``, as in
  :class:`~spdnet_datasets.series.CovarianceSeries`).

``n_steps=1`` gives plain covariance generation (the trajectory is ``G(0)``), except for the
rotating scenario, which needs two steps.

I.i.d. covariance datasets (one generator for all synthetic data): with ``n_steps=1``,
``class_centres`` replaces step 2 by an i.i.d. construction of the class centres, from eigenvalue
profiles (``"spectral"``, :func:`spectral_centres`) or from per-class perturbations of a random SPD
matrix (``"perturbed"``, :func:`perturbed_centres`), and ``distribution="isospectral"`` adds a token
distribution with the spectrum of the centre and Haar eigenvectors (:func:`sample_isospectral`).
The former ``ScaleMatrixGeneratorDiagonal``, ``ScaleMatrixGeneratorBlock`` and ``WishartGenerator``
(module ``data_generator``, deprecated) are thin wrappers of :func:`generate_series`. The formulas
are on the documentation page *Synthetic data*.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    affine_invariant_distance,
    affine_invariant_exp,
    affine_invariant_exp_coordinates,
    affine_invariant_mean,
    affine_invariant_parallel_transport,
)
from yetanotherspdnet.functions.spd_linalg import (
    eigh_operation,
    sqrtm_SPD,
    sym_coordinates_to_matrix,
    symmetric_eigh,
)
from yetanotherspdnet.random.spd import random_SPD

from spdnet_datasets.core.estimators import ESTIMATORS, estimate_covariance

# offsets of the random streams of the options: an option that is off draws nothing, and an
# option that is on does not change the draws of the others
_STREAMS = {"random_walk": 1, "estimator": 2, "noise": 3, "ill_conditioned": 4, "mask": 5}


@dataclass
class SeriesConfig:
    """Parameters of the synthetic covariance-series generator."""

    n_features: int = 3
    n_classes: int = 3
    n_steps: int = 8
    trajectory_norm: float = 6.3
    """Norm of the tangent vector v from G(0) to G(T-1): d_AI(G(0), G(T-1))."""
    class_radius: float = 0.3
    """Norm r of the class vectors u_i before centring (exact for default angles)."""
    class_angles: list[float] | None = None
    """Angles (degrees) of the u_i in their plane; default 360°/N spacing."""
    class_layout: str = "plane"
    """"plane" (the u_i in a plane orthogonal to v, at ``class_angles``) or "orthogonal"
    (u_i = r e_i with orthonormal e_i orthogonal to v, then centred: equidistant classes). The
    tangent space has dimension d = p(p+1)/2, so "orthogonal" needs n_classes <= d - 1
    (``ValueError`` otherwise): it is meaningful for p >= 3. At p = 2 (d = 3) at most two classes
    fit, and two classes are equidistant in any layout: "orthogonal" is then the plane layout
    up to a rotation and a factor 1/sqrt(2) on the distances."""
    trajectory: str = "geodesic"
    """"geodesic" (G(t) on the geodesic G(0) -> Exp_{G(0)}(v)) or "random_walk"."""
    df: int | list[int] = 300
    """Wishart degrees of freedom, one value or one per class."""
    distribution: str = "wishart"
    """'wishart', 'inverse_wishart' (both of arithmetic mean G_i(t)) or 'isospectral' (Q G_i(t) Q^T
    with a Haar rotation Q per token: every token has the spectrum of its centre; ``df`` is not
    used)."""
    isospectral_blocks: list[int] | None = None
    """'isospectral' only: sizes of the diagonal blocks of Q (summing to p), Q = diag(Q_1, ...,
    Q_k) with independent Haar Q_j; None for a single block (Q Haar on O(p))."""
    class_centres: str = "tangent"
    """Construction of the class centres: "tangent" (default, G_i(t) = Exp_{G(t)}(u_i(t))),
    "spectral" (:func:`spectral_centres`) or "perturbed" (:func:`perturbed_centres`). The last two
    are i.i.d. constructions without time axis: they need ``n_steps=1`` and the static scenario."""
    centre_options: dict = field(default_factory=dict)
    """Keyword arguments of :func:`spectral_centres` or :func:`perturbed_centres` (besides
    ``n_features`` and ``n_classes``); the ``seed`` of :func:`perturbed_centres` defaults to
    ``seed``."""
    tangent_noise_std: float | list[float] = 0.0
    """Std of the per-step tangent noise on each u_i (coordinates at G(t)), one value or one per
    class; the std before the noise is centred over the classes."""
    g0_cond: float = 10.0
    match_log_det: bool = False
    """Wishart only: scale the samples of class i by exp(-E[log det(W/df_i)] / p), so that
    E[log det Sigma] = log det G_i(t) whatever df_i (removes the df-dependent shift of log det,
    a linear signature of the dispersion; the arithmetic mean is then no longer G_i(t))."""
    scenario: str = "static"
    """"static" or "rotating" (see module docstring)."""
    class_speeds: list[float] | None = None
    """"rotating" only: angular speed of each class, in units of pi / (T - 1)."""
    target: str = "class"
    """"class" (labels are class indices) or "continuous" (regression, see module docstring)."""
    token_estimator: str | None = None
    """None (Wishart draws) or an estimator of :mod:`spdnet_datasets.core.estimators`
    ("scm", "ledoit_wolf", ...): each token is estimated from ``n_obs`` Gaussian observations
    N(0, G_i(t)), centred by their sample mean; ``df`` is then not used."""
    n_obs: int | list[int] | None = None
    """Observations per token with ``token_estimator`` (at least p + 1), one value or one per
    class."""
    noise_level: float = 0.0
    """Additive SPD noise, relative to the scale of each token: Sigma + (tr(Sigma) / p) N N^T, N (p, p)
    with N(0, noise_level^2 / p) entries, so that E[N N^T] = noise_level^2 I (same level for all classes)."""
    noise_fraction: float = 1.0
    """Probability that a token receives the additive noise (when ``noise_level > 0``)."""
    ill_conditioned_fraction: float = 0.0
    """Probability that a token (or a whole series, see ``ill_conditioned_by``) has its
    spectrum stretched to the condition number ``ill_conditioned_kappa``."""
    ill_conditioned_kappa: float = 1e6
    """Target condition number of the stretched tokens (eigenvectors and log det kept)."""
    ill_conditioned_by: str = "token"
    """"token" (independent draws) or "series" (every token of a drawn series)."""
    mask_mode: str | None = None
    """None, "random" (masked positions drawn uniformly) or "truncate" (the last tokens are
    masked: a variable-length series padded at the end)."""
    mask_fraction: float = 0.0
    """Probability that a token is masked; the count per series is then capped so that at
    least ``min_tokens`` tokens remain."""
    min_tokens: int = 1
    """Fewest unmasked tokens per series (at most ``n_steps``)."""
    seed: int = 0

    def df_per_class(self) -> list[int]:
        return self.per_class("df")

    def per_class(self, name: str) -> list:
        """Option ``name`` (``df``, ``n_obs``, ``tangent_noise_std``) as one value per class."""
        value = getattr(self, name)
        if not isinstance(value, list | tuple):
            return [value] * self.n_classes
        if len(value) != self.n_classes:
            raise ValueError(f"{name}: one value per class ({self.n_classes}), got {len(value)}")
        return list(value)


@dataclass
class SeriesData:
    data: torch.Tensor
    """(n_series, T, p, p) SPD samples."""
    labels: torch.Tensor
    """(n_series,) class indices (float targets for a continuous target)."""
    trajectory: torch.Tensor
    """(T, p, p) centres of the class centres G(t)."""
    centres: torch.Tensor
    """(N, T, p, p) class centres G_i(t); "rotating": (n_series, T, p, p), one per series."""
    info: dict = field(default_factory=dict)
    mask: torch.Tensor | None = None
    """(n_series, T) bool, False for a masked token (an identity matrix); None without masking."""


def _orthonormal_frame(
    first: torch.Tensor, n_vectors: int, generator: torch.Generator
) -> torch.Tensor:
    """Orthonormal vectors (n_vectors, d) whose first one is along `first`."""
    d = first.shape[-1]
    assert n_vectors <= d
    random = torch.randn(d, n_vectors - 1, dtype=first.dtype, generator=generator)
    basis, _ = torch.linalg.qr(torch.cat([first[:, None], random], dim=1))
    basis = basis * torch.sign(basis[:, :1].T @ first)  # keep the orientation of `first`
    return basis.T


def sample_wishart(
    centres: torch.Tensor,
    df: int,
    n_samples: int,
    generator: torch.Generator,
    inverse: bool = False,
    parametrisation: Literal["mean", "scale"] = "mean",
) -> torch.Tensor:
    """
    Wishart or inverse Wishart SPD samples around ``centres``.

    ``parametrisation="mean"`` (default): the arithmetic mean of the samples is ``G`` = ``centres``.
    Wishart: ``Sigma = G^{1/2} (X X^T / df) G^{1/2}``, ``X`` of shape (p, df), N(0, 1), that is
    ``W(G / df, df)``. Inverse Wishart: ``Sigma = (df - p - 1) G^{1/2} (X X^T)^{-1} G^{1/2}``,
    that is ``W^{-1}((df - p - 1) G, df)``, which needs ``df > p + 1``.

    ``parametrisation="scale"``: ``centres`` is the scale matrix ``S`` of ``scipy.stats.wishart``
    and ``scipy.stats.invwishart``: ``Sigma = S^{1/2} (X X^T)^{+-1} S^{1/2}``, of mean ``df S``
    (Wishart) or ``S / (df - p - 1)`` (inverse Wishart, defined for ``df > p + 1``); the samples
    exist for any ``df >= p``. The same draws, rescaled.

    centres : (..., p, p) -> samples : (n_samples, ..., p, p)
    """
    assert parametrisation in ("mean", "scale"), f"unknown parametrisation {parametrisation!r}"
    normalise = parametrisation == "mean"
    p = centres.shape[-1]
    shape = (n_samples, *centres.shape[:-2], p, df)
    x = torch.randn(shape, dtype=centres.dtype, generator=generator)
    scatter = x @ x.mT
    if inverse:
        assert df > p + 1 or (not normalise and df >= p), "inverse Wishart mean needs df > p + 1"
        white = torch.linalg.inv(scatter)
        if normalise:
            white = (df - p - 1) * white
    else:
        assert df >= p, "Wishart samples are SPD only for df >= p"
        white = scatter / df if normalise else scatter
    centres_sqrtm = sqrtm_SPD(centres)[0]
    return centres_sqrtm @ white @ centres_sqrtm


def sample_isospectral(
    centres: torch.Tensor,
    n_samples: int,
    generator: torch.Generator,
    blocks: list[int] | None = None,
) -> torch.Tensor:
    """
    SPD samples with the spectrum of ``centres`` and random eigenvectors: ``Sigma = Q G Q^T``.

    ``Q`` is drawn from the Haar distribution on O(p) (``blocks=None``), or on the block-diagonal
    subgroup ``diag(Q_1, ..., Q_k)`` with independent Haar ``Q_j`` of sizes ``blocks``. Every
    sample has exactly the eigenvalues of its centre; with a single block its arithmetic mean is
    ``tr(G) / p I``, not ``G``.

    centres : (..., p, p) -> samples : (n_samples, ..., p, p)
    """
    p = centres.shape[-1]
    blocks = [p] if blocks is None else list(blocks)
    assert sum(blocks) == p and min(blocks) > 0, "blocks must be positive sizes summing to p"
    shape = (n_samples, *centres.shape[:-2])
    rotation = torch.zeros((*shape, p, p), dtype=centres.dtype)
    start = 0
    for size in blocks:
        z = torch.randn((*shape, size, size), dtype=centres.dtype, generator=generator)
        q, r = torch.linalg.qr(z)  # Haar: signs of the diagonal of r moved to q
        q = q * torch.sign(r.diagonal(dim1=-2, dim2=-1))[..., None, :]
        rotation[..., start:start + size, start:start + size] = q
        start += size
    samples = rotation @ centres @ rotation.mT
    return (samples + samples.mT) / 2


def generate_eigenvalues(
    matrix_size: int,
    max_value: float,
    conditioning: float,
    mode: Literal["constant", "linspace", "geomspace"] = "geomspace",
    n_discriminant: int = 2,
    discriminant_position: Literal["large", "small", "mixed"] = "large",
    class_idx: int = 0,
    class_separation_ratio: float = 0.01,
) -> np.ndarray:
    """
    Eigenvalue profile of class ``class_idx``, in descending order.

    The profile spans ``[max_value / conditioning, max_value]``: ``"geomspace"`` or
    ``"linspace"`` spacing, or ``"constant"`` (``n_discriminant`` eigenvalues at the maximum, the
    others at the minimum). For class ``c``, ``n_discriminant`` eigenvalues, at the large end, the
    small end or both (``discriminant_position``), are multiplied by
    ``(1 + class_separation_ratio) ** c``.
    """
    min_value = max_value / conditioning

    if mode == "constant":
        eigenvalues = np.full(matrix_size, min_value)
        eigenvalues[:n_discriminant] = max_value
    elif mode == "linspace":
        eigenvalues = np.linspace(max_value, min_value, matrix_size)
    elif mode == "geomspace":
        eigenvalues = np.geomspace(max_value, min_value, matrix_size)
    else:
        raise ValueError(f"Unknown eigenvalue mode: {mode}")

    # Apply class-specific perturbation to discriminant eigenvalues
    if class_idx > 0:
        multiplier = (1 + class_separation_ratio) ** class_idx

        if discriminant_position == "large":
            eigenvalues[:n_discriminant] *= multiplier
        elif discriminant_position == "small":
            eigenvalues[-n_discriminant:] *= multiplier
        elif discriminant_position == "mixed":
            n_large = n_discriminant // 2
            n_small = n_discriminant - n_large
            eigenvalues[:n_large] *= multiplier
            if n_small > 0:
                eigenvalues[-n_small:] *= multiplier
        else:
            raise ValueError(f"Unknown discriminant_position: {discriminant_position}")

    return eigenvalues


def spectral_centres(
    n_features: int,
    n_classes: int,
    max_value: float = 100.0,
    conditioning: float = 100.0,
    mode: Literal["constant", "linspace", "geomspace"] = "geomspace",
    n_discriminant: int = 2,
    discriminant_position: Literal["large", "small", "mixed"] = "large",
    class_separation_ratio: float = 0.01,
) -> torch.Tensor:
    """Diagonal class centres ``diag(lambda_c)``, ``lambda_c`` from :func:`generate_eigenvalues`.

    -> (n_classes, p, p) float64
    """
    return torch.stack([
        torch.diag(torch.from_numpy(generate_eigenvalues(
            n_features, max_value, conditioning, mode, n_discriminant, discriminant_position,
            class_idx=c, class_separation_ratio=class_separation_ratio)))
        for c in range(n_classes)
    ])


def perturbed_centres(
    n_features: int,
    n_classes: int,
    conditioning: float = 100.0,
    perturbation_strength: float = 0.25,
    seed: int = 42,
) -> torch.Tensor:
    """Class centres ``B + s ||B||_F P_c / ||P_c||_F`` around a shared random SPD matrix ``B``.

    ``B = random_SPD(p, conditioning)`` (seed ``seed``) and ``P_c = random_SPD(p, 5)`` (seed
    ``seed + c + 1000``), ``s`` = ``perturbation_strength``; ``1e-6 I`` is added. These are the
    scale matrices of the former ``WishartGenerator``, bit for bit.

    -> (n_classes, p, p) float64
    """
    generator = torch.Generator().manual_seed(seed)
    base = random_SPD(n_features=n_features, n_matrices=1, cond=conditioning, dtype=torch.float64,
                      generator=generator).numpy()
    if base.ndim == 3:
        base = base[0]
    centres = []
    for c in range(n_classes):
        generator = torch.Generator().manual_seed(seed + c + 1000)
        pert = random_SPD(n_features=n_features, n_matrices=1, cond=5.0, dtype=torch.float64,
                          generator=generator).numpy()
        if pert.ndim == 3:
            pert = pert[0]
        pert = pert / np.linalg.norm(pert, "fro")
        pert = pert * np.linalg.norm(base, "fro") * perturbation_strength
        perturbed = base + pert
        perturbed = (perturbed + perturbed.T) / 2
        perturbed += np.eye(n_features) * 1e-6
        centres.append(perturbed)
    return torch.from_numpy(np.array(centres))


_CENTRES = {"spectral": spectral_centres, "perturbed": perturbed_centres}


def wishart_log_det_bias(p: int, df: int) -> float:
    """E[log det(X X^T / df)], X of shape (p, df) with N(0, 1) entries (Wishart W(I, df) / df)."""
    i = torch.arange(1, p + 1, dtype=torch.float64)
    return (torch.special.digamma((df - i + 1) / 2).sum() + p * math.log(2) - p * math.log(df)).item()


def sample_covariance(
    centres: torch.Tensor,
    n_obs: int,
    n_samples: int,
    generator: torch.Generator,
    estimator: str = "scm",
) -> torch.Tensor:
    """
    SPD samples estimated from ``n_obs`` Gaussian observations ``x ~ N(0, G)`` around ``centres``.

    Each sample is ``estimate_covariance(X, estimator)`` (:mod:`spdnet_datasets.core.estimators`,
    observations centred by their sample mean) of ``X = Z G^{1/2}``, ``Z`` of shape
    (n_obs, p) with N(0, 1) entries. For ``"scm"`` this is a Wishart draw with ``n_obs - 1``
    degrees of freedom, scaled by ``(n_obs - 1) / n_obs``; the other estimators (Ledoit-Wolf
    shrinkage, M-estimators) have no closed-form distribution.

    centres : (..., p, p) -> samples : (n_samples, ..., p, p)
    """
    p = centres.shape[-1]
    z = torch.randn((n_samples, *centres.shape[:-2], n_obs, p), dtype=centres.dtype, generator=generator)
    observations = (z @ sqrtm_SPD(centres)[0]).reshape(-1, n_obs, p).numpy()
    covs = np.stack([estimate_covariance(x, estimator, check=False) for x in observations])
    return torch.from_numpy(covs).reshape(n_samples, *centres.shape[:-2], p, p)


def _stream(config: SeriesConfig, name: str) -> torch.Generator:
    """Random stream of one option, independent of the main one (seeded by ``config.seed``)."""
    return torch.Generator().manual_seed(config.seed * 1_000_003 + _STREAMS[name])


def _step_distance(config: SeriesConfig) -> float:
    """d(G(t), G(t+1)): ``trajectory_norm / (T - 1)``, 0 for a single step."""
    return config.trajectory_norm / (config.n_steps - 1) if config.n_steps > 1 else 0.0


def _n_over_p(config: SeriesConfig) -> float | list[float] | None:
    """Observations per token over p: ``n_obs / p``, or ``df / p`` for Wishart draws (a Wishart
    draw with df degrees of freedom is the SCM of df observations of known mean)."""
    p = config.n_features
    if config.distribution == "isospectral":
        return None
    n = config.n_obs if config.token_estimator is not None else config.df
    return [k / p for k in n] if isinstance(n, list | tuple) else n / p


def _check_config(config: SeriesConfig) -> None:
    """Raise ``ValueError`` for an unknown option value or an unsupported combination."""
    p, n_classes = config.n_features, config.n_classes
    choices = {"class_layout": ("plane", "orthogonal"), "trajectory": ("geodesic", "random_walk"),
               "ill_conditioned_by": ("token", "series"), "mask_mode": (None, "random", "truncate"),
               "token_estimator": (None, *ESTIMATORS),
               "distribution": ("wishart", "inverse_wishart", "isospectral"),
               "class_centres": ("tangent", *_CENTRES)}
    for name, allowed in choices.items():
        if getattr(config, name) not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {getattr(config, name)!r}")
    if config.scenario == "rotating" and config.n_steps < 2:
        raise ValueError("the rotating scenario needs n_steps >= 2 (the class is a rotation speed)")
    if config.scenario == "rotating" or config.target == "continuous":
        if config.class_layout != "plane":
            raise ValueError("class_layout='orthogonal' is defined for class targets of the static "
                             "and per_position scenarios")
    if config.class_layout == "orthogonal":
        if n_classes > p * (p + 1) // 2 - 1:
            raise ValueError(f"class_layout='orthogonal' gives each class its own tangent direction "
                             f"orthogonal to the trajectory: n_classes = {n_classes} needs at least "
                             f"n_classes + 1 directions, but p = {p} has d = p(p+1)/2 = "
                             f"{p * (p + 1) // 2} (at most {p * (p + 1) // 2 - 1} classes; p >= 3 "
                             f"for more than 2 classes)")
        if config.class_angles is not None:
            raise ValueError("class_angles is defined for class_layout='plane'")
    per_class = {name: isinstance(getattr(config, name), list | tuple)
                 for name in ("df", "n_obs", "tangent_noise_std")}
    for name in per_class:
        config.per_class(name)  # checks the length of a list
    if config.target == "continuous" and any(per_class.values()):
        raise ValueError("df, n_obs and tangent_noise_std take a single value for a continuous target")
    if config.token_estimator is not None:
        if any(n is None or n < p + 1 for n in config.per_class("n_obs")):
            raise ValueError("token_estimator needs n_obs >= p + 1 (the observations are centred)")
        if config.distribution != "wishart" or config.match_log_det:
            raise ValueError("token_estimator replaces the Wishart draws: distribution and "
                             "match_log_det do not apply")
    if config.match_log_det and config.distribution != "wishart":
        raise ValueError("match_log_det is defined for Wishart samples")
    if config.isospectral_blocks is not None:
        blocks = config.isospectral_blocks
        if config.distribution != "isospectral" or sum(blocks) != p or min(blocks) < 1:
            raise ValueError("isospectral_blocks: positive block sizes summing to p, with "
                             "distribution='isospectral'")
    if config.class_centres == "tangent":
        if config.centre_options:
            raise ValueError("centre_options needs class_centres='spectral' or 'perturbed'")
    else:
        tangent_only = {"n_steps": config.n_steps != 1, "scenario": config.scenario != "static",
                        "target": config.target != "class", "class_layout": config.class_layout != "plane",
                        "class_angles": config.class_angles is not None,
                        "tangent_noise_std": any(std != 0 for std in config.per_class("tangent_noise_std"))}
        if any(tangent_only.values()):
            raise ValueError(f"class_centres={config.class_centres!r} builds i.i.d. class centres "
                             f"(n_steps=1, static scenario, class target): "
                             f"{[k for k, v in tangent_only.items() if v]} do not apply")
    for name in ("noise_fraction", "ill_conditioned_fraction", "mask_fraction"):
        if not 0 <= getattr(config, name) <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if config.ill_conditioned_kappa <= 1:
        raise ValueError("ill_conditioned_kappa must be > 1")
    if not 1 <= config.min_tokens <= config.n_steps:
        raise ValueError("min_tokens must be in [1, n_steps]")


def _random_walk(config: SeriesConfig, g0: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """G(t+1) = Exp_{G(t)}(step w_t), unit w_t in coordinates at G(t); w_0 = ``direction``.

    g0 : (p, p) -> trajectory : (T, p, p)
    """
    step = _step_distance(config)
    generator = _stream(config, "random_walk")
    points = [g0]
    for t in range(1, config.n_steps):
        if t > 1:
            direction = torch.randn(direction.shape, dtype=direction.dtype, generator=generator)
            direction = direction / direction.norm()
        points.append(affine_invariant_exp_coordinates(step * direction[None], points[-1]).reshape(g0.shape))
    return torch.stack(points)


def _transport(config: SeriesConfig, tangent_g0: torch.Tensor, g0: torch.Tensor,
               trajectory: torch.Tensor) -> torch.Tensor:
    """Parallel transport of tangent vectors at G(0) (..., 1 or T, p, p) to every G(t).

    Along the geodesic, directly from G(0) to G(t); along a random walk, step by step
    G(0) -> G(1) -> ... -> G(t) (transport depends on the path).
    """
    if config.trajectory == "geodesic":
        return affine_invariant_parallel_transport(tangent_g0, g0, trajectory)
    tangent = tangent_g0.expand(*tangent_g0.shape[:-3], *trajectory.shape).clone()
    for s in range(1, len(trajectory)):
        tangent[..., s:, :, :] = affine_invariant_parallel_transport(
            tangent[..., s:, :, :], trajectory[s - 1], trajectory[s])
    return tangent


def _sample_tokens(config: SeriesConfig, centres: torch.Tensor, df: int, n_obs: int | None, n_samples: int,
                   generator: torch.Generator, estimator_generator: torch.Generator) -> torch.Tensor:
    """Wishart draws (default), isospectral draws, or estimated covariances (``token_estimator``)."""
    if config.distribution == "isospectral":
        return sample_isospectral(centres, n_samples, generator, config.isospectral_blocks)
    if config.token_estimator is None:
        return sample_wishart(centres, df, n_samples, generator,
                              inverse=config.distribution == "inverse_wishart")
    return sample_covariance(centres, n_obs, n_samples, estimator_generator, config.token_estimator)


def _stretch_condition(tokens: torch.Tensor, kappa: float) -> torch.Tensor:
    """Spectrum stretched to condition number ``kappa``, eigenvectors and log det kept.

    ``log lambda' = m + a (log lambda - m)``, ``m`` the mean log-eigenvalue and
    ``a = log kappa / log(lambda_max / lambda_min)``, i.e. ``Sigma' = det(Sigma)^{(1-a)/p} Sigma^a``.
    """
    eigvals, eigvecs = symmetric_eigh(tokens)
    log = eigvals.log()
    mean = log.mean(dim=-1, keepdim=True)
    stretch = math.log(kappa) / (log[..., -1:] - log[..., :1])
    return eigh_operation(eigvals, eigvecs, lambda x: torch.exp(mean + stretch * (x.log() - mean)))


def _corrupt(config: SeriesConfig, series: SeriesData) -> SeriesData:
    """Additive noise, ill-conditioned tokens, then masking (each from its own random stream)."""
    data = series.data
    n, n_steps, p = data.shape[0], data.shape[1], data.shape[-1]
    if config.noise_level > 0:
        generator = _stream(config, "noise")
        noisy = torch.rand(n, n_steps, generator=generator) < config.noise_fraction
        z = config.noise_level / math.sqrt(p) * torch.randn(n, n_steps, p, p, dtype=data.dtype,
                                                             generator=generator)
        scale = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # tr(Sigma) / p
        data = data + (noisy * scale)[..., None, None] * (z @ z.mT)
        series.info["noisy"] = noisy
    if config.ill_conditioned_fraction > 0:
        generator = _stream(config, "ill_conditioned")
        shape = (n, n_steps) if config.ill_conditioned_by == "token" else (n, 1)
        ill = (torch.rand(shape, generator=generator) < config.ill_conditioned_fraction).expand(n, n_steps)
        data = data.clone()
        data[ill] = _stretch_condition(data[ill], config.ill_conditioned_kappa)
        series.info["ill_conditioned"] = ill.clone()
    if config.mask_mode is not None:
        generator = _stream(config, "mask")
        n_masked = (torch.rand(n, n_steps, generator=generator) < config.mask_fraction).sum(dim=1)
        n_masked = n_masked.clamp(max=n_steps - config.min_tokens)[:, None]
        if config.mask_mode == "random":  # rank of each position in a random order
            rank = torch.rand(n, n_steps, generator=generator).argsort(dim=1).argsort(dim=1)
            series.mask = rank >= n_masked
        else:  # truncate: valid tokens are a prefix
            series.mask = torch.arange(n_steps) < n_steps - n_masked
        data = data.clone()
        data[~series.mask] = torch.eye(p, dtype=data.dtype)
    series.data = data
    return series


def generate_series(config: SeriesConfig, n_series_per_class: int) -> SeriesData:
    """Generate labelled covariance series following ``config`` (see module docstring)."""
    _check_config(config)
    return _corrupt(config, _generate(config, n_series_per_class))


def _generate(config: SeriesConfig, n_series_per_class: int) -> SeriesData:
    """Series before the corruptions (noise, ill-conditioning, masking)."""
    p, n_classes, n_steps = config.n_features, config.n_classes, config.n_steps
    dim = p * (p + 1) // 2
    dtype = torch.float64
    generator = torch.Generator().manual_seed(config.seed)
    estimator_generator = _stream(config, "estimator")
    if config.class_centres != "tangent":
        return _iid_series(config, n_series_per_class, generator, estimator_generator)

    # 1. trajectory G(t) along the geodesic G(0) -> Exp_{G(0)}(v), or a random walk from G(0)
    g0 = random_SPD(p, cond=config.g0_cond, dtype=dtype, generator=generator)
    direction = torch.randn(dim, dtype=dtype, generator=generator)
    direction = direction / direction.norm()
    if config.trajectory == "random_walk":
        trajectory = _random_walk(config, g0, direction)
    else:
        steps = torch.linspace(0, 1, n_steps, dtype=dtype)[:, None]
        trajectory = affine_invariant_exp_coordinates(
            steps * config.trajectory_norm * direction, g0
        )

    # 2. class vectors at G(0), in a random plane orthogonal to v, mean removed
    _, e1, e2 = _orthonormal_frame(direction, 3, generator)
    g0_sqrtm = sqrtm_SPD(g0)[0]
    if config.scenario == "rotating":
        return _rotating_series(config, n_series_per_class, generator, g0, g0_sqrtm, trajectory, e1, e2,
                                estimator_generator)
    assert config.scenario in ("static", "per_position"), f"unknown scenario {config.scenario}"
    angles = config.class_angles
    if angles is None:
        angles = [360 * i / n_classes for i in range(n_classes)]
    angles = torch.tensor(angles, dtype=dtype) * math.pi / 180
    if config.scenario == "per_position":  # one plane per step: (T, 2, d)
        planes = torch.stack([_orthonormal_frame(direction, 3, generator)[1:] for _ in range(n_steps)])
    else:
        planes = torch.stack([e1, e2])[None]  # the same plane at every step
    if config.target == "continuous":
        return _continuous_series(config, n_series_per_class * n_classes, generator, g0, g0_sqrtm, trajectory,
                                  planes[:, 0], estimator_generator)
    assert config.target == "class", f"unknown target {config.target}"
    radius = config.class_radius
    if config.class_layout == "orthogonal":  # u_i = r e_i, e_i orthonormal and orthogonal to v
        n_frames = n_steps if config.scenario == "per_position" else 1
        frames = torch.stack([_orthonormal_frame(direction, n_classes + 1, generator)[1:]
                              for _ in range(n_frames)])  # (1 or T, N, d)
        class_coords = radius * frames.transpose(0, 1)  # (N, 1 or T, d)
    else:
        class_coords = radius * (
            torch.cos(angles)[:, None, None] * planes[None, :, 0] + torch.sin(angles)[:, None, None] * planes[None, :, 1]
        )  # (N, 1 or T, d)
    class_coords = class_coords - class_coords.mean(dim=0)

    # tangent vectors at G(0), parallel-transported to every G(t)
    tangent_g0 = g0_sqrtm @ sym_coordinates_to_matrix(class_coords, p) @ g0_sqrtm
    tangent = _transport(config, tangent_g0, g0, trajectory)  # (N, T, p, p)

    # optional tangent noise, centred over the classes (coordinates at G(t))
    if any(std > 0 for std in config.per_class("tangent_noise_std")):
        std = config.tangent_noise_std
        if isinstance(std, list | tuple):  # one std per class
            std = torch.tensor(std, dtype=dtype)[:, None, None]
        noise = std * torch.randn(
            n_classes, n_steps, dim, dtype=dtype, generator=generator
        )
        noise = noise - noise.mean(dim=0)
        traj_sqrtm = sqrtm_SPD(trajectory)[0]
        tangent = tangent + traj_sqrtm @ sym_coordinates_to_matrix(noise, p) @ traj_sqrtm

    # G_i(t) = Exp_{G(t)}(u_i(t)): SPD for any tangent vector, noise included
    centres = affine_invariant_exp(trajectory, tangent)

    # 3. tokens around each G_i(t)
    radius = class_coords.norm(dim=-1).amax(dim=-1)
    return _sample_classes(config, n_series_per_class, trajectory, centres, radius, generator, estimator_generator)


def _iid_series(config: SeriesConfig, n_series_per_class: int, generator: torch.Generator,
                estimator_generator: torch.Generator) -> SeriesData:
    """i.i.d. class centres (``class_centres`` "spectral" or "perturbed"), a single step.

    The trajectory is the affine-invariant mean of the class centres.
    """
    options = dict(config.centre_options)
    if config.class_centres == "perturbed":
        options.setdefault("seed", config.seed)
    centres = _CENTRES[config.class_centres](config.n_features, config.n_classes, **options)[:, None]
    trajectory = affine_invariant_mean(centres[:, 0], n_iterations=50)[None]  # (1, p, p)
    radius = affine_invariant_distance(trajectory[None], centres)[:, 0]
    return _sample_classes(config, n_series_per_class, trajectory, centres, radius, generator, estimator_generator)


def _sample_classes(config: SeriesConfig, n_series_per_class: int, trajectory: torch.Tensor,
                    centres: torch.Tensor, radius: torch.Tensor, generator: torch.Generator,
                    estimator_generator: torch.Generator) -> SeriesData:
    """Tokens of every class around its centres G_i(t) (N, T, p, p): ``n_series_per_class`` each."""
    p = config.n_features
    data, labels = [], []
    for i, (df, n_obs) in enumerate(zip(config.df_per_class(), config.per_class("n_obs"), strict=True)):
        samples = _sample_tokens(config, centres[i], df, n_obs, n_series_per_class, generator,
                                 estimator_generator)
        if config.match_log_det:
            assert config.distribution == "wishart", "match_log_det is defined for Wishart samples"
            samples = samples * math.exp(-wishart_log_det_bias(p, df) / p)
        data.append(samples)
        labels.append(torch.full((n_series_per_class,), i))
    info = {
        "step_distance": _step_distance(config),
        "class_radius": radius,
        "n_over_p": _n_over_p(config),
    }
    return SeriesData(torch.cat(data), torch.cat(labels), trajectory, centres, info)


def _rotating_series(
    config: SeriesConfig,
    n_series_per_class: int,
    generator: torch.Generator,
    g0: torch.Tensor,
    g0_sqrtm: torch.Tensor,
    trajectory: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    estimator_generator: torch.Generator,
) -> SeriesData:
    """Scenario "rotating": one centre series per sample, the class is the rotation speed."""
    p, n_classes, n_steps = config.n_features, config.n_classes, config.n_steps
    unsupported = {"tangent_noise_std": config.tangent_noise_std != 0, "target": config.target != "class",
                   "match_log_det": config.match_log_det, "class_angles": config.class_angles is not None}
    if any(unsupported.values()):
        raise ValueError(f"the rotating scenario does not support {[k for k, v in unsupported.items() if v]}")
    speeds = config.class_speeds
    if speeds is None:
        speeds = [(1 + i // 2) * (-1) ** i for i in range(n_classes)]  # +1, -1, +2, -2, ...
    assert len(speeds) == n_classes, "one speed per class"
    omega = math.pi / (n_steps - 1)
    steps = torch.arange(n_steps, dtype=g0.dtype)
    data, labels, centres = [], [], []
    for i, (df, n_obs) in enumerate(zip(config.df_per_class(), config.per_class("n_obs"), strict=True)):
        phases = 2 * math.pi * torch.rand(n_series_per_class, 1, dtype=g0.dtype, generator=generator)
        angles = phases + speeds[i] * omega * steps  # (n, T)
        coords = config.class_radius * (
            torch.cos(angles)[..., None] * e1 + torch.sin(angles)[..., None] * e2
        )  # (n, T, d) at G(0)
        tangent_g0 = g0_sqrtm @ sym_coordinates_to_matrix(coords, p) @ g0_sqrtm
        tangent = _transport(config, tangent_g0, g0, trajectory)
        series_centres = affine_invariant_exp(trajectory, tangent)  # (n, T, p, p)
        samples = _sample_tokens(config, series_centres, df, n_obs, 1, generator, estimator_generator)[0]
        data.append(samples)
        centres.append(series_centres)
        labels.append(torch.full((n_series_per_class,), i))
    info = {
        "step_distance": _step_distance(config),
        "class_radius": torch.full((n_classes,), config.class_radius),
        "class_speeds": speeds,
        "n_over_p": _n_over_p(config),
    }
    return SeriesData(torch.cat(data), torch.cat(labels), trajectory, torch.cat(centres), info)


def _continuous_series(
    config: SeriesConfig,
    n_series: int,
    generator: torch.Generator,
    g0: torch.Tensor,
    g0_sqrtm: torch.Tensor,
    trajectory: torch.Tensor,
    directions: torch.Tensor,
    estimator_generator: torch.Generator,
) -> SeriesData:
    """Continuous target: y ~ U[-1, 1] per series, centres Exp_{G(t)}(r y e1(t)); directions (1 or T, d)."""
    p = config.n_features
    assert config.tangent_noise_std == 0 and not config.match_log_det, "not defined for a continuous target"
    targets = 2 * torch.rand(n_series, dtype=g0.dtype, generator=generator) - 1
    coords = config.class_radius * targets[:, None, None] * directions  # (n, 1 or T, d) at G(0)
    tangent_g0 = g0_sqrtm @ sym_coordinates_to_matrix(coords, p) @ g0_sqrtm
    tangent = _transport(config, tangent_g0, g0, trajectory)
    centres = affine_invariant_exp(trajectory, tangent)  # (n, T, p, p)
    data = _sample_tokens(config, centres, config.df, config.n_obs, 1, generator, estimator_generator)[0]
    info = {"step_distance": _step_distance(config), "class_radius": config.class_radius,
            "n_over_p": _n_over_p(config)}
    return SeriesData(data, targets, trajectory, centres, info)


def validate_series(series: SeriesData, quantile: float = 0.95) -> dict:
    """
    Diagnostics of a generated series dataset (all distances are affine-invariant):

    - ``min_eigval``: smallest eigenvalue over all samples (SPD check)
    - ``max_cond_trajectory``: largest condition number of the G(t)
    - ``step_distance``: d(G(t), G(t+1)), constant along the geodesic and the random walk
      (0 for a single step)
    - ``class_radius``: max_i d(G(t), G_i(t))
    - ``separation_ratio``: step_distance / class_radius (the spec asks for > 2)
    - ``dispersion_q``: per class, ``quantile`` of d(Sigma, G_i(t)) over the unmasked
      tokens; for a continuous target (one centre series per sample), a single value over
      all the samples
    - ``no_temporal_overlap``: step_distance > 2 * max dispersion_q, i.e. the
      samples of G_i(t) and G_i(t+1) do not overlap
    - ``mask_fraction``: fraction of masked tokens (0 without masking)
    - ``kappa``: 5, 50 and 95 % quantiles of the condition number of the unmasked tokens
    - ``n_over_p``: observations per token over p (``df / p`` for Wishart draws; a list when
      ``df``, or ``n_obs`` with ``token_estimator``, is given per class)
    """
    data, labels, centres = series.data, series.labels, series.centres
    trajectory = series.trajectory
    assert "class_speeds" not in series.info, "validate_series checks the static scenario"
    mask = series.mask if series.mask is not None else torch.ones(data.shape[:2], dtype=torch.bool)
    steps = affine_invariant_distance(trajectory[:-1], trajectory[1:])
    radius = affine_invariant_distance(trajectory[None], centres)
    if labels.is_floating_point():  # continuous target: centres (n_series, T, p, p), one per sample
        dispersion = torch.quantile(affine_invariant_distance(data, centres)[mask], quantile)[None]
    else:
        dispersion = torch.stack(
            [
                torch.quantile(
                    affine_invariant_distance(data[labels == i], centres[i])[mask[labels == i]],
                    quantile,
                )
                for i in range(centres.shape[0])
            ]
        )
    step_distance = steps.mean().item() if len(steps) else 0.0
    eigvals = torch.linalg.eigvalsh(data[mask])
    kappa = eigvals[:, -1] / eigvals[:, 0]
    return {
        "min_eigval": torch.linalg.eigvalsh(data).min().item(),
        "max_cond_trajectory": torch.linalg.cond(trajectory).max().item(),
        "step_distance": step_distance,
        "step_distance_spread": (steps.max() - steps.min()).item() if len(steps) else 0.0,
        "class_radius": radius.max().item(),
        "separation_ratio": step_distance / radius.max().item(),
        "dispersion_q": dispersion.tolist(),
        "no_temporal_overlap": step_distance > 2 * dispersion.max().item(),
        "mask_fraction": 1 - mask.double().mean().item(),
        "kappa": torch.quantile(kappa, torch.tensor([0.05, 0.5, 0.95], dtype=kappa.dtype)).tolist(),
        "n_over_p": series.info.get("n_over_p"),
    }
