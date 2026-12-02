"""
Covariance simulators: one class per generative model of labelled SPD matrices.

::

    CovarianceSimulator (ABC)
    ├── WishartSimulator      i.i.d. covariances around class centres (T = 1)
    ├── SeriesSimulator       covariance series (SeriesConfig / generate_series)
    └── AnisotropicSimulator  i.i.d. covariances with an anisotropic tangent nuisance

A simulator holds a configuration dataclass (``simulator.config``) and draws a
dataset with :meth:`~CovarianceSimulator.sample`; the same seed gives the same
dataset. Every result has ``data`` (SPD matrices, float64 unless ``dtype``), ``labels``, ``mask``
and ``info``, so that ``create_dataloaders(result.data, result.labels)`` works for
the i.i.d. simulators. The samplers themselves are the module-level functions of
:mod:`spdnet_datasets.synthetic.series` (:func:`~.series.sample_wishart`,
:func:`~.series.sample_isospectral`, :func:`~.series.spectral_centres`,
:func:`~.series.perturbed_centres`, :func:`~.series.generate_series`): the classes
only organise their parameters. The formulas are on the documentation page
*Synthetic data*.
"""

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from yetanotherspdnet.functions.spd_geometries.affine_invariant import (
    affine_invariant_mean,
)
from yetanotherspdnet.functions.spd_linalg import (
    expm_symmetric,
    logm_SPD,
    sqrtm_SPD,
    sym_coordinates_to_matrix,
)
from yetanotherspdnet.random.spd import random_SPD

from .series import (
    SeriesConfig,
    SeriesData,
    _check_config,
    generate_series,
    perturbed_centres,
    sample_isospectral,
    sample_wishart,
    spectral_centres,
    validate_series,
)

_CENTRES = {"spectral": spectral_centres, "perturbed": perturbed_centres}


@dataclass
class SimulationResult:
    """Labelled SPD matrices drawn by an i.i.d. simulator."""

    data: torch.Tensor
    """(n, p, p) SPD matrices of the configured dtype (float64 by default), grouped by class."""
    labels: torch.Tensor
    """(n,) int64 class indices."""
    info: dict = field(default_factory=dict)
    """Quantities of the model (class centres, rotation, ...), see each simulator."""
    mask: torch.Tensor | None = None
    """Always None for i.i.d. matrices (kept for a common interface with :class:`SeriesData`)."""


def _per_class(value, n_classes: int, name: str) -> list:
    """Option ``name`` (``n_per_class``, ``df``) as one value per class."""
    if isinstance(value, list | tuple):
        if len(value) != n_classes:
            raise ValueError(f"{name}: one value per class ({n_classes}), got {len(value)}")
        return list(value)
    return [value] * n_classes


def _as_dtype(dtype: torch.dtype | str) -> torch.dtype:
    """Floating torch dtype from a dtype or its name ("float32", "torch.float32")."""
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"dtype must be a floating torch dtype, got {dtype!r}")
    return dtype


def _labels(counts: list[int]) -> torch.Tensor:
    return torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))


class CovarianceSimulator(ABC):
    """
    Base class of the simulators of labelled SPD datasets.

    Parameters
    ----------
    config : dataclass, optional
        Configuration (``config_class``); a default one when None.
    **params
        Fields of the configuration to set (on top of ``config`` when given). ``dtype`` may be
        given by name ("float32").

    The draws are computed in float64; ``sample`` casts the matrices to ``dtype`` at the end
    (float64 by default).

    Examples
    --------
    ::

        simulator = WishartSimulator(n_features=8, n_classes=2, n_per_class=50, df=40)
        result = simulator.sample(seed=1)  # result.data (100, 8, 8), result.labels (100,)
        simulator.validate(result)
    """

    config_class: ClassVar[type]

    def __init__(self, config=None, **params):
        config = self.config_class() if config is None else config
        config = dataclasses.replace(config, **params)
        self.config = dataclasses.replace(config, dtype=_as_dtype(config.dtype))
        self.check()

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the sampled matrices."""
        return self.config.dtype

    @abstractmethod
    def check(self) -> None:
        """Raise ``ValueError`` for an invalid configuration (called by the constructor)."""

    def sample(self, seed: int | None = None):
        """
        Draw a dataset.

        Parameters
        ----------
        seed : int, optional
            Seed of the draws; ``config.seed`` when None.

        Returns
        -------
        result
            :class:`SimulationResult` (i.i.d. simulators) or :class:`~.series.SeriesData`
            (:class:`SeriesSimulator`): ``data``, ``labels``, ``mask``, ``info``.
        """
        config = self.config if seed is None else dataclasses.replace(self.config, seed=seed)
        return self._cast(self._sample(config))

    @abstractmethod
    def _sample(self, config):
        """Draw a dataset from a configuration (``sample`` with the seed applied)."""

    def _cast(self, result):
        """Matrices of a float64 result cast to ``dtype`` (no copy for float64)."""
        result.data = result.data.to(self.dtype)
        return result

    def config_dict(self) -> dict:
        """JSON-serialisable parameters: the simulator name and the configuration fields (``dtype``
        by name). ``type(simulator)(**params)`` rebuilds the simulator, without the ``simulator``
        key."""
        return {"simulator": type(self).__name__, **dataclasses.asdict(self.config),
                "dtype": str(self.dtype).removeprefix("torch.")}

    def validate(self, result) -> dict:
        """
        Diagnostics of a drawn dataset.

        Returns
        -------
        dict
            ``min_eigval`` (smallest eigenvalue, SPD check), ``kappa`` (5, 50 and 95 %
            quantiles of the condition number) and ``counts`` (samples per class).
        """
        eigvals = torch.linalg.eigvalsh(result.data.reshape(-1, *result.data.shape[-2:]))
        kappa = eigvals[:, -1] / eigvals[:, 0]
        return {
            "min_eigval": eigvals.min().item(),
            "kappa": torch.quantile(kappa, torch.tensor([0.05, 0.5, 0.95], dtype=kappa.dtype)).tolist(),
            "counts": torch.bincount(result.labels.long()).tolist(),
        }


# ---------------------------------------------------------------------------
# Wishart: i.i.d. covariances around class centres
# ---------------------------------------------------------------------------


@dataclass
class WishartConfig:
    """Parameters of :class:`WishartSimulator`."""

    n_features: int = 3
    n_classes: int = 3
    n_per_class: int | list[int] = 100
    """Samples per class, one value or one per class."""
    class_centres: str = "spectral"
    """"spectral" (:func:`~.series.spectral_centres`) or "perturbed"
    (:func:`~.series.perturbed_centres`)."""
    centre_options: dict = field(default_factory=dict)
    """Keyword arguments of the centre function (besides ``n_features`` and ``n_classes``); the
    ``seed`` of :func:`~.series.perturbed_centres` defaults to ``seed``."""
    distribution: str = "wishart"
    """"wishart", "inverse_wishart" (both of arithmetic mean the class centre,
    :func:`~.series.sample_wishart`) or "isospectral" (:func:`~.series.sample_isospectral`,
    ``df`` not used)."""
    df: int | list[int] = 300
    """Degrees of freedom, one value or one per class."""
    isospectral_blocks: list[int] | None = None
    """"isospectral" only: sizes of the diagonal blocks of the random rotation (summing to p)."""
    dtype: torch.dtype = torch.float64
    """Dtype of the sampled matrices (drawn in float64, cast at the end)."""
    seed: int = 0


class WishartSimulator(CovarianceSimulator):
    """
    I.i.d. SPD matrices drawn around class centres.

    The centre ``G_c`` of class ``c`` comes from eigenvalue profiles (``"spectral"``,
    ``G_c = diag(lambda_c)``) or from a perturbation of a shared random SPD matrix
    (``"perturbed"``). Samples of class ``c`` are Wishart or inverse Wishart draws of
    arithmetic mean ``G_c`` with ``df_c`` degrees of freedom, or isospectral draws
    ``Q G_c Q^T`` with a Haar rotation ``Q`` per sample.

    For an integer ``n_per_class``, the draws are those of the former
    ``generate_series(SeriesConfig(n_steps=1, class_centres=...))`` with the same seed,
    bit for bit.

    ``info``: ``centres`` (n_classes, p, p) and ``n_over_p`` (``df / p``, a list for per-class
    ``df``; None for isospectral draws).
    """

    config_class = WishartConfig

    def check(self) -> None:
        config = self.config
        choices = {"class_centres": tuple(_CENTRES),
                   "distribution": ("wishart", "inverse_wishart", "isospectral")}
        for name, allowed in choices.items():
            if getattr(config, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(config, name)!r}")
        _per_class(config.n_per_class, config.n_classes, "n_per_class")
        _per_class(config.df, config.n_classes, "df")
        blocks = config.isospectral_blocks
        if blocks is not None and (config.distribution != "isospectral" or sum(blocks) != config.n_features
                                   or min(blocks) < 1):
            raise ValueError("isospectral_blocks: positive block sizes summing to p, with "
                             "distribution='isospectral'")

    def centres(self, seed: int | None = None) -> torch.Tensor:
        """Class centres (n_classes, p, p) float64; ``seed`` only matters for "perturbed"."""
        config = self.config
        options = dict(config.centre_options)
        if config.class_centres == "perturbed":
            options.setdefault("seed", config.seed if seed is None else seed)
        return _CENTRES[config.class_centres](config.n_features, config.n_classes, **options)

    def _sample(self, config: WishartConfig) -> SimulationResult:
        p = config.n_features
        counts = _per_class(config.n_per_class, config.n_classes, "n_per_class")
        dfs = _per_class(config.df, config.n_classes, "df")
        generator = torch.Generator().manual_seed(config.seed)
        centres = self.centres(config.seed)
        data = []
        for i, (count, df) in enumerate(zip(counts, dfs, strict=True)):
            centre = centres[i:i + 1]  # (1, p, p): the shapes of the former series path, bit for bit
            if config.distribution == "isospectral":
                samples = sample_isospectral(centre, count, generator, config.isospectral_blocks)
            else:
                samples = sample_wishart(centre, df, count, generator,
                                         inverse=config.distribution == "inverse_wishart")
            data.append(samples[:, 0])
        n_over_p = None
        if config.distribution != "isospectral":
            n_over_p = [df / p for df in config.df] if isinstance(config.df, list | tuple) else config.df / p
        return SimulationResult(torch.cat(data), _labels(counts),
                                info={"centres": centres, "n_over_p": n_over_p})

    def validate(self, result: SimulationResult, quantile: float = 0.95) -> dict:
        """
        :func:`~.series.validate_series` diagnostics, the trajectory being the affine-invariant
        mean of the class centres (``class_radius``: largest distance of a centre to that mean,
        ``dispersion_q``: per-class quantile of the distances of the samples to their centre).
        """
        centres = result.info["centres"]
        mean = affine_invariant_mean(centres, n_iterations=50)
        series = SeriesData(result.data[:, None].to(centres.dtype), result.labels, mean[None], centres[:, None],
                            {"n_over_p": result.info["n_over_p"]})
        return validate_series(series, quantile)


# ---------------------------------------------------------------------------
# Series: thin class over SeriesConfig / generate_series / validate_series
# ---------------------------------------------------------------------------


class SeriesSimulator(CovarianceSimulator):
    """
    Covariance series: :func:`~.series.generate_series` with a :class:`~.series.SeriesConfig`.

    ``sample`` returns the :class:`~.series.SeriesData` of
    ``generate_series(config, n_series_per_class)`` and ``validate`` is
    :func:`~.series.validate_series`; the functional API is unchanged.

    Parameters
    ----------
    config : SeriesConfig, optional
    n_series_per_class : int
        Series per class (in total ``n_series_per_class * n_classes`` for a continuous target).
    dtype : torch.dtype or str
        Dtype of ``data``, ``trajectory`` and ``centres`` (generated in float64, cast at the end).
    **params
        Fields of :class:`~.series.SeriesConfig` to set.
    """

    config_class = SeriesConfig

    def __init__(self, config: SeriesConfig | None = None, n_series_per_class: int = 100,
                 dtype: torch.dtype | str = torch.float64, **params):
        self.n_series_per_class = n_series_per_class
        self._dtype = _as_dtype(dtype)  # not a SeriesConfig field: SeriesConfig is unchanged
        config = SeriesConfig() if config is None else config
        self.config = dataclasses.replace(config, **params)
        self.check()

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def _cast(self, result: SeriesData) -> SeriesData:
        for name in ("data", "trajectory", "centres"):
            setattr(result, name, getattr(result, name).to(self.dtype))
        return result

    def check(self) -> None:
        _check_config(self.config)

    def _sample(self, config: SeriesConfig) -> SeriesData:
        return generate_series(config, self.n_series_per_class)

    def config_dict(self) -> dict:
        return {**super().config_dict(), "n_series_per_class": self.n_series_per_class}

    def validate(self, result: SeriesData, quantile: float = 0.95) -> dict:
        """:func:`~.series.validate_series`."""
        return validate_series(result, quantile)


# ---------------------------------------------------------------------------
# Anisotropic: shared anisotropic nuisance, class signal in quiet directions
# ---------------------------------------------------------------------------


@dataclass
class AnisotropicConfig:
    """Parameters of :class:`AnisotropicSimulator`."""

    n_features: int = 4
    n_classes: int = 3
    n_per_class: int | list[int] = 100
    """Samples per class, one value or one per class."""
    conditioning: float = 100.0
    """Condition number of the random centre M."""
    noise_std: float = 0.1
    """Std of the nuisance in the quiet directions."""
    anisotropy: float = 10.0
    """Ratio of the nuisance std in the loud directions to ``noise_std``."""
    n_loud: int = 2
    """Number of loud directions."""
    separation: float = 0.3
    """Tangent offset of each class along its own quiet direction."""
    rotated: bool = True
    """Random rotation Q of the tangent coordinates (else Q = I: loud directions on the axes)."""
    geometry: str = "ai"
    """"ai" (X = M^1/2 expm(S) M^1/2) or "logeuc" (X = expm(logm M + S))."""
    center_classes: bool = False
    """Subtract the mean of the class offsets (unweighted over the classes), so that the class
    signals are centred on M."""
    dtype: torch.dtype = torch.float64
    """Dtype of the sampled matrices (drawn in float64, cast at the end)."""
    seed: int = 0


def anisotropic_from_draws(
    config: AnisotropicConfig,
    noise: torch.Tensor,
    labels: torch.Tensor,
    rotation: torch.Tensor,
    centre: torch.Tensor,
) -> torch.Tensor:
    """
    SPD matrices of the anisotropic model from given draws (deterministic).

    With ``d = p(p+1)/2``, the tangent coordinates of a sample of class ``k`` are
    ``u = Q (separation e_{n_loud + k} - c + s * z)``, ``s`` = ``noise_std * anisotropy`` on the
    ``n_loud`` first directions and ``noise_std`` on the others, ``c`` the mean class offset
    (``center_classes``) or 0. With ``S`` the symmetric matrix of orthonormal coordinates ``u``
    (diagonal, sqrt(2) times the off-diagonal entries), ``X = M^1/2 expm(S) M^1/2`` ("ai") or
    ``X = expm(logm M + S)`` ("logeuc").

    Parameters
    ----------
    config : AnisotropicConfig
    noise : torch.Tensor of shape (n, d)
        Standard Gaussian draws ``z``.
    labels : torch.Tensor of shape (n,)
        Class indices.
    rotation : torch.Tensor of shape (d, d)
        Orthogonal matrix ``Q``.
    centre : torch.Tensor of shape (p, p)
        SPD centre ``M``.

    Returns
    -------
    torch.Tensor of shape (n, p, p)
    """
    p, d = config.n_features, noise.shape[-1]
    std = torch.full((d,), config.noise_std, dtype=noise.dtype)
    std[:config.n_loud] *= config.anisotropy
    offsets = torch.zeros(config.n_classes, d, dtype=noise.dtype)
    offsets[torch.arange(config.n_classes), config.n_loud + torch.arange(config.n_classes)] = config.separation
    if config.center_classes:
        offsets = offsets - offsets.mean(dim=0)
    coords = (std * noise + offsets[labels]) @ rotation.mT
    tangent = sym_coordinates_to_matrix(coords, p)
    if config.geometry == "ai":
        centre_sqrtm = sqrtm_SPD(centre)[0]
        data = centre_sqrtm @ expm_symmetric(tangent)[0] @ centre_sqrtm
    else:
        data = expm_symmetric(logm_SPD(centre)[0] + tangent)[0]
    return (data + data.mT) / 2


class AnisotropicSimulator(CovarianceSimulator):
    """
    I.i.d. SPD matrices with a nuisance shared by all classes, strong in a few tangent
    directions, and the class signal in the quiet ones (see :func:`anisotropic_from_draws`).

    Draws, in this order, from a torch generator seeded with ``seed``: the centre
    ``M = random_SPD(p, conditioning)``, the rotation ``Q`` (Haar on O(d), if ``rotated``)
    and the noise ``z`` (n, d): a different ``n_per_class`` keeps ``M`` and ``Q``.

    ``info``: ``centre`` (p, p), ``rotation`` (d, d).
    """

    config_class = AnisotropicConfig

    def check(self) -> None:
        config = self.config
        d = config.n_features * (config.n_features + 1) // 2
        if config.n_loud + config.n_classes > d:
            raise ValueError(f"n_loud + n_classes = {config.n_loud + config.n_classes} > d = p(p+1)/2 = {d}")
        if config.geometry not in ("ai", "logeuc"):
            raise ValueError(f"geometry must be 'ai' or 'logeuc', got {config.geometry!r}")
        _per_class(config.n_per_class, config.n_classes, "n_per_class")

    def _sample(self, config: AnisotropicConfig) -> SimulationResult:
        p = config.n_features
        d = p * (p + 1) // 2
        generator = torch.Generator().manual_seed(config.seed)
        centre = random_SPD(p, cond=config.conditioning, dtype=torch.float64, generator=generator)
        if config.rotated:  # Haar: signs of the diagonal of r moved to q
            q, r = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64, generator=generator))
            rotation = q * torch.sign(r.diagonal())
        else:
            rotation = torch.eye(d, dtype=torch.float64)
        labels = _labels(_per_class(config.n_per_class, config.n_classes, "n_per_class"))
        noise = torch.randn(len(labels), d, dtype=torch.float64, generator=generator)
        data = anisotropic_from_draws(config, noise, labels, rotation, centre)
        return SimulationResult(data, labels, info={"centre": centre, "rotation": rotation})
