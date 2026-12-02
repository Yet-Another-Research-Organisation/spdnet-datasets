"""
Former i.i.d. generators of SPD classification datasets, now thin wrappers of the series generator.

The three classes below are deprecated: each builds a :class:`~spdnet_datasets.synthetic.series.SeriesConfig`
with ``n_steps=1`` and calls :func:`~spdnet_datasets.synthetic.series.generate_series`, so that all
synthetic data share one sampling code path. They keep their signatures, the ``info`` dictionaries
and the distribution of their outputs, but not the exact draws (numpy / scipy random streams before,
torch now):

- ``ScaleMatrixGeneratorDiagonal``: ``class_centres="spectral"``, ``distribution="isospectral"``;
- ``ScaleMatrixGeneratorBlock``: the same with ``isospectral_blocks=[p // 2, p - p // 2]``, then a
  fixed random rotation of the whole dataset;
- ``WishartGenerator``: ``class_centres="perturbed"``, Wishart or inverse Wishart draws rescaled to
  the scale parametrisation of ``scipy.stats.wishart`` / ``invwishart``.

``generate_eigenvalues`` now lives in :mod:`spdnet_datasets.synthetic.series`; ``shuffle_data`` is
unchanged.
"""

import warnings
from typing import Literal

import numpy as np
import torch

from .series import (
    SeriesConfig,
    generate_eigenvalues,
    generate_series,
    perturbed_centres,
    sample_wishart,
)


def shuffle_data(
    data: np.ndarray,
    labels: np.ndarray,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle data and labels together, preserving correspondence."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(data))
    return data[perm], labels[perm]


def _deprecated(name: str, replacement: str, note: str = "", stacklevel: int = 3) -> None:
    warnings.warn(
        f"{name} is deprecated; use generate_series(SeriesConfig(n_steps=1, {replacement}, ...)) "
        f"of spdnet_datasets.synthetic{note} (same distribution, different random draws)",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _draw_seed(rng: np.random.Generator) -> int:
    """Seed of one call, drawn from the generator of the instance (new draws at every call)."""
    return int(rng.integers(2**31))


def _labels(n_classes: int, n_per_class: int) -> np.ndarray:
    return np.repeat(np.arange(n_classes), n_per_class)


class _SpectralGenerator:
    """Isospectral samples around the diagonal centres of eigenvalue profiles."""

    _name = ""
    _info_name = ""
    _replacement = 'class_centres="spectral", distribution="isospectral"'

    def __init__(
        self,
        matrix_size: int = 16,
        n_classes: int = 3,
        seed: int | None = None,
        _stacklevel: int = 3,
    ):
        _deprecated(self._name, self._replacement, stacklevel=_stacklevel)
        self.matrix_size = matrix_size
        self.n_classes = n_classes
        self.rng = np.random.default_rng(seed)

    def _blocks(self) -> list[int] | None:
        return None

    def _rotate(self, data: np.ndarray) -> np.ndarray:
        return data

    def _extra_info(self) -> dict:
        return {}

    def generate_data(
        self,
        n_samples_per_class: int,
        max_value: float,
        conditioning: float,
        mode: Literal["constant", "linspace", "geomspace"] = "geomspace",
        n_discriminant: int = 2,
        discriminant_position: Literal["large", "small", "mixed"] = "large",
        class_separation_ratio: float = 0.01,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Samples of every class ``c``, of spectrum ``lambda_c`` (:func:`~spdnet_datasets.synthetic.series.generate_eigenvalues`).

        Returns:
            data: (n_samples, matrix_size, matrix_size)
            labels: (n_samples,)
            info: dict with generation parameters
        """
        options = {"max_value": max_value, "conditioning": conditioning, "mode": mode,
                   "n_discriminant": n_discriminant, "discriminant_position": discriminant_position,
                   "class_separation_ratio": class_separation_ratio}
        config = SeriesConfig(n_features=self.matrix_size, n_classes=self.n_classes, n_steps=1,
                              class_centres="spectral", centre_options=options,
                              distribution="isospectral", isospectral_blocks=self._blocks(),
                              seed=_draw_seed(self.rng))
        data = self._rotate(generate_series(config, n_samples_per_class).data[:, 0].numpy())
        eigenvalues_per_class = [
            generate_eigenvalues(self.matrix_size, max_value, conditioning, mode, n_discriminant,
                                 discriminant_position, class_idx=c,
                                 class_separation_ratio=class_separation_ratio)
            for c in range(self.n_classes)
        ]
        info = {
            "generator": self._info_name,
            "matrix_size": self.matrix_size,
            **self._extra_info(),
            "n_classes": self.n_classes,
            "n_samples_per_class": n_samples_per_class,
            **options,
            "eigenvalues_per_class": eigenvalues_per_class,
        }
        return data, _labels(self.n_classes, n_samples_per_class), info


class ScaleMatrixGeneratorDiagonal(_SpectralGenerator):
    """
    Deprecated: SPD matrices ``Q diag(lambda_c) Q^T`` with a Haar rotation ``Q`` per sample.

    Each sample of class ``c`` has the spectrum ``lambda_c`` exactly; the classes differ only
    through their eigenvalues. Same distribution as ``generate_series(SeriesConfig(n_steps=1,
    class_centres="spectral", distribution="isospectral", ...))``.
    """

    _name = "ScaleMatrixGeneratorDiagonal"
    _info_name = "diagonal"


class ScaleMatrixGeneratorBlock(_SpectralGenerator):
    """
    Deprecated: SPD matrices ``R diag(Q_1 L_1 Q_1^T, Q_2 L_2 Q_2^T) R^T``.

    ``L_1`` holds the ``p // 2`` largest eigenvalues of the class profile and ``L_2`` the others;
    ``Q_1, Q_2`` are Haar rotations drawn per sample and ``R`` a Haar rotation drawn once, in the
    constructor. Same distribution as ``generate_series(SeriesConfig(n_steps=1,
    class_centres="spectral", distribution="isospectral", isospectral_blocks=[p // 2, p - p // 2],
    ...))`` followed by the congruence by ``R``.
    """

    _name = "ScaleMatrixGeneratorBlock"
    _info_name = "block"
    _replacement = ('class_centres="spectral", distribution="isospectral", '
                    "isospectral_blocks=[p // 2, p - p // 2]")

    def __init__(
        self,
        matrix_size: int = 16,
        n_classes: int = 3,
        seed: int | None = None,
    ):
        super().__init__(matrix_size, n_classes, seed, _stacklevel=4)
        self.block_size = matrix_size // 2
        generator = torch.Generator().manual_seed(_draw_seed(self.rng))
        z = torch.randn(matrix_size, matrix_size, dtype=torch.float64, generator=generator)
        q, r = torch.linalg.qr(z)  # Haar rotation
        self._global_ortho = (q * torch.sign(r.diagonal())).numpy()

    def _blocks(self) -> list[int]:
        return [self.block_size, self.matrix_size - self.block_size]

    def _rotate(self, data: np.ndarray) -> np.ndarray:
        rotated = self._global_ortho @ data @ self._global_ortho.T
        return (rotated + np.swapaxes(rotated, -1, -2)) / 2

    def _extra_info(self) -> dict:
        return {"block_size": self.block_size}


class WishartGenerator:
    """
    Deprecated: Wishart or inverse Wishart samples around perturbed random scale matrices.

    The scale matrix ``S_c`` of class ``c`` is :func:`~spdnet_datasets.synthetic.series.perturbed_centres`
    (bit for bit the former one). ``discriminant_position="small"``: ``W^{-1}(S_c, df)``, of mean
    ``S_c / (df - p - 1)``; otherwise ``W(S_c, df)``, of mean ``df S_c`` (scipy parametrisation).
    Same distribution as ``generate_series(SeriesConfig(n_steps=1, class_centres="perturbed",
    ...))`` times ``df`` (Wishart) or ``1 / (df - p - 1)`` (inverse Wishart): the series generator
    draws samples whose mean is the centre.
    """

    def __init__(
        self,
        matrix_size: int = 32,
        n_classes: int = 3,
        seed: int = 42,
    ):
        _deprecated("WishartGenerator", 'class_centres="perturbed"',
                    note=", whose samples have mean S: multiply them by df (Wishart) or divide them "
                         "by df - p - 1 (inverse Wishart) to get the former scale, or use "
                         'sample_wishart(..., parametrisation="scale")')
        self.matrix_size = matrix_size
        self.n_classes = n_classes
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def _generate_scales(
        self,
        conditioning: float,
        perturbation_strength: float = 0.25,
    ) -> np.ndarray:
        """
        Per-class scale matrices: :func:`~spdnet_datasets.synthetic.series.perturbed_centres`.

        As before, the global torch seed is left at ``seed + n_classes - 1 + 1000``.

        Returns:
            Array of shape (n_classes, matrix_size, matrix_size).
        """
        scales = perturbed_centres(self.matrix_size, self.n_classes, conditioning,
                                   perturbation_strength, seed=self.seed).numpy()
        torch.manual_seed(self.seed + self.n_classes - 1 + 1000)
        return scales

    def generate_data(
        self,
        n_samples_per_class: int,
        conditioning: float,
        df: int,
        discriminant_position: str,
        perturbation_strength: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Generate Wishart or Inverse-Wishart distributed data.

        Args:
            n_samples_per_class: Number of samples per class.
            conditioning: Condition number for random SPD scale matrices.
            df: Degrees of freedom (an integer > matrix_size - 1).
            discriminant_position: 'small' for Inverse-Wishart, Wishart otherwise.
            perturbation_strength: Strength of inter-class perturbations.

        Returns:
            data, labels, info
        """
        p = self.matrix_size
        assert df > p - 1, f"df ({df}) must be > matrix_size - 1 ({p - 1})"
        inverse = discriminant_position == "small"
        self._generate_scales(conditioning, perturbation_strength)  # global torch seed, as before
        seed = _draw_seed(self.rng)
        if not inverse or df > p + 1:  # series generator (mean = centre), rescaled to scipy's scale
            options = {"conditioning": conditioning, "perturbation_strength": perturbation_strength,
                       "seed": self.seed}
            config = SeriesConfig(n_features=p, n_classes=self.n_classes, n_steps=1, df=df,
                                  class_centres="perturbed", centre_options=options,
                                  distribution="inverse_wishart" if inverse else "wishart", seed=seed)
            data = generate_series(config, n_samples_per_class).data[:, 0]
            data = data / (df - p - 1) if inverse else data * df
        else:  # inverse Wishart with df in {p, p + 1} has no mean: scale parametrisation
            scales = perturbed_centres(p, self.n_classes, conditioning, perturbation_strength, seed=self.seed)
            generator = torch.Generator().manual_seed(seed)
            data = torch.cat([sample_wishart(scale, df, n_samples_per_class, generator, inverse=True,
                                             parametrisation="scale") for scale in scales])
        data = data.numpy()

        # Eigenvalue statistics (sample first 30 matrices)
        eigvals_sample = np.array(
            [np.linalg.eigvalsh(m) for m in data[:30]]
        )

        info = {
            "generator": "wishart" if discriminant_position == "large" else "invwishart",
            "matrix_size": p,
            "n_classes": self.n_classes,
            "n_samples_per_class": n_samples_per_class,
            "df": df,
            "conditioning": conditioning,
            "perturbation_strength": perturbation_strength,
            "discriminant_position": discriminant_position,
            "eigenvalue_mean": float(eigvals_sample.mean()),
            "eigenvalue_std": float(eigvals_sample.std()),
            "eigenvalue_min": float(eigvals_sample.min()),
            "eigenvalue_max": float(eigvals_sample.max()),
        }
        return data, _labels(self.n_classes, n_samples_per_class), info
