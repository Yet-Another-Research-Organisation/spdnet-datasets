"""Tests for the i.i.d. synthetic generators (spdnet_datasets.synthetic.data_generator)."""

import numpy as np
import pytest
import torch

pytest.importorskip("yetanotherspdnet")

from spdnet_datasets.synthetic.data_generator import (  # noqa: E402
    WishartGenerator,
    generate_eigenvalues,
)

# Scalars of WishartGenerator._generate_scales, frozen before the i.i.d. generators were merged
# into the series generator: external code builds its class centres with this method. Compared
# with rtol 1e-10 (eigh differs in the last bits from one LAPACK build to another).
SCALES_SNAPSHOT = {
    (8, 3, 42, 100.0, 0.25): (float.fromhex("0x1.8b9b6ab445309p+7"), float.fromhex("0x1.f18f4356ae9fap-2")),
    (64, 3, 123, 100.0, 0.25): (float.fromhex("0x1.38cd3693a0a59p+10"), float.fromhex("0x1.45159f1caf3b7p-6")),
    (4, 5, 0, 10.0, 0.1): (float.fromhex("0x1.db83961f3a947p+4"), float.fromhex("-0x1.bfc57f97a1b39p-8")),
}


@pytest.mark.parametrize("args", list(SCALES_SNAPSHOT))
def test_wishart_scales_match_snapshot(args):
    p, n_classes, seed, conditioning, strength = args
    with pytest.deprecated_call():
        scales = WishartGenerator(p, n_classes, seed=seed)._generate_scales(conditioning, strength)
    assert scales.shape == (n_classes, p, p) and scales.dtype == np.float64
    observed = [scales.sum(), scales[-1, 0, -1]]
    assert observed == pytest.approx(list(SCALES_SNAPSHOT[args]), rel=1e-10, abs=1e-12)
    # the global torch seed is left as before (code that initialises a model afterwards relies on it)
    assert torch.initial_seed() == seed + n_classes - 1 + 1000


@pytest.mark.parametrize("position, scaled", [("large", [0, 1]), ("small", [2, 3]), ("mixed", [0, 3])])
def test_generate_eigenvalues(position, scaled):
    eigenvalues = generate_eigenvalues(4, 100.0, 100.0, "geomspace", 2, position, class_idx=2,
                                       class_separation_ratio=0.1)
    expected = np.geomspace(100.0, 1.0, 4)
    expected[scaled] *= 1.1**2
    np.testing.assert_allclose(eigenvalues, expected, rtol=1e-14)
    np.testing.assert_allclose(generate_eigenvalues(4, 10.0, 5.0, "constant", 1),
                               [10.0, 2.0, 2.0, 2.0], rtol=1e-14)
    np.testing.assert_allclose(generate_eigenvalues(3, 4.0, 4.0, "linspace"), [4.0, 2.5, 1.0], rtol=1e-14)


# --- the i.i.d. generators are thin wrappers of generate_series (same distributions) ---

from scipy.stats import ortho_group  # noqa: E402

from spdnet_datasets.synthetic import data_generator  # noqa: E402
from spdnet_datasets.synthetic.series import (  # noqa: E402
    SeriesConfig,
    generate_series,
    perturbed_centres,
    sample_isospectral,
    sample_wishart,
    spectral_centres,
    validate_series,
)

SPECTRAL = {"max_value": 10.0, "conditioning": 20.0, "mode": "geomspace", "n_discriminant": 2,
            "discriminant_position": "mixed", "class_separation_ratio": 0.5}
DIAGONAL_INFO = ["generator", "matrix_size", "n_classes", "n_samples_per_class", "max_value", "conditioning",
                 "mode", "n_discriminant", "discriminant_position", "class_separation_ratio",
                 "eigenvalues_per_class"]
WISHART_INFO = ["generator", "matrix_size", "n_classes", "n_samples_per_class", "df", "conditioning",
                "perturbation_strength", "discriminant_position", "eigenvalue_mean", "eigenvalue_std",
                "eigenvalue_min", "eigenvalue_max"]


def _assert_mean(samples, expected, n_se=5.0):
    """Monte Carlo mean within ``n_se`` standard errors (entrywise)."""
    se = samples.std(axis=0) / np.sqrt(len(samples))
    assert np.all(np.abs(samples.mean(axis=0) - expected) <= n_se * se + 1e-12)


def test_wrappers_warn_and_helpers_do_not():
    import warnings

    for cls in (data_generator.ScaleMatrixGeneratorDiagonal, data_generator.ScaleMatrixGeneratorBlock,
                data_generator.WishartGenerator):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cls(4, 2, seed=0)
        assert len(caught) == 1 and caught[0].category is DeprecationWarning
        assert "generate_series" in str(caught[0].message)
        assert caught[0].filename == __file__  # points at the caller
    with pytest.deprecated_call(match="multiply them by df"):
        data_generator.WishartGenerator(4, 2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data_generator.shuffle_data(np.zeros((3, 2, 2)), np.arange(3), seed=0)
        generate_eigenvalues(4, 1.0, 2.0)


def test_perturbed_centres_are_the_former_scales():
    with pytest.deprecated_call():
        scales = WishartGenerator(8, 3, seed=42)._generate_scales(100.0, 0.25)
    assert torch.equal(torch.from_numpy(scales), perturbed_centres(8, 3, 100.0, 0.25, seed=42))
    assert data_generator.generate_eigenvalues is generate_eigenvalues


def test_diagonal_wrapper_matches_the_former_distribution():
    p, n = 4, 4000
    with pytest.deprecated_call():
        generator = data_generator.ScaleMatrixGeneratorDiagonal(p, 3, seed=1)
    data, labels, info = generator.generate_data(n, **SPECTRAL)
    assert data.shape == (3 * n, p, p) and data.dtype == np.float64 and labels.dtype == np.int64
    assert list(info) == DIAGONAL_INFO and info["generator"] == "diagonal"
    assert np.array_equal(labels, np.repeat(np.arange(3), n))
    rng = np.random.default_rng(0)
    for c in range(3):
        eigenvalues = info["eigenvalues_per_class"][c]
        np.testing.assert_array_equal(eigenvalues, generate_eigenvalues(p, class_idx=c, **SPECTRAL))
        samples = data[labels == c]
        # every sample has the class spectrum exactly
        np.testing.assert_allclose(np.linalg.eigvalsh(samples), np.tile(np.sort(eigenvalues), (n, 1)), rtol=1e-10)
        # former construction (scipy Haar rotations): same first and second moments
        q = ortho_group.rvs(p, size=n, random_state=rng)
        former = q @ np.diag(eigenvalues) @ q.transpose(0, 2, 1)
        _assert_mean(samples, eigenvalues.mean() * np.eye(p))
        _assert_mean(former, eigenvalues.mean() * np.eye(p))
        np.testing.assert_allclose((samples**2).mean(axis=0), (former**2).mean(axis=0), rtol=0.1)
    # a second call draws new samples (as before, from the generator of the instance)
    assert not np.array_equal(generator.generate_data(2, **SPECTRAL)[0], generator.generate_data(2, **SPECTRAL)[0])


def test_block_wrapper_structure():
    p, n = 6, 3000
    with pytest.deprecated_call():
        generator = data_generator.ScaleMatrixGeneratorBlock(p, 2, seed=0)
    data, labels, info = generator.generate_data(n, **SPECTRAL)
    assert list(info) == ["generator", "matrix_size", "block_size", *DIAGONAL_INFO[2:]]
    rotation = generator._global_ortho
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(p), atol=1e-12)
    inner = rotation.T @ data @ rotation  # diag(Q_1 L_1 Q_1^T, Q_2 L_2 Q_2^T)
    np.testing.assert_allclose(inner[:, :3, 3:], 0, atol=1e-10)
    for c in range(2):
        eigenvalues = info["eigenvalues_per_class"][c]
        block = inner[labels == c]
        np.testing.assert_allclose(np.linalg.eigvalsh(block[:, :3, :3]), np.tile(np.sort(eigenvalues[:3]), (n, 1)),
                                   rtol=1e-9)
        np.testing.assert_allclose(np.linalg.eigvalsh(block[:, 3:, 3:]), np.tile(np.sort(eigenvalues[3:]), (n, 1)),
                                   rtol=1e-9)
        expected = np.diag(np.r_[np.full(3, eigenvalues[:3].mean()), np.full(3, eigenvalues[3:].mean())])
        _assert_mean(block, expected)


@pytest.mark.parametrize("position, df", [("large", 12), ("small", 14), ("small", 6), ("small", 7)])
def test_wishart_wrapper_matches_scipy(position, df):
    """Mean df S (Wishart) or S / (df - p - 1) (inverse); df = p, p + 1 (no mean): E[log det]."""
    from scipy.special import digamma
    from scipy.stats import invwishart, wishart

    p, n = 6, 6000
    with pytest.deprecated_call():
        generator = WishartGenerator(p, 2, seed=3)
    data, labels, info = generator.generate_data(n, 50.0, df, position, perturbation_strength=0.5)
    assert list(info) == WISHART_INFO and data.shape == (2 * n, p, p)
    assert info["generator"] == ("wishart" if position == "large" else "invwishart")
    assert np.all(np.linalg.eigvalsh(data) > 0)
    scales = perturbed_centres(p, 2, 50.0, 0.5, seed=3).numpy()
    rng = np.random.default_rng(0)
    for c in range(2):
        samples = data[labels == c]
        law = (wishart if position == "large" else invwishart)(df=df, scale=scales[c])
        former = law.rvs(size=n, random_state=rng)
        if position == "large":
            _assert_mean(samples, df * scales[c])
            variance = df * (scales[c] ** 2 + np.outer(np.diag(scales[c]), np.diag(scales[c])))
            np.testing.assert_allclose(samples.var(axis=0), variance, rtol=0.15)
        elif df > p + 1:
            _assert_mean(samples, scales[c] / (df - p - 1))
        # E[log det Sigma] = +-(sum_i psi((df - i + 1) / 2) + p log 2) + log det S, both draws
        bias = digamma((df - np.arange(1, p + 1) + 1) / 2).sum() + p * np.log(2)
        expected = np.linalg.slogdet(scales[c])[1] + (bias if position == "large" else -bias)
        for draws in (samples, former):
            log_det = np.linalg.slogdet(draws)[1]
            assert abs(log_det.mean() - expected) < 5 * log_det.std() / np.sqrt(n)


def test_sample_wishart_scale_parametrisation_rescales_the_same_draws():
    centre = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    for inverse, factor in ((False, 7.0), (True, 1 / (7 - 2 - 1))):
        mean = sample_wishart(centre, 7, 5, torch.Generator().manual_seed(0), inverse=inverse)
        scale = sample_wishart(centre, 7, 5, torch.Generator().manual_seed(0), inverse=inverse,
                               parametrisation="scale")
        torch.testing.assert_close(scale, mean * factor, rtol=1e-12, atol=0)


@pytest.mark.parametrize("blocks", [None, [1, 2]])
def test_sample_isospectral_keeps_the_spectrum(blocks):
    centre = torch.diag(torch.tensor([3.0, 2.0, 0.5], dtype=torch.float64))
    samples = sample_isospectral(centre, 500, torch.Generator().manual_seed(0), blocks)
    assert samples.shape == (500, 3, 3) and torch.equal(samples, samples.mT)
    torch.testing.assert_close(torch.linalg.eigvalsh(samples), torch.tensor([[0.5, 2.0, 3.0]]).double().expand(500, -1))
    if blocks is not None:  # the first coordinate is left alone
        torch.testing.assert_close(samples[:, 0, 0], torch.full((500,), 3.0, dtype=torch.float64))


@pytest.mark.parametrize("centres", ["spectral", "perturbed"])
def test_iid_class_centres_in_generate_series(centres):
    options = SPECTRAL if centres == "spectral" else {"conditioning": 50.0, "perturbation_strength": 0.5}
    config = SeriesConfig(n_features=4, n_steps=1, class_centres=centres, centre_options=options, df=40)
    series = generate_series(config, 50)
    assert series.data.shape == (150, 1, 4, 4) and series.centres.shape == (3, 1, 4, 4)
    expected = (spectral_centres(4, 3, **SPECTRAL) if centres == "spectral"
                else perturbed_centres(4, 3, seed=config.seed, **options))
    assert torch.equal(series.centres[:, 0], expected)
    report = validate_series(series)
    assert report["min_eigval"] > 0 and report["step_distance"] == 0 and report["n_over_p"] == 10
    # the trajectory is the affine-invariant mean of the centres
    from yetanotherspdnet.functions.spd_geometries import affine_invariant as ai

    log = ai.affine_invariant_log(series.trajectory, series.centres[:, 0]).sum(dim=0)
    torch.testing.assert_close(log, torch.zeros_like(log), atol=1e-8, rtol=0)


@pytest.mark.parametrize("options", [
    {"class_centres": "spectral", "n_steps": 2},
    {"class_centres": "spectral", "n_steps": 1, "scenario": "per_position"},
    {"class_centres": "perturbed", "n_steps": 1, "tangent_noise_std": [0.0, 0.1, 0.0]},
    {"class_centres": "eigen", "n_steps": 1},
    {"centre_options": {"conditioning": 10.0}},
    {"distribution": "isospectral", "isospectral_blocks": [1, 1]},
    {"isospectral_blocks": [1, 2]},
    {"distribution": "isospectral", "match_log_det": True},
    {"distribution": "gaussian"},
])
def test_iid_options_are_checked(options):
    with pytest.raises(ValueError):
        generate_series(SeriesConfig(**options), 2)
