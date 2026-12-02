"""Tests of the covariance simulators (spdnet_datasets.synthetic.simulators)."""

import json
import math

import numpy as np
import pytest
import torch

pytest.importorskip("yetanotherspdnet")

from yetanotherspdnet.functions.spd_linalg import (  # noqa: E402
    inv_sqrtm_SPD,
    logm_SPD,
    sym_coordinates_to_matrix,
    sym_matrix_to_coordinates,
)
from yetanotherspdnet.random.spd import random_SPD  # noqa: E402

from spdnet_datasets.synthetic import create_dataloaders  # noqa: E402
from spdnet_datasets.synthetic.series import (  # noqa: E402
    SeriesConfig,
    SeriesData,
    generate_series,
    perturbed_centres,
    spectral_centres,
    validate_series,
)
from spdnet_datasets.synthetic.simulators import (  # noqa: E402
    AnisotropicConfig,
    AnisotropicSimulator,
    CovarianceSimulator,
    SeriesSimulator,
    SimulationResult,
    WishartConfig,
    WishartSimulator,
    anisotropic_from_draws,
)

SPECTRAL = {"max_value": 10.0, "conditioning": 20.0, "n_discriminant": 2, "discriminant_position": "mixed",
            "class_separation_ratio": 0.5}


# --- base class ---


def test_base_class_is_abstract_and_configs_are_json():
    with pytest.raises(TypeError):
        CovarianceSimulator()
    simulators = [WishartSimulator(df=[10, 20, 30]), SeriesSimulator(n_series_per_class=3, n_steps=4),
                  AnisotropicSimulator(n_per_class=[2, 3, 4])]
    for simulator in simulators:
        params = json.loads(json.dumps(simulator.config_dict()))
        assert params["simulator"] == type(simulator).__name__
    assert simulators[1].config_dict()["n_series_per_class"] == 3


def test_config_and_params():
    base = WishartConfig(n_features=5, df=40)
    simulator = WishartSimulator(base, n_classes=2)
    assert simulator.config == WishartConfig(n_features=5, n_classes=2, df=40) and base.n_classes == 3
    assert WishartSimulator(n_features=5).config.n_features == 5


def test_sample_seed_overrides_the_config_seed():
    simulator = WishartSimulator(n_per_class=5, class_centres="perturbed", df=10)
    assert torch.equal(simulator.sample(seed=7).data, WishartSimulator(simulator.config, seed=7).sample().data)
    assert torch.equal(simulator.sample().data, simulator.sample(seed=0).data)
    assert not torch.equal(simulator.sample(seed=1).data, simulator.sample(seed=2).data)


def test_results_feed_the_dataloaders():
    for simulator in (WishartSimulator(n_per_class=10, df=10), AnisotropicSimulator(n_per_class=10)):
        result = simulator.sample()
        assert isinstance(result, SimulationResult) and result.mask is None
        assert result.data.dtype == torch.float64 and result.labels.dtype == torch.int64
        train, val, test, n_classes = create_dataloaders(result.data, result.labels, batch_size=4, seed=0)
        assert n_classes == 3
        x, y = next(iter(train))
        assert x.shape == (4, *result.data.shape[1:]) and x.dtype == torch.float64 and y.dtype == torch.int64
        assert len(train.dataset) + len(val.dataset) + len(test.dataset) == 30


# --- Wishart ---


# Former path, frozen: generate_series(SeriesConfig(n_steps=1, class_centres=...)) before the i.i.d.
# centres moved to WishartSimulator. The simulator was checked bit for bit (torch.equal) against it on
# the same seeds; the snapshot keeps the sum and one entry of the (90, 4, 4) dataset, compared with
# rtol 1e-10 (eigh differs in the last bits from one LAPACK build to another).
FORMER_SERIES_PATH = {
    ("spectral", "wishart", None, 12, 0): ("0x1.eb55a52ce11cfp+10", "-0x1.aa404abf67afdp-3"),
    ("spectral", "wishart", None, (8, 12, 40), 5): ("0x1.c4f6536a276fcp+10", "-0x1.abd55a1a8a208p-4"),
    ("spectral", "inverse_wishart", None, 12, 0): ("0x1.e6b5f44a7087ep+10", "-0x1.34ec9cbf8b840p-5"),
    ("spectral", "inverse_wishart", None, (8, 12, 40), 5): ("0x1.1bf8b3ca92367p+11", "0x1.b372bbe156549p-5"),
    ("spectral", "isospectral", None, 12, 0): ("0x1.0a9a01a71d056p+11", "0x1.d64b110de1dd6p+1"),
    ("spectral", "isospectral", None, (8, 12, 40), 5): ("0x1.0299dcba28223p+11", "0x1.c805fd44eaf31p+1"),
    ("spectral", "isospectral", (2, 2), 12, 0): ("0x1.f29a20e54547bp+10", "0x0.0p+0"),
    ("spectral", "isospectral", (2, 2), (8, 12, 40), 5): ("0x1.fbbf9821aaa46p+10", "0x0.0p+0"),
    ("perturbed", "wishart", None, 12, 0): ("0x1.31f106552a24ep+10", "0x1.cbfa0ca926ce0p-7"),
    ("perturbed", "wishart", None, (8, 12, 40), 5): ("0x1.df6dd5c008df6p+10", "0x1.6f3084f149c60p+0"),
    ("perturbed", "inverse_wishart", None, 12, 0): ("0x1.3ad214c33f480p+10", "-0x1.4cea2b2097089p-2"),
    ("perturbed", "inverse_wishart", None, (8, 12, 40), 5): ("0x1.381fbf433afbcp+11", "0x1.1b3f1f6b3217bp+0"),
    ("perturbed", "isospectral", None, 12, 0): ("0x1.629e6fc93b538p+10", "-0x1.d83edce719188p-1"),
    ("perturbed", "isospectral", None, (8, 12, 40), 5): ("0x1.7a8298c3025b8p+10", "0x1.345683113d0dcp+1"),
    ("perturbed", "isospectral", (2, 2), 12, 0): ("0x1.546f1eb6555ebp+10", "0x1.e5f68fd6556f1p+0"),
    ("perturbed", "isospectral", (2, 2), (8, 12, 40), 5): ("0x1.82e98a33eff9cp+10", "0x1.22dcf3ea772ccp-5"),
}


@pytest.mark.parametrize("key", list(FORMER_SERIES_PATH))
def test_wishart_is_the_former_series_path(key):
    centres, distribution, blocks, df, seed = key
    options = SPECTRAL if centres == "spectral" else {"conditioning": 50.0}
    result = WishartSimulator(n_features=4, n_classes=3, n_per_class=30, class_centres=centres,
                              centre_options=options, distribution=distribution, seed=seed,
                              df=list(df) if isinstance(df, tuple) else df,
                              isospectral_blocks=None if blocks is None else list(blocks)).sample()
    observed = [result.data.sum().item(), result.data[-1, 0, -1].item()]
    expected = [float.fromhex(value) for value in FORMER_SERIES_PATH[key]]
    assert observed == pytest.approx(expected, rel=1e-10, abs=1e-12)
    assert torch.equal(result.labels, torch.arange(3).repeat_interleave(30))
    expected_centres = (spectral_centres(4, 3, **SPECTRAL) if centres == "spectral"
                        else perturbed_centres(4, 3, seed=seed, **options))
    assert torch.equal(result.info["centres"], expected_centres)


def test_wishart_per_class_counts_and_validation():
    simulator = WishartSimulator(n_features=4, n_per_class=[5, 10, 20], df=[10, 20, 40], class_centres="perturbed")
    result = simulator.sample()
    assert result.data.shape == (35, 4, 4)
    assert torch.bincount(result.labels).tolist() == [5, 10, 20]
    report = simulator.validate(result)
    assert report["min_eigval"] > 0 and report["n_over_p"] == [2.5, 5.0, 10.0]
    assert len(report["dispersion_q"]) == 3
    # a smaller df spreads the samples more
    assert report["dispersion_q"][0] > report["dispersion_q"][2]


@pytest.mark.parametrize("params", [
    {"class_centres": "tangent"},
    {"distribution": "gaussian"},
    {"df": [10, 20]},
    {"n_per_class": [1, 2]},
    {"isospectral_blocks": [1, 2]},
    {"distribution": "isospectral", "isospectral_blocks": [1, 1]},
])
def test_wishart_errors(params):
    with pytest.raises(ValueError):
        WishartSimulator(**params)


# --- Series ---


def test_series_simulator_is_generate_series():
    config = SeriesConfig(n_features=3, n_steps=5, df=[20, 30, 40], mask_mode="random", mask_fraction=0.2, seed=3)
    simulator = SeriesSimulator(config, n_series_per_class=8)
    series = simulator.sample()
    former = generate_series(config, 8)
    for name in ("data", "labels", "trajectory", "centres", "mask"):
        assert torch.equal(getattr(series, name), getattr(former, name))
    assert simulator.validate(series) == validate_series(former)
    assert torch.equal(simulator.sample(seed=4).data, generate_series(SeriesConfig(**{**vars(config), "seed": 4}), 8).data)
    with pytest.raises(ValueError):
        SeriesSimulator(class_layout="diagonal")


# --- Anisotropic ---


def _reference(z, labels, rotation, centre, n, n_classes, noise_std, anisotropy, n_loud, separation, geometry,
               center_classes=False):
    """NumPy transcription of the reference formula (same draws, z standard Gaussian)."""
    def sym_fun(s, fun):
        eigvals, eigvecs = np.linalg.eigh(s)
        return (eigvecs * fun(eigvals)[..., None, :]) @ np.swapaxes(eigvecs, -1, -2)

    d = n * (n + 1) // 2
    std = np.full(d, noise_std)
    std[:n_loud] *= anisotropy
    v = z * std
    v[np.arange(len(labels)), n_loud + labels] += separation
    if center_classes:
        v[:, n_loud:n_loud + n_classes] -= separation / n_classes
    v = v @ rotation.T
    s = sym_coordinates_to_matrix(torch.from_numpy(v), n).numpy()
    if geometry == "ai":
        m_half = sym_fun(centre, np.sqrt)
        x = m_half @ sym_fun(s, np.exp) @ m_half
    else:
        x = sym_fun(sym_fun(centre, np.log) + s, np.exp)
    return (x + np.swapaxes(x, -1, -2)) / 2


@pytest.mark.parametrize("geometry", ["ai", "logeuc"])
@pytest.mark.parametrize("rotated, center_classes", [(True, False), (False, False), (True, True)])
def test_anisotropic_matches_the_reference_formula(geometry, rotated, center_classes):
    config = AnisotropicConfig(n_features=4, n_classes=3, n_per_class=[6, 7, 8], conditioning=100.0,
                               noise_std=0.2, anisotropy=5.0, n_loud=3, separation=0.4, rotated=rotated,
                               geometry=geometry, center_classes=center_classes, seed=11)
    result = AnisotropicSimulator(config).sample()
    centre, rotation = result.info["centre"], result.info["rotation"]
    labels = result.labels
    # the draws of sample(), in the documented order
    generator = torch.Generator().manual_seed(11)

    assert torch.equal(random_SPD(4, cond=100.0, dtype=torch.float64, generator=generator), centre)
    if rotated:
        torch.randn(10, 10, dtype=torch.float64, generator=generator)
    z = torch.randn(len(labels), 10, dtype=torch.float64, generator=generator)
    # pure function on the same draws
    data = anisotropic_from_draws(config, z, labels, rotation, centre)
    assert torch.equal(data, result.data)
    expected = _reference(z.numpy(), labels.numpy(), rotation.numpy(), centre.numpy(), 4, 3, 0.2, 5.0, 3, 0.4,
                          geometry, center_classes)
    error = np.linalg.norm(data.numpy() - expected, axis=(-2, -1)) / np.linalg.norm(expected, axis=(-2, -1))
    assert error.max() < 1e-12
    if rotated:
        torch.testing.assert_close(rotation @ rotation.T, torch.eye(10, dtype=torch.float64), rtol=0, atol=1e-12)
    else:
        assert torch.equal(rotation, torch.eye(10, dtype=torch.float64))


def _whitened_coordinates(result, geometry="ai"):
    """Q^T u: tangent coordinates of the samples in the rotated frame."""
    centre = result.info["centre"]
    if geometry == "ai":
        inv_sqrt = inv_sqrtm_SPD(centre)[0]
        tangent = logm_SPD(inv_sqrt @ result.data @ inv_sqrt)[0]
    else:
        tangent = logm_SPD(result.data)[0] - logm_SPD(centre)[0]
    return sym_matrix_to_coordinates(tangent) @ result.info["rotation"]


@pytest.mark.parametrize("geometry", ["ai", "logeuc"])
def test_anisotropic_distribution(geometry):
    n, n_classes, n_loud = 4000, 3, 2
    simulator = AnisotropicSimulator(n_features=4, n_classes=n_classes, n_per_class=n, noise_std=0.1,
                                     anisotropy=10.0, n_loud=n_loud, separation=0.3, geometry=geometry, seed=1)
    result = simulator.sample()
    coords = _whitened_coordinates(result, geometry)
    labels = result.labels
    # std along Q e_j, within each class: noise_std * anisotropy (loud), noise_std (quiet)
    within = torch.cat([coords[labels == k] - coords[labels == k].mean(dim=0) for k in range(n_classes)])
    std = within.std(dim=0)
    tol = 4 / math.sqrt(2 * len(labels))  # relative standard error of a std, ~4 sigma
    torch.testing.assert_close(std[:n_loud], torch.full((n_loud,), 1.0, dtype=torch.float64), rtol=tol, atol=0)
    torch.testing.assert_close(std[n_loud:], torch.full((10 - n_loud,), 0.1, dtype=torch.float64), rtol=tol, atol=0)
    # class means: separation along e_{n_loud + k}, 0 elsewhere
    for k in range(n_classes):
        mean = coords[labels == k].mean(dim=0)
        expected = torch.zeros(10, dtype=torch.float64)
        expected[n_loud + k] = 0.3
        se = 4 * torch.cat([torch.full((n_loud,), 1.0), torch.full((10 - n_loud,), 0.1)]).double() / math.sqrt(n)
        assert torch.all((mean - expected).abs() < se)
    report = simulator.validate(result)
    assert report["min_eigval"] > 0 and report["counts"] == [n] * n_classes


def test_anisotropic_geometries_agree_at_the_identity():
    config = AnisotropicConfig(n_features=3, n_per_class=5)
    generator = torch.Generator().manual_seed(0)
    z = torch.randn(15, 6, dtype=torch.float64, generator=generator)
    q, _ = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64, generator=generator))
    labels = torch.arange(3).repeat_interleave(5)
    for centre in (torch.eye(3, dtype=torch.float64), 2.5 * torch.eye(3, dtype=torch.float64)):
        ai = anisotropic_from_draws(config, z, labels, q, centre)
        logeuc = anisotropic_from_draws(AnisotropicConfig(n_features=3, n_per_class=5, geometry="logeuc"),
                                        z, labels, q, centre)
        torch.testing.assert_close(ai, logeuc, rtol=1e-12, atol=0)


def test_anisotropic_center_classes():
    """The class offsets are centred over the classes: the mean of the class signals is M."""
    labels = torch.arange(3)
    z = torch.zeros(3, 10, dtype=torch.float64)
    eye = torch.eye(10, dtype=torch.float64)
    centre = torch.eye(4, dtype=torch.float64)
    for center, expected in ((False, 0.3 / 3), (True, 0.0)):
        config = AnisotropicConfig(n_features=4, separation=0.3, center_classes=center, rotated=False)
        data = anisotropic_from_draws(config, z, labels, eye, centre)
        coords = sym_matrix_to_coordinates(logm_SPD(data)[0])  # M = I: log X = S
        torch.testing.assert_close(coords.mean(dim=0)[2:5], torch.full((3,), expected, dtype=torch.float64),
                                   rtol=0, atol=1e-12)
        # the pairwise class differences do not depend on centring
        torch.testing.assert_close(coords[1] - coords[0], 0.3 * (eye[3] - eye[2]), rtol=0, atol=1e-12)


def test_anisotropic_counts_and_shared_draws():
    simulator = AnisotropicSimulator(n_features=3, n_per_class=[3, 5, 7])
    result = simulator.sample()
    assert result.data.shape == (15, 3, 3) and torch.bincount(result.labels).tolist() == [3, 5, 7]
    other = AnisotropicSimulator(n_features=3, n_per_class=2).sample()  # same M and Q for any n
    assert torch.equal(other.info["centre"], result.info["centre"])
    assert torch.equal(other.info["rotation"], result.info["rotation"])


@pytest.mark.parametrize("params", [
    {"n_features": 2, "n_classes": 2, "n_loud": 2},  # d = 3 < 4
    {"geometry": "bures"},
    {"n_per_class": [1, 2]},
])
def test_anisotropic_errors(params):
    with pytest.raises(ValueError):
        AnisotropicSimulator(**params)


# --- dtype ---

SIMULATORS = [
    lambda **kw: WishartSimulator(n_features=4, n_per_class=6, df=[8, 12, 40], class_centres="perturbed", **kw),
    lambda **kw: SeriesSimulator(n_series_per_class=4, n_steps=3, mask_mode="random", mask_fraction=0.3, **kw),
    lambda **kw: AnisotropicSimulator(n_per_class=[3, 4, 5], **kw),
]


@pytest.mark.parametrize("make", SIMULATORS)
def test_dtype_default_and_float32_cast(make):
    default = make()
    assert default.dtype == torch.float64 and default.config_dict()["dtype"] == "float64"
    reference = default.sample()
    assert reference.data.dtype == torch.float64
    for dtype in (torch.float32, "float32", "torch.float32"):
        result = make(dtype=dtype).sample()
        assert result.data.dtype == torch.float32
        # drawn in float64, cast at the end
        assert torch.equal(result.data, reference.data.to(torch.float32))
        assert torch.equal(result.labels, reference.labels)
    if isinstance(reference, SeriesData):
        series = make(dtype=torch.float32).sample()
        assert torch.equal(series.trajectory, reference.trajectory.float())
        assert torch.equal(series.centres, reference.centres.float())
        assert torch.equal(series.mask, reference.mask)


@pytest.mark.parametrize("make", SIMULATORS)
def test_config_dict_round_trip(make):
    simulator = make(dtype=torch.float32)
    params = json.loads(json.dumps(simulator.config_dict()))
    assert params.pop("simulator") == type(simulator).__name__ and params["dtype"] == "float32"
    rebuilt = type(simulator)(**params)
    assert rebuilt.dtype == torch.float32 and rebuilt.config_dict() == simulator.config_dict()
    assert torch.equal(rebuilt.sample().data, simulator.sample().data)


@pytest.mark.parametrize("make", SIMULATORS)
@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, "int32", "double_precision", 3])
def test_invalid_dtype(make, dtype):
    with pytest.raises(ValueError, match="dtype"):
        make(dtype=dtype)


def test_validate_float32():
    simulator = WishartSimulator(n_features=4, n_per_class=20, df=20, dtype=torch.float32)
    assert simulator.validate(simulator.sample())["min_eigval"] > 0
