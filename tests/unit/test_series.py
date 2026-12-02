"""Tests for the synthetic covariance-series generator (spdnet_datasets.synthetic.series)."""

import math
from pathlib import Path

import pytest
import torch

from spdnet_datasets.core.config import dataset_path

pytest.importorskip("yetanotherspdnet")

from yetanotherspdnet.functions.spd_geometries import affine_invariant as ai  # noqa: E402

from spdnet_datasets.synthetic.series import (  # noqa: E402
    SeriesConfig,
    generate_series,
    sample_wishart,
    validate_series,
)

DEEPHS = dataset_path("HYPERSPECTRAL", "DeepHS-Fruit")
CI4R = dataset_path("RADAR_DOPPLER", "CI4R-MULTI3")


@pytest.fixture(scope="module")
def series():
    return generate_series(SeriesConfig(), n_series_per_class=200)


def test_shapes_and_spd(series):
    assert series.data.shape == (600, 8, 3, 3)
    assert series.labels.shape == (600,)
    assert series.trajectory.shape == (8, 3, 3)
    assert series.centres.shape == (3, 8, 3, 3)
    assert torch.linalg.eigvalsh(series.data).min() > 0
    assert torch.linalg.eigvalsh(series.centres).min() > 0


def test_reproducible():
    a = generate_series(SeriesConfig(seed=3), 5)
    b = generate_series(SeriesConfig(seed=3), 5)
    assert torch.equal(a.data, b.data)


def test_trajectory_is_geodesic(series):
    config = SeriesConfig()
    steps = ai.affine_invariant_distance(series.trajectory[:-1], series.trajectory[1:])
    torch.testing.assert_close(
        steps, torch.full_like(steps, config.trajectory_norm / (config.n_steps - 1))
    )
    total = ai.affine_invariant_distance(series.trajectory[0], series.trajectory[-1])
    torch.testing.assert_close(total, torch.tensor(config.trajectory_norm, dtype=total.dtype))


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_centre_of_centres_is_trajectory(noise):
    """Mean-removed class vectors make G(t) the exact Karcher mean of the G_i(t)."""
    series = generate_series(SeriesConfig(n_classes=4, tangent_noise_std=noise), 1)
    log_coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)
    torch.testing.assert_close(
        log_coords.sum(dim=0), torch.zeros_like(log_coords[0]), atol=1e-10, rtol=0
    )


def test_class_configuration(series):
    """Default angles 360/N and radius r: equilateral configuration, rigid in time."""
    config = SeriesConfig()
    radius = ai.affine_invariant_distance(series.trajectory[None], series.centres)
    torch.testing.assert_close(radius, torch.full_like(radius, config.class_radius))
    # in coordinates at G(t), centres form an equilateral triangle of side r*sqrt(3)
    coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)
    sides = torch.stack(
        [(coords[i] - coords[j]).norm(dim=-1) for i, j in [(0, 1), (1, 2), (0, 2)]]
    )
    torch.testing.assert_close(sides, torch.full_like(sides, config.class_radius * math.sqrt(3)))
    # parallel transport is an isometry: inter-centre distances do not depend on t
    distances = ai.affine_invariant_distance(series.centres[:, None], series.centres[None])
    torch.testing.assert_close(distances, distances[..., :1].expand_as(distances))


def test_class_plane_orthogonal_to_trajectory(series):
    coords_v = ai.affine_invariant_log_coordinates(series.trajectory[-1], series.trajectory[0])
    coords_u = ai.affine_invariant_log_coordinates(series.centres[:, 0], series.trajectory[0])
    torch.testing.assert_close(
        coords_u @ coords_v, torch.zeros(3, dtype=coords_u.dtype), atol=1e-10, rtol=0
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_samples_centred_in_arithmetic_mean(inverse):
    generator = torch.Generator().manual_seed(0)
    centre = torch.tensor([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 0.5]], dtype=torch.float64)
    samples = sample_wishart(centre, 50, 20000, generator, inverse=inverse)
    assert torch.linalg.eigvalsh(samples).min() > 0
    distance = ai.affine_invariant_distance(samples.mean(dim=0), centre)
    assert distance < 0.03


@pytest.mark.parametrize("inverse", [False, True])
def test_karcher_scale_bias(inverse):
    """
    Samples are centred in arithmetic mean only. Since harmonic <= Karcher <= arithmetic
    (Loewner order), their Karcher mean is shrunk in scale for both distributions;
    for G = I, p = 3, df = 20 the expected log det is about -0.32 (W) and -0.35 (IW).
    """
    generator = torch.Generator().manual_seed(1)
    centre = torch.eye(3, dtype=torch.float64)
    samples = sample_wishart(centre, 20, 5000, generator, inverse=inverse)
    karcher = ai.affine_invariant_mean(samples, 30)
    harmonic = torch.linalg.inv(torch.linalg.inv(samples).mean(dim=0))
    log_dets = [torch.logdet(m).item() for m in (harmonic, karcher, samples.mean(dim=0))]
    assert log_dets[0] < log_dets[1] < log_dets[2]
    assert log_dets[1] < -0.2


def test_dispersion_decreases_with_df():
    dispersions = []
    for df in (30, 100, 300, 1000):
        series = generate_series(SeriesConfig(df=df), 100)
        dispersions.append(max(validate_series(series)["dispersion_q"]))
    assert all(a > b for a, b in zip(dispersions, dispersions[1:], strict=False))


def test_df_per_class():
    series = generate_series(SeriesConfig(df=[30, 300, 3000]), 100)
    dispersion = validate_series(series)["dispersion_q"]
    assert dispersion[0] > dispersion[1] > dispersion[2]


# --- dispersion per class ---

@pytest.mark.parametrize("name, value", [("df", 50), ("n_obs", 9), ("tangent_noise_std", 0.1)])
def test_per_class_list_of_equal_values_is_the_scalar(name, value):
    options = {"token_estimator": "scm"} if name == "n_obs" else {}
    scalar = generate_series(SeriesConfig(**options, **{name: value}), 4)
    per_class = generate_series(SeriesConfig(**options, **{name: [value] * 3}), 4)
    assert torch.equal(scalar.data, per_class.data) and torch.equal(scalar.centres, per_class.centres)


def test_n_obs_per_class():
    config = SeriesConfig(token_estimator="scm", n_obs=[5, 12, 60])
    series = generate_series(config, 100)
    report = validate_series(series)
    assert report["dispersion_q"][0] > report["dispersion_q"][1] > report["dispersion_q"][2]
    assert report["n_over_p"] == pytest.approx([5 / 3, 4, 20])
    # the class centres do not depend on the token distribution
    torch.testing.assert_close(series.centres, generate_series(SeriesConfig(), 100).centres)


def test_tangent_noise_std_per_class():
    """Noise of class i: sigma_i z_i - mean_j sigma_j z_j (centred over the classes)."""
    std = [0.0, 0.05, 0.3]
    clean = generate_series(SeriesConfig(n_steps=200), 1)
    noisy = generate_series(SeriesConfig(n_steps=200, tangent_noise_std=std), 1)
    coords = ai.affine_invariant_log_coordinates(noisy.centres, noisy.trajectory)
    clean_coords = ai.affine_invariant_log_coordinates(clean.centres, clean.trajectory)
    deviation = coords - clean_coords  # (N, T, d)
    torch.testing.assert_close(deviation.sum(dim=0), torch.zeros_like(deviation[0]), atol=1e-8, rtol=0)
    observed = deviation.std(dim=(1, 2))
    sigma = torch.tensor(std, dtype=torch.float64)
    expected = ((sigma * (1 - 1 / 3)) ** 2 + (sigma**2).sum() / 9 - (sigma / 3) ** 2).sqrt()
    torch.testing.assert_close(observed, expected, rtol=0.1, atol=0)


@pytest.mark.parametrize("options", [{"df": [30, 50]}, {"token_estimator": "scm", "n_obs": [9, 9]},
                                     {"tangent_noise_std": [0.1, 0.2, 0.3, 0.4]},
                                     {"token_estimator": "scm", "n_obs": [9, 3, 9]},
                                     {"target": "continuous", "df": [30, 50, 80]},
                                     {"target": "continuous", "token_estimator": "scm", "n_obs": [9, 9, 9]},
                                     {"scenario": "rotating", "tangent_noise_std": [0.1, 0.1, 0.1]}])
def test_per_class_dispersion_checks(options):
    with pytest.raises(ValueError):
        generate_series(SeriesConfig(**options), 2)


def test_rotating_scenario_n_obs_per_class():
    series = generate_series(SeriesConfig(scenario="rotating", token_estimator="scm", n_obs=[5, 9, 60]), 3)
    assert series.data.shape == (9, 8, 3, 3) and (torch.linalg.eigvalsh(series.data) > 0).all()


def test_validate_default_config(series):
    """The default configuration satisfies the spec's separation conditions."""
    report = validate_series(series)
    assert report["min_eigval"] > 0
    assert report["separation_ratio"] > 2
    assert report["no_temporal_overlap"]


def test_rotating_scenario_tokens_carry_no_class():
    """Rotating scenario: per step, every class vector has norm r and zero mean over phases."""
    config = SeriesConfig(scenario="rotating", df=1000)
    series = generate_series(config, 400)
    assert series.data.shape == (1200, config.n_steps, 3, 3)
    assert series.centres.shape == (1200, config.n_steps, 3, 3)
    assert (torch.linalg.eigvalsh(series.data) > 0).all()
    coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)  # (n, T, d)
    torch.testing.assert_close(
        coords.norm(dim=-1), torch.full(coords.shape[:2], config.class_radius, dtype=coords.dtype)
    )
    for label in range(config.n_classes):
        mean = coords[series.labels == label].mean(dim=0)  # (T, d)
        assert mean.norm(dim=-1).max() < 0.1 * config.class_radius


def test_rotating_scenario_speeds():
    """Consecutive class vectors (both read at G(0)) turn by c_i pi / (T - 1)."""
    config = SeriesConfig(scenario="rotating", class_speeds=[1, -1, 2])
    series = generate_series(config, 5)
    g0 = series.trajectory[0]
    logs = ai.affine_invariant_parallel_transport(
        ai.affine_invariant_log(series.trajectory, series.centres), series.trajectory, g0
    )
    coords = ai.affine_invariant_log_coordinates(ai.affine_invariant_exp(g0, logs), g0)
    cos = (coords[:, 1:] * coords[:, :-1]).sum(-1) / config.class_radius**2
    for label, speed in enumerate(config.class_speeds):
        expected = math.cos(speed * math.pi / (config.n_steps - 1))
        observed = cos[series.labels == label]
        torch.testing.assert_close(observed, torch.full_like(observed, expected))


def test_match_log_det_removes_the_df_shift():
    """Same centres (r = 0), different df: with match_log_det, log det no longer depends on the class."""
    config = SeriesConfig(class_radius=0.0, df=[10, 20, 80], match_log_det=True, n_steps=2)
    series = generate_series(config, 3000)
    log_det = torch.logdet(series.data) - torch.logdet(series.trajectory)  # (n, T)
    means = torch.stack([log_det[series.labels == i].mean() for i in range(3)])
    assert means.abs().max() < 0.03
    raw = generate_series(SeriesConfig(class_radius=0.0, df=[10, 20, 80], n_steps=2), 3000)
    raw_log_det = torch.logdet(raw.data) - torch.logdet(raw.trajectory)
    assert raw_log_det[raw.labels == 0].mean() < raw_log_det[raw.labels == 2].mean() - 0.3


def test_otsu_threshold_separates_two_modes():
    import numpy as np

    from spdnet_datasets.real.series import otsu_threshold

    values = np.concatenate([np.full(300, 0.1), np.full(700, 0.8)]) + np.random.default_rng(0).normal(0, 0.02, 1000)
    threshold = otsu_threshold(values)
    assert values[:300].max() <= threshold < values[300:].min()


@pytest.mark.real_data
@pytest.mark.skipif(not Path(DEEPHS).is_dir(), reason="DeepHS-Fruit not available (set SPDNET_DATA_ROOT)")
def test_deephs_series_shapes_and_groups():
    import numpy as np

    from spdnet_datasets.real.series import deephs_series

    data, labels, n_pixels, groups = deephs_series(max_images=4)
    assert data.shape == (4, 27, 16, 16) and np.all(np.linalg.eigvalsh(data) > 0)
    assert np.all(n_pixels >= 2 * 16) and set(labels) <= {0, 1, 2}
    assert groups[0] == groups[1]  # front and back of avocado_day_01_01


def test_jet_to_scalar_inverts_the_colour_map():
    import numpy as np
    from matplotlib import colormaps

    from spdnet_datasets.real.series import jet_to_scalar

    values = np.linspace(0, 1, 50)[None, :]
    rgb = (colormaps["jet"](values)[..., :3] * 255).round().astype(np.uint8)
    assert np.abs(jet_to_scalar(rgb) - values).max() < 0.01


@pytest.mark.real_data
@pytest.mark.skipif(not Path(CI4R).is_dir(), reason="CI4R-MULTI3 not available (set SPDNET_DATA_ROOT)")
def test_ci4r_series_shapes():
    import numpy as np

    from spdnet_datasets.real.series import ci4r_series

    data, labels, n_columns, groups = ci4r_series(max_images=3)
    assert data.shape == (3, 13, 16, 16) and np.all(np.linalg.eigvalsh(data) > 0)
    assert n_columns.shape == (3,) and (n_columns >= 2 * 16).all() and set(labels) == {0} and len(set(groups)) == 1


def test_uav_series_blocks_do_not_share_pixels(tmp_path):
    import numpy as np

    from spdnet_datasets.real.series import uav_series

    rng = np.random.default_rng(0)
    n, w = 120, 15
    np.save(tmp_path / "uav_windows_data.npy", rng.random((n, w, w, 40)).astype(np.float32))
    np.save(tmp_path / "uav_windows_labels.npy", rng.choice([1.0, 2.0, 5.0], n, p=[0.5, 0.45, 0.05]))
    centres = rng.integers(0, 512, (n, 2))
    np.save(tmp_path / "uav_windows_positions.npy", centres)
    data, labels, n_pixels, groups = uav_series(str(tmp_path), min_windows=10, max_per_class=30)
    assert data.shape[1:] == (4, 16, 16) and np.all(np.linalg.eigvalsh(data) > 0)
    assert set(labels) <= {0, 1} and np.all(n_pixels == w * w)  # the rare crop 5 is dropped
    # one group = one (block, crop): two windows of different groups never overlap
    kept = np.array([c for c in centres if ((c % 128 >= w // 2) & (c % 128 <= 128 - w)).all()])
    assert len(data) <= len(kept)
    for g in np.unique(groups):
        assert len(np.unique(labels[groups == g])) == 1


def test_kaggle_wheat_series_drops_empty_patches(tmp_path):
    import numpy as np
    import tifffile

    from spdnet_datasets.real.series import kaggle_wheat_series

    rng = np.random.default_rng(0)
    tifffile.imwrite(tmp_path / "Health_hyper_1.tif", rng.integers(100, 4000, (32, 32, 126), dtype=np.uint16))
    tifffile.imwrite(tmp_path / "Rust_hyper_1.tif", rng.integers(100, 4000, (32, 32, 125), dtype=np.uint16))
    tifffile.imwrite(tmp_path / "Other_hyper_1.tif", np.zeros((32, 32, 125), dtype=np.uint16))
    data, labels, n_pixels = kaggle_wheat_series(str(tmp_path))
    assert data.shape == (2, 14, 16, 16) and np.all(np.linalg.eigvalsh(data) > 0)
    assert list(labels) == [0, 2] and np.all(n_pixels == 1024)


def test_per_position_scenario_changes_the_class_plane():
    """Per-position scenario: G(t) is still the centre of the centres, the class radius is r at every
    step, but the class configuration of one step is not the transported configuration of the next."""
    static = generate_series(SeriesConfig(n_features=6), 10)
    config = SeriesConfig(n_features=6, scenario="per_position")
    series = generate_series(config, 10)
    assert (torch.linalg.eigvalsh(series.data) > 0).all()
    coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)  # (N, T, d) at G(t)
    torch.testing.assert_close(coords.mean(dim=0), torch.zeros_like(coords[0]), atol=1e-10, rtol=0)
    torch.testing.assert_close(coords.norm(dim=-1).amax(dim=0), torch.full((config.n_steps,), config.class_radius,
                                                                        dtype=coords.dtype))
    static_coords = ai.affine_invariant_log_coordinates(static.centres, static.trajectory)

    def step_agreement(c):  # mean |cosine| between u_i(t) and u_i(t + 1), in coordinates at each G(t)
        return torch.nn.functional.cosine_similarity(c[:, :-1], c[:, 1:], dim=-1).abs().mean()

    assert step_agreement(static_coords) > 0.95 and step_agreement(coords) < 0.6


@pytest.mark.parametrize("scenario", ["static", "per_position"])
def test_continuous_target_moves_the_centre_along_one_direction(scenario):
    """Continuous target: SPD samples, y in [-1, 1], centre coordinates at G(t) of norm r |y| and of the
    same direction (up to sign) for every series at a given step."""
    config = SeriesConfig(n_features=4, scenario=scenario, target="continuous")
    series = generate_series(config, 20)
    assert series.labels.shape == (60,) and series.labels.is_floating_point()
    assert series.labels.abs().max() <= 1 and (torch.linalg.eigvalsh(series.data) > 0).all()
    coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)  # (n, T, d)
    torch.testing.assert_close(coords.norm(dim=-1), config.class_radius * series.labels.abs()[:, None].expand(-1, config.n_steps))
    unit = coords / coords.norm(dim=-1, keepdim=True)
    assert ((unit * unit[:1]).sum(-1).abs() > 1 - 1e-8).all()


def test_validate_series_continuous_target():  # finding 3: no empty quantile on float labels
    series = generate_series(SeriesConfig(n_features=4, target="continuous"), 20)
    report = validate_series(series)
    assert len(report["dispersion_q"]) == 1 and math.isfinite(report["dispersion_q"][0])
    assert report["min_eigval"] > 0 and math.isfinite(report["separation_ratio"])


@pytest.mark.parametrize("option", [{"target": "continuous"}, {"match_log_det": True},
                                    {"class_angles": [0.0, 90.0, 180.0]}, {"tangent_noise_std": 0.1}])
def test_rotating_scenario_rejects_unsupported_options(option):  # finding 4
    with pytest.raises(ValueError, match="rotating scenario does not support"):
        generate_series(SeriesConfig(scenario="rotating", **option), 2)


def test_synthetic_package_imports_lazily():
    import spdnet_datasets.synthetic as synthetic

    assert "generate_series" in synthetic.__all__ and synthetic.generate_series is generate_series
    with pytest.raises(AttributeError):
        synthetic.not_a_generator  # noqa: B018


# Scalars of the default outputs, frozen before the optional corruptions and layouts were added
# (seed 7, 4 series per class): with every option off, the generator must keep reproducing them.
# Compared with rtol 1e-10 rather than bit for bit, since eigh and sqrtm differ in the last bits
# from one LAPACK build to another.
DEFAULT_SNAPSHOT = {
    "static": ({}, 10324.478883161637, -10.666198148963119, 2567.0834292666236, 12.0),
    "rotating": ({"scenario": "rotating"}, 10061.369172619592, -11.895158496988582, 10008.90890230524, 12.0),
    "per_position": ({"scenario": "per_position", "n_features": 4}, 4891.640767510984, -1.0266689407069727,
                     1244.6355049675756, 12.0),
    "continuous": ({"target": "continuous"}, 10120.348906453972, -7.732479413922793, 9958.692627190878,
                   -1.4951081772828883),
    "noise_df_iw": ({"tangent_noise_std": 0.1, "df": [30, 50, 80], "distribution": "inverse_wishart"},
                    10248.77570143139, -11.54315786625509, 2571.1988880744084, 12.0),
}


@pytest.mark.parametrize("name", list(DEFAULT_SNAPSHOT))
def test_default_output_matches_snapshot(name):
    options, data_sum, entry, centres_sum, labels_sum = DEFAULT_SNAPSHOT[name]
    series = generate_series(SeriesConfig(seed=7, **options), 4)
    observed = [series.data.sum().item(), series.data[0, -1, 0, 1].item(), series.centres.sum().item(),
                series.labels.double().sum().item()]
    assert observed == pytest.approx([data_sum, entry, centres_sum, labels_sum], rel=1e-10, abs=1e-12)


def test_defaults_have_no_mask_and_report_n_over_p():
    series = generate_series(SeriesConfig(), 3)
    assert series.mask is None and set(series.info) == {"step_distance", "class_radius", "n_over_p"}
    report = validate_series(series)
    assert report["mask_fraction"] == 0 and report["n_over_p"] == 100 and len(report["kappa"]) == 3


# --- single step (plain covariance generation) ---

@pytest.mark.parametrize("options", [{}, {"scenario": "per_position"}, {"target": "continuous"},
                                     {"mask_mode": "random", "mask_fraction": 1.0}])
def test_single_step_is_plain_covariance_generation(options):
    series = generate_series(SeriesConfig(n_steps=1, **options), 5)
    assert series.data.shape == (15, 1, 3, 3) and series.trajectory.shape == (1, 3, 3)
    assert (torch.linalg.eigvalsh(series.data) > 0).all()
    if series.mask is not None:  # never an empty sample
        assert series.mask.all()
    if not series.labels.is_floating_point():
        report = validate_series(series)
        assert report["step_distance"] == 0 and math.isfinite(report["class_radius"])


def test_single_step_rotating_raises():
    with pytest.raises(ValueError, match="n_steps >= 2"):
        generate_series(SeriesConfig(scenario="rotating", n_steps=1), 2)


# --- masked tokens ---

@pytest.mark.parametrize("mode", ["random", "truncate"])
@pytest.mark.parametrize("min_tokens", [1, 3])
def test_mask_invariants(mode, min_tokens):
    config = SeriesConfig(mask_mode=mode, mask_fraction=0.5, min_tokens=min_tokens)
    clean = generate_series(SeriesConfig(), 200)
    series = generate_series(config, 200)
    mask = series.mask
    assert mask.shape == (600, 8) and mask.dtype == torch.bool
    eye = torch.eye(3, dtype=series.data.dtype)
    assert (series.data[~mask] == eye).all()  # masked token <=> identity
    assert torch.equal(series.data[mask], clean.data[mask])  # the other tokens are untouched
    assert (mask.sum(dim=1) >= min_tokens).all()
    if mode == "truncate":  # valid tokens form a prefix: variable-length series padded at the end
        lengths = mask.sum(dim=1)
        assert torch.equal(mask, torch.arange(8) < lengths[:, None])
        assert len(lengths.unique()) > 3
    else:
        assert not torch.equal(mask, torch.arange(8) < mask.sum(dim=1)[:, None])
    report = validate_series(series)
    assert report["mask_fraction"] == pytest.approx(1 - mask.double().mean().item())
    assert 0.4 < report["mask_fraction"] < 0.54  # 0.5 per token, capped by min_tokens
    # the dispersion ignores the identity tokens
    assert report["dispersion_q"] == pytest.approx(validate_series(clean)["dispersion_q"], rel=0.1)


def test_mask_fraction_one_keeps_min_tokens():
    series = generate_series(SeriesConfig(mask_mode="random", mask_fraction=1.0, min_tokens=2), 10)
    assert (series.mask.sum(dim=1) == 2).all()


def test_mask_reproducible():
    config = SeriesConfig(mask_mode="random", mask_fraction=0.3, seed=4)
    a, b = generate_series(config, 5), generate_series(config, 5)
    assert torch.equal(a.mask, b.mask) and torch.equal(a.data, b.data)


@pytest.mark.parametrize("option", [{"mask_mode": "drop"}, {"mask_fraction": 1.5, "mask_mode": "random"},
                                    {"min_tokens": 9}, {"min_tokens": 0}])
def test_mask_options_are_checked(option):
    with pytest.raises(ValueError):
        generate_series(SeriesConfig(**option), 2)


# --- ill-conditioned tokens ---

@pytest.mark.parametrize("kappa", [1e6, 1e9])
def test_ill_conditioned_tokens_reach_kappa(kappa):
    config = SeriesConfig(ill_conditioned_fraction=0.2, ill_conditioned_kappa=kappa)
    clean = generate_series(SeriesConfig(), 100)
    series = generate_series(config, 100)
    ill = series.info["ill_conditioned"]
    assert 0.15 < ill.double().mean() < 0.25
    eig = torch.linalg.eigvalsh(series.data[ill])
    torch.testing.assert_close(eig[:, -1] / eig[:, 0], torch.full((len(eig),), kappa, dtype=eig.dtype),
                               rtol=1e-6, atol=0)
    assert torch.equal(series.data[~ill], clean.data[~ill])
    # interpretable: eigenvectors, order and log det of the clean token are kept
    torch.testing.assert_close(torch.logdet(series.data[ill]), torch.logdet(clean.data[ill]))
    _, v_ill = torch.linalg.eigh(series.data[ill])
    _, v_clean = torch.linalg.eigh(clean.data[ill])
    torch.testing.assert_close((v_ill * v_clean).sum(dim=-2).abs(), torch.ones(len(eig), 3, dtype=eig.dtype))
    assert validate_series(series)["kappa"][2] == pytest.approx(kappa, rel=1e-6)


def test_ill_conditioned_by_series():
    series = generate_series(SeriesConfig(ill_conditioned_fraction=0.3, ill_conditioned_by="series"), 50)
    ill = series.info["ill_conditioned"]
    assert (ill.all(dim=1) | ~ill.any(dim=1)).all() and ill.any()


# --- sample-covariance tokens ---

@pytest.mark.parametrize("estimator", ["scm", "ledoit_wolf"])
def test_estimated_tokens_spd_and_reproducible(estimator):
    config = SeriesConfig(token_estimator=estimator, n_obs=5)
    a, b = generate_series(config, 10), generate_series(config, 10)
    assert a.data.shape == (30, 8, 3, 3) and torch.equal(a.data, b.data)
    assert (torch.linalg.eigvalsh(a.data) > 0).all()
    assert validate_series(a)["n_over_p"] == pytest.approx(5 / 3)
    # same centres as the Wishart dataset: only the tokens change
    torch.testing.assert_close(a.centres, generate_series(SeriesConfig(), 10).centres)


def test_estimated_tokens_n_over_p_effect():
    """Fewer observations: larger dispersion and condition numbers; Ledoit-Wolf shrinks kappa."""
    reports = {n: validate_series(generate_series(SeriesConfig(token_estimator="scm", n_obs=n), 100))
               for n in (5, 9, 30)}
    dispersions = [max(reports[n]["dispersion_q"]) for n in (5, 9, 30)]
    kappas = [reports[n]["kappa"][1] for n in (5, 9, 30)]
    assert dispersions[0] > dispersions[1] > dispersions[2]
    assert kappas[0] > kappas[1] > kappas[2]
    lw = validate_series(generate_series(SeriesConfig(token_estimator="ledoit_wolf", n_obs=5), 100))
    assert lw["kappa"][1] < reports[5]["kappa"][1]


def test_scm_tokens_follow_wishart_n_minus_one():
    """SCM of n centred Gaussian observations = Wishart(G, n - 1) * (n - 1) / n: same mean."""
    from spdnet_datasets.synthetic.series import sample_covariance

    centre = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    samples = sample_covariance(centre, 4, 40000, torch.Generator().manual_seed(0), "scm")
    torch.testing.assert_close(samples.mean(dim=0), centre * 3 / 4, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("option", [{"n_obs": None}, {"n_obs": 3}, {"distribution": "inverse_wishart", "n_obs": 9},
                                    {"match_log_det": True, "n_obs": 9}])
def test_estimator_options_are_checked(option):
    with pytest.raises(ValueError):
        generate_series(SeriesConfig(token_estimator="scm", **option), 2)


# --- orthogonal layout ---

@pytest.mark.parametrize("scenario", ["static", "per_position"])
def test_orthogonal_layout_equidistant(scenario):
    config = SeriesConfig(n_features=4, n_classes=5, class_layout="orthogonal", scenario=scenario)
    series = generate_series(config, 2)
    coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)  # (N, T, d)
    pairs = torch.stack([(coords[i] - coords[j]).norm(dim=-1) for i in range(5) for j in range(i)])
    torch.testing.assert_close(pairs, torch.full_like(pairs, config.class_radius * math.sqrt(2)))
    # centred (float radius): G(t) is the centre of the centres, radius r sqrt(1 - 1/N)
    torch.testing.assert_close(coords.mean(dim=0), torch.zeros_like(coords[0]), atol=1e-10, rtol=0)
    torch.testing.assert_close(coords.norm(dim=-1), torch.full(coords.shape[:2], 0.3 * math.sqrt(0.8),
                                                               dtype=coords.dtype))
    v = ai.affine_invariant_log_coordinates(series.trajectory[-1], series.trajectory[0])
    torch.testing.assert_close(coords[:, 0] @ v, torch.zeros(5, dtype=v.dtype), atol=1e-10, rtol=0)
    # affine-invariant distances between centres: equal up to curvature
    d = ai.affine_invariant_distance(series.centres[:, None], series.centres[None])
    off = d[~torch.eye(5, dtype=torch.bool)]
    assert (off.max() - off.min()) / off.mean() < 0.05


@pytest.mark.parametrize("option", [{"n_classes": 6}, {"class_angles": [0.0, 90.0, 180.0]},
                                    {"scenario": "rotating"}, {"target": "continuous"}])
def test_orthogonal_layout_checks(option):
    with pytest.raises(ValueError):
        generate_series(SeriesConfig(class_layout="orthogonal", **option), 2)


def test_orthogonal_layout_at_p2():
    """p = 2 (d = 3): two classes at most, at distance r sqrt(2) instead of 2 r in the plane."""
    with pytest.raises(ValueError, match="p >= 3"):
        generate_series(SeriesConfig(n_features=2, class_layout="orthogonal"), 2)
    distances = []
    for layout in ("plane", "orthogonal"):
        series = generate_series(SeriesConfig(n_features=2, n_classes=2, class_layout=layout), 2)
        coords = ai.affine_invariant_log_coordinates(series.centres, series.trajectory)
        distances.append((coords[0] - coords[1]).norm(dim=-1))
    torch.testing.assert_close(distances[1], distances[0] / math.sqrt(2))


# --- random walk ---

@pytest.mark.parametrize("scenario", ["static", "rotating", "per_position"])
def test_random_walk_steps_and_transport(scenario):
    config = SeriesConfig(trajectory="random_walk", scenario=scenario)
    series = generate_series(config, 3)
    trajectory = series.trajectory
    steps = ai.affine_invariant_distance(trajectory[:-1], trajectory[1:])
    torch.testing.assert_close(steps, torch.full_like(steps, config.trajectory_norm / 7))
    total = ai.affine_invariant_distance(trajectory[0], trajectory[-1])
    assert total < 0.9 * config.trajectory_norm  # not a geodesic
    assert (torch.linalg.eigvalsh(series.data) > 0).all()
    if scenario == "static":  # u(t + 1) is the transport of u(t) along the step G(t) -> G(t + 1)
        u = ai.affine_invariant_log(trajectory, series.centres)  # (N, T, p, p)
        for t in range(7):
            moved = ai.affine_invariant_parallel_transport(u[:, t], trajectory[t], trajectory[t + 1])
            torch.testing.assert_close(moved, u[:, t + 1])
        report = validate_series(series)
        assert report["step_distance"] == pytest.approx(config.trajectory_norm / 7)
    if scenario == "rotating":
        assert ai.affine_invariant_distance(series.trajectory[None], series.centres).max() < 0.31


def test_random_walk_reproducible_and_same_start():
    a = generate_series(SeriesConfig(trajectory="random_walk", seed=2), 2)
    b = generate_series(SeriesConfig(trajectory="random_walk", seed=2), 2)
    geodesic = generate_series(SeriesConfig(seed=2), 2)
    assert torch.equal(a.data, b.data)
    torch.testing.assert_close(a.trajectory[:2], geodesic.trajectory[:2])  # same G(0) and first step


# --- additive SPD noise ---

def test_additive_noise_fraction_and_scale():
    config = SeriesConfig(noise_level=0.5, noise_fraction=0.2)
    clean = generate_series(SeriesConfig(), 200)
    series = generate_series(config, 200)
    noisy = series.info["noisy"]
    assert 0.17 < noisy.double().mean() < 0.23
    assert torch.equal(series.data[~noisy], clean.data[~noisy])
    added = series.data[noisy] - clean.data[noisy]
    assert (torch.linalg.eigvalsh(added) > -1e-9).all()  # an SPD (PSD) contamination
    scale = clean.data[noisy].diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    relative = (added / scale[:, None, None]).mean(dim=0)  # E[N N^T] = noise_level^2 I
    torch.testing.assert_close(relative, 0.25 * torch.eye(3, dtype=relative.dtype), atol=0.02, rtol=0)


def test_corruptions_compose():
    config = SeriesConfig(noise_level=0.3, ill_conditioned_fraction=0.1, mask_mode="truncate",
                          mask_fraction=0.2, trajectory="random_walk", df=[20, 50, 300])
    series = generate_series(config, 20)
    assert (torch.linalg.eigvalsh(series.data) > 0).all()
    assert (series.data[~series.mask] == torch.eye(3, dtype=series.data.dtype)).all()
    report = validate_series(series)
    assert report["kappa"][2] <= 1e6 * (1 + 1e-6) and report["mask_fraction"] > 0
