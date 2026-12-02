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
