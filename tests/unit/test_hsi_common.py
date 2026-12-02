"""Shared hyperspectral helpers: window extraction, spatial splits, dataset wrapper."""

import numpy as np
import pytest

from spdnet_datasets.core import assert_no_window_overlap
from spdnet_datasets.hyperspectral._common import (
    block_kfold_split,
    cover_classes,
    purity_grid_windows,
    valid_pixels,
    window_boxes,
)


def _naive_best_offset(gt, w, threshold, c):
    best, best_off = 0, (0, 0)
    for oy in range(w):
        for ox in range(w):
            n = 0
            for r in range(oy, gt.shape[0] - w + 1, w):
                for col in range(ox, gt.shape[1] - w + 1, w):
                    win = gt[r:r + w, col:col + w]
                    lab = win[win > 0]
                    if len(lab) and (lab == c).sum() >= threshold * len(lab):
                        n += 1
            if n > best:
                best, best_off = n, (oy, ox)
    return best, best_off


def test_purity_grid_matches_naive_scan():
    rng = np.random.default_rng(0)
    gt = np.zeros((40, 37), np.uint8)
    gt[2:20, 3:30] = 1
    gt[18:39, 10:36] = 2
    gt[rng.random(gt.shape) < 0.05] = 3
    pos, lab, pur = purity_grid_windows(gt, 5, 0.8)
    for c in (1, 2, 3):
        n, (oy, ox) = _naive_best_offset(gt, 5, 0.8, c)
        sel = pos[lab == c]
        assert len(sel) == n
        if n:
            assert set(sel[:, 0] % 5) == {oy} and set(sel[:, 1] % 5) == {ox}
    assert np.all(pur >= 0.8)
    # windows of one class never overlap each other
    for c in (1, 2):
        b = window_boxes(pos[lab == c], 5)
        for i in range(len(b)):
            others = np.delete(b, i, axis=0)
            assert_no_window_overlap(b[i:i + 1], others)


def test_valid_pixels_drops_zero_and_nan_rows():
    X = np.ones((4, 3))
    X[1] = 0
    X[2, 1] = np.nan
    assert len(valid_pixels(X)) == 2


@pytest.mark.parametrize("fold", [0, 3])
def test_block_kfold_split_has_no_overlap(fold):
    rng = np.random.default_rng(1)
    pos = rng.integers(0, 300, size=(400, 2))
    y = rng.integers(0, 3, size=400)
    sp = block_kfold_split(pos, y, window=15, block=50, fold=fold)
    parts = [sp["train"], sp["val"], sp["test"]]
    assert sum(map(len, parts)) + sp["dropped"] == 400
    assert not set(sp["train"]) & set(sp["test"])
    boxes = window_boxes(pos, 15)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert_no_window_overlap(boxes[parts[a]], boxes[parts[b]])


def test_block_kfold_split_separates_scenes():
    pos = np.array([[0, 0], [0, 0], [100, 100], [100, 100]] * 10)
    scene = np.repeat([0, 1], 20)
    y = np.zeros(40, int)
    sp = block_kfold_split(pos, y, window=15, block=50, n_splits=2, fold=0, scene=scene)
    # identical positions in two scenes are not an overlap
    assert sp["dropped"] == 0


def test_cover_classes_moves_whole_groups_into_train():
    # class 2 lives in a single group that falls in test: it is moved to train
    y = np.array([0, 1, 0, 1, 0, 1, 2, 2, 0, 1, 0, 3, 3, 0])
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7])
    parts = {"train": np.flatnonzero(np.isin(groups, [0, 1, 6])),
             "val": np.flatnonzero(np.isin(groups, [2, 7])),
             "test": np.flatnonzero(np.isin(groups, [3, 4, 5]))}
    out = cover_classes(parts, y, groups)
    assert out["moved"][0] == (3, "test", "train")
    assert set(y[out["train"]]) == {0, 1, 2, 3}
    # a single-group class stays in train; the other parts keep every class they held
    assert 2 not in set(y[out["test"]]) and {0, 1} <= set(y[out["test"]])
    assert {0, 1} <= set(y[out["val"]])
    # groups are never split and the parts stay a partition
    for name in ("train", "val", "test"):
        others = np.concatenate([out[o] for o in ("train", "val", "test") if o != name])
        assert not set(groups[out[name]]) & set(groups[others])
    assert sorted(np.concatenate([out[p] for p in ("train", "val", "test")])) == list(range(14))


def test_cover_classes_fills_test_from_a_class_with_two_train_groups():
    y = np.array([0, 1, 0, 1, 4, 0, 4, 1, 0, 1])
    groups = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 6])
    parts = {"train": np.flatnonzero(np.isin(groups, [0, 1, 2, 4])),
             "val": np.flatnonzero(groups == 6), "test": np.flatnonzero(np.isin(groups, [3, 5]))}
    out = cover_classes(parts, y, groups)
    assert {4} <= set(y[out["train"]]) and {4} <= set(y[out["test"]])
    assert out["moved"] == [(2, "train", "test")]


def test_cover_classes_is_a_no_op_when_every_part_has_every_class():
    y = np.array([0, 1, 0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1, 2, 2])
    parts = {"train": np.array([0, 1]), "val": np.array([2, 3]), "test": np.array([4, 5])}
    out = cover_classes(parts, y, groups)
    assert out["moved"] == []
    for name in parts:
        np.testing.assert_array_equal(out[name], parts[name])


def test_block_kfold_split_cover_puts_every_class_in_train():
    rng = np.random.default_rng(0)
    pos = rng.integers(0, 500, size=(600, 2))
    y = rng.integers(0, 3, size=600)
    rare = (pos[:, 0] < 100) & (pos[:, 1] < 100)  # one 100-pixel block only
    y[rare] = 3
    for fold in range(5):
        plain = block_kfold_split(pos, y, window=15, block=100, fold=fold)
        sp = block_kfold_split(pos, y, window=15, block=100, fold=fold, cover=True)
        assert set(y[sp["train"]]) == {0, 1, 2, 3}
        if 3 in set(y[plain["train"]]):
            assert sp["moved"] == []
            np.testing.assert_array_equal(sp["test"], plain["test"])
        boxes = window_boxes(pos, 15)
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            assert_no_window_overlap(boxes[sp[a]], boxes[sp[b]])
