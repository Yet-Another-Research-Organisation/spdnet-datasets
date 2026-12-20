"""FPHA loader on a miniature synthetic copy (zip of skeleton.txt files + split file)."""

import hashlib
import urllib.error
import zipfile

import numpy as np
import pytest
import torch
from sklearn.covariance import LedoitWolf

from spdnet_datasets.core import access, assert_no_leakage, check_spd
from spdnet_datasets.core.access import MissingCredentialsError
from spdnet_datasets.manager import DatasetManager
from spdnet_datasets.skeleton import fpha
from spdnet_datasets.skeleton.fpha import FPHADataset, c21, fetch_fpha

ACTIONS = ("open_juice_bottle", "pour_milk", "write")
STATIC = "Subject_4/write/3"
SHORT = "Subject_6/pour_milk/1"  # 7 frames: n < p, kept (Ledoit-Wolf)
N_VAL = 8  # ceil(0.2 * 36 official training sequences), as train_test_split rounds


def _frames(rng, T):
    """(T, 63) joint-major frames: the wrist and the 5 MCP move as one rigid (translated)
    body, so the sample covariance is singular; the 15 finger joints move freely."""
    palm = rng.normal(0, 30, (6, 3)) + rng.normal(0, 5, (T, 1, 3))
    fingers = rng.normal(0, 30, (15, 3)) + np.cumsum(
        rng.normal(0, 2, (T, 15, 3)), axis=0
    )
    return np.concatenate([palm, fingers], axis=1).reshape(T, 63)


@pytest.fixture
def fpha_dir(tmp_path):
    """6 subjects x 3 actions x 4 instances (1, 2 train; 3, 4 test); one static test sequence,
    one 7-frame training sequence."""
    root = tmp_path / "FPHA"
    root.mkdir()
    rng = np.random.default_rng(0)
    split = {"train": [], "test": []}
    with zipfile.ZipFile(root / fpha.ZIP, "w") as z:
        for s in range(1, 7):
            for a, action in enumerate(ACTIONS):
                for k in range(1, 5):
                    sid = f"Subject_{s}/{action}/{k}"
                    X = _frames(rng, 7 if sid == SHORT else int(rng.integers(20, 90)))
                    if sid == STATIC:
                        X[:] = X[0]
                    lines = [
                        f"{t:04d} " + " ".join(f"{v:.6f}" for v in x)
                        for t, x in enumerate(X)
                    ]
                    z.writestr(
                        f"Hand_pose_annotation_v1/{sid}/skeleton.txt",
                        "\n".join(lines) + "\n",
                    )
                    split["train" if k <= 2 else "test"].append(f"{sid} {a}")
        z.writestr(
            "Hand_pose_annotation_v1/Subject_1/write/9/skeleton.txt", ""
        )  # not listed
    (root / fpha.SPLIT_FILE).write_text(
        f"Training {len(split['train'])}\n"
        + "\n".join(split["train"])
        + f"\nTest {len(split['test'])}\n"
        + "\n".join(split["test"])
        + "\n"
    )
    return root


@pytest.fixture
def registered(fpha_dir, monkeypatch):
    """HF_FILES pointing at the synthetic files (sizes and sha256)."""
    files = {}
    for name in fpha.HF_FILES:
        data = (fpha_dir / name).read_bytes()
        files[name] = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(fpha, "HF_FILES", files)
    return files


def test_c63_shapes_spd_and_static_exclusion(fpha_dir, tmp_path):
    b = fetch_fpha(fpha_dir, cache_dir=tmp_path / "c")
    assert b.covariances.shape == (71, 63, 63) and b.means.shape == (71, 63)
    assert b.excluded["id"].tolist() == [STATIC]
    assert b.excluded["reason"].str.startswith("static sequence").all()
    check_spd(b.covariances)
    assert (
        SHORT in set(b.meta["id"]) and b.meta.set_index("id").loc[SHORT, "n_obs"] == 7
    )
    assert sorted(set(b.labels)) == list(ACTIONS)
    assert set(b.groups) == {f"Subject_{s}" for s in range(1, 7)}


def test_sample_covariance_is_singular_but_ledoit_wolf_is_spd(fpha_dir):
    with zipfile.ZipFile(fpha_dir / fpha.ZIP) as z:
        X = fpha.read_skeleton(z, "Subject_1/write/1")
    assert X.shape[1] == 63 and len(X) >= 20
    Xc = X - X.mean(axis=0)
    lam = np.linalg.eigvalsh(Xc.T @ Xc / len(X))
    assert lam[0] < 1e-10 * lam[-1]  # rigid palm: structurally singular
    check_spd(LedoitWolf().fit(X).covariance_)


def test_c21_sums_ledoit_wolf_blocks_of_each_coordinate():
    X = _frames(np.random.default_rng(1), 40)
    expected = sum(LedoitWolf().fit(X[:, d::3]).covariance_ for d in range(3))
    np.testing.assert_allclose(c21(X), expected, rtol=1e-12, atol=0)


def test_c21_fetch(fpha_dir, tmp_path):
    b = fetch_fpha(fpha_dir, cache_dir=tmp_path / "c", features="c21")
    assert b.covariances.shape == (71, 21, 21) and b.means.shape == (71, 63)
    check_spd(b.covariances)
    offsets, r = np.load(b.processed_path / "offsets.npy"), b.meta["row"].iloc[5]
    X = np.load(b.processed_path / "features.npy")[offsets[r] : offsets[r + 1]]
    np.testing.assert_allclose(b.covariances[5], c21(X.astype(np.float64)), rtol=1e-10)


def test_official_split_follows_the_file_and_holds_out_a_stratified_val(
    fpha_dir, tmp_path
):
    b = fetch_fpha(fpha_dir, cache_dir=tmp_path / "c")
    parts, ids = b.splits["official"], b.meta["id"].to_numpy()
    side = dict(zip(ids, b.meta["official"], strict=True))
    assert (
        {side[i] for i in ids[parts["train"]]}
        == {side[i] for i in ids[parts["val"]]}
        == {"train"}
    )
    assert {side[i] for i in ids[parts["test"]]} == {"test"}
    assert len(parts["train"]) + len(parts["val"]) == 36 and len(parts["test"]) == 35
    assert len(parts["val"]) == N_VAL
    assert set(b.labels[parts["val"]]) == set(ACTIONS)
    for a, c in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):  # no sequence twice
        assert_no_leakage(ids[parts[a]], ids[parts[c]], what="sequence")
    with pytest.raises(AssertionError):  # within-subject by design
        assert_no_leakage(b.groups[parts["train"]], b.groups[parts["test"]])


@pytest.mark.parametrize("fold", range(1, 7))
def test_cross_subject_folds_are_leakage_free(fpha_dir, tmp_path, fold):
    b = fetch_fpha(fpha_dir, cache_dir=tmp_path / "c", fold=fold)
    parts = b.splits["cross_subject"]
    assert b.splits["recommended"] is parts
    assert set(b.groups[parts["test"]]) == {f"Subject_{fold}"}
    assert set(b.groups[parts["val"]]) == {f"Subject_{fold % 6 + 1}"}
    assert len(set(b.groups[parts["train"]])) == 4
    for a, c in (("train", "val"), ("train", "test"), ("val", "test")):
        assert_no_leakage(b.groups[parts[a]], b.groups[parts[c]], what="subject")
        assert set(b.labels[parts[a]]) == set(ACTIONS)
    assert sorted(np.concatenate(list(parts.values())).tolist()) == list(
        range(len(b.labels))
    )


def test_bad_arguments(fpha_dir, tmp_path):
    with pytest.raises(ValueError, match="ledoit_wolf"):
        fetch_fpha(fpha_dir, cache_dir=tmp_path / "c", estimator="scm")
    with pytest.raises(ValueError, match="features"):
        fetch_fpha(fpha_dir, cache_dir=tmp_path / "c", features="c93")
    with pytest.raises(ValueError, match="fold"):
        fetch_fpha(fpha_dir, cache_dir=tmp_path / "c", fold=7)


def test_dataset_defaults_and_registry(fpha_dir, tmp_path):
    kw = {"cache_dir": tmp_path / "c", "verbose": False}
    ds = FPHADataset(fpha_dir, subset=None, **kw)
    assert ds.split == "official" and ds.estimator == "ledoit_wolf"
    assert ds.classes == sorted(ACTIONS) and len(ds) == 71
    x, y = ds[0]
    assert x.shape == (63, 63) and x.dtype == torch.float64 and 0 <= y < 3
    train = FPHADataset(fpha_dir, subset="train", **kw)
    assert len(train) == 36 - N_VAL
    xs = FPHADataset(
        fpha_dir, subset="test", split="cross_subject", fold=3, features="c21", **kw
    )
    assert set(xs.groups) == {"Subject_3"} and xs[0][0].shape == (21, 21)
    assert DatasetManager.DATASETS["fpha"] is FPHADataset
    with pytest.raises(ValueError, match="ledoit_wolf"):
        FPHADataset(fpha_dir, estimator="scm", **kw)


def test_archive_is_checked(fpha_dir, tmp_path, registered):
    b = fetch_fpha(tmp_path / "absent", cache_dir=tmp_path / "c", archive=fpha_dir)
    assert len(b.labels) == 71
    b2 = fetch_fpha(
        tmp_path / "absent", cache_dir=tmp_path / "c", archive=fpha_dir / fpha.ZIP
    )
    np.testing.assert_array_equal(b.covariances, b2.covariances)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / fpha.ZIP).write_bytes((fpha_dir / fpha.ZIP).read_bytes())
    (bad / fpha.SPLIT_FILE).write_text("Training 0\n")
    with pytest.raises(OSError, match="sha256"):
        fetch_fpha(tmp_path / "absent2", cache_dir=tmp_path / "c", archive=bad)


def test_download_uses_the_pinned_revision_once(
    fpha_dir, tmp_path, registered, monkeypatch
):
    calls = []

    def fake_hf_download(
        repo, filename, dest_dir, *, revision, gated, checksum, size, interactive=None
    ):
        assert repo == fpha.HF_REPO and revision == fpha.HF_REVISION and gated
        assert (size, checksum) == registered[filename]
        calls.append(filename)
        out = dest_dir / filename
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes((fpha_dir / filename).read_bytes())
        return out

    monkeypatch.setattr(access, "hf_download", fake_hf_download)
    cache = tmp_path / "cache"
    ds = FPHADataset(tmp_path / "absent", cache_dir=cache, subset=None, verbose=False)
    assert len(ds) == 71 and sorted(calls) == sorted(fpha.HF_FILES)
    assert (cache / "fpha" / "downloads" / fpha.HF_REVISION / fpha.ZIP).exists()

    def offline(*args, **kwargs):
        raise MissingCredentialsError("no token")

    # files already downloaded: no token needed
    monkeypatch.setattr(access, "hf_download", offline)
    b = fetch_fpha(tmp_path / "absent", cache_dir=cache, features="c21")
    assert b.covariances.shape == (71, 21, 21)


@pytest.mark.parametrize(
    "error",
    [
        MissingCredentialsError("no token"),
        urllib.error.HTTPError("u", 403, "Forbidden", {}, None),
    ],
)
def test_missing_access_explains_the_terms_and_the_token(tmp_path, monkeypatch, error):
    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(access, "hf_download", refuse)
    with pytest.raises(MissingCredentialsError, match="accept its terms.*HF_TOKEN"):
        fetch_fpha(tmp_path / "absent", cache_dir=tmp_path / "c")
