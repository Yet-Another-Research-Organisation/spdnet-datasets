"""FPHA: First-Person Hand Action benchmark, 3D hand pose (Garcia-Hernando et al., 2018).

1 175 sequences of the 3D pose of the hand (21 joints, world coordinates in mm,
inferred from 6 magnetic sensors) of 6 subjects performing 45 actions with 26
objects, filmed from a first-person view. Only the hand pose is used (no RGB-D video, no object
pose). The copy holds the files as downloaded, read in place without extraction:

- ``Hand_pose_annotation_v1.zip``:
  ``Hand_pose_annotation_v1/Subject_<k>/<action>/<instance>/skeleton.txt``, one
  line per frame: frame index, then 63 values (21 joints x xyz, **joint-major**:
  :data:`JOINTS`, column ``3 j + d`` is coordinate ``d`` of joint ``j``);
- ``data_split_action_recognition.txt``: ``Training 600`` then one line
  ``Subject_k/<action>/<instance> <label>`` per sequence, then ``Test 575``.

The sequences are those of the split file; the 3 empty ``skeleton.txt`` files of
the zip (``Subject_2/close_milk/4``, ``Subject_2/put_tea_bag/2``,
``Subject_4/flip_sponge/2``) are not in it. Labels are the action names (the
folder names; the split file gives the same classes as 0-based indices).

Covariances
-----------
Ledoit-Wolf is the only estimator: in these annotations the wrist and the 5 MCP
joints (base of the fingers) form a rigid body (their pairwise distances are
constant within a sequence), so the sample covariance is singular whatever the
number of frames (structural rank at most 57 of 63, 19 of 21). The ``n >= 2p``
rule is not applied: the shrinkage handles short sequences (7 frames for the
shortest, median 77).

- ``features="c63"`` (default): 63 x 63 covariance of the 21 joints x 3
  coordinates over the frames (the protocol of the SPDNet literature), in the
  joint-major order of the files.
- ``features="c21"``: 21 x 21 joint covariance, the sum of the three
  per-coordinate blocks, each estimated with Ledoit-Wolf:
  ``C21 = sum_d LW(X[:, d::3])`` (:func:`c21`).

``means`` and the raw sequences are the 63 coordinates in both cases. A sequence
whose frames are all identical has a zero covariance and is excluded (listed in
``excluded``): ``Subject_4/read_letter/3`` (237 frames, test side).

Splits
------
- ``"official"``: the 600 / 575 sequences of ``data_split_action_recognition.txt``
  (574 test sequences after the exclusion). It is **within-subject**: every
  subject, and every (subject, action) pair, is on both sides. There is no
  official validation set: :data:`VAL_FRACTION` of the training sequences,
  stratified by class with ``seed`` (0), are held out.
- ``"cross_subject"`` (= ``"recommended"``): 6 folds grouped by subject; fold
  ``k`` (1..6) tests subject ``k``, validates on subject ``k % 6 + 1`` and trains
  on the 4 others. The 45 actions appear in every role of every fold.

Groups are the subjects.

Download
--------
Access: **gated** Hugging Face repository ``KCVL/FPHA`` (automatic approval).
Terms of the authors: academic research only, non-commercial, no
redistribution and no modification of the data; cite the CVPR 2018 paper. The
loader therefore downloads from Hugging Face with your own token and never
publishes the data or the covariances. Resolution order:

1. ``data_dir`` (default ``<data root>/SKELETON/FPHA``) holding
   :data:`ZIP` and :data:`SPLIT_FILE`;
2. ``archive=``: a folder holding these two files (or the path of the zip, with
   the split file next to it); both are checked against :data:`HF_FILES`;
3. otherwise the two files of the pinned revision :data:`HF_REVISION` are
   downloaded into ``<cache_dir>/fpha/downloads/<revision>/`` and checked
   (sha256), with the token of ``HF_TOKEN`` or of the Hugging Face cache
   (``hf auth login``);
4. without a token, or before the terms are accepted,
   :class:`~spdnet_datasets.core.access.MissingCredentialsError` explains what to do.

Example: ``fetch_fpha(features="c21")`` or ``FPHADataset(split="cross_subject", fold=2)``.
"""

import urllib.error
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio._common import (
    CSV,
    SequenceCovarianceDataset,
    downloads_dir,
    evenly_spaced,
    exclusion,
    folds_to_split,
    load_result,
    save_covariances,
    write_processed,
)
from ..core import (
    NotSPDError,
    channel_mean,
    check_local,
    check_spd,
    dataset_path,
    estimate_covariance,
    run_pipeline,
)
from ..core.fetch import sha256sum
from ..manager import DatasetManager

DOMAIN, NAME = "SKELETON", "FPHA"
HF_REPO = "KCVL/FPHA"
HF_REVISION = "366f51f4316b31254b8e0da76b24a2e5540c085d"
PAGE = f"https://huggingface.co/datasets/{HF_REPO}"
ZIP = "Hand_pose_annotation_v1.zip"
SPLIT_FILE = "data_split_action_recognition.txt"
HF_FILES = {  # file -> (size, sha256); the sha256 of the zip is its Hugging Face LFS oid
    ZIP: (
        28_866_492,
        "f87ca34c457cc0b0cb37fd0d300f4251a8849b37c37dffe60a680bb6147d8ffc",
    ),
    SPLIT_FILE: (
        32_587,
        "8580f0c767904bdbe8ad639dea1af3942010b9f2de7b6afa523784c2114d07f2",
    ),
}
FILES = {
    f"{PAGE}/resolve/{HF_REVISION}/{name}": sha for name, (_, sha) in HF_FILES.items()
}
FEATURES = ("c63", "c21")
JOINTS = (
    "Wrist",
    "TMCP",
    "IMCP",
    "MMCP",
    "RMCP",
    "PMCP",
    "TPIP",
    "TDIP",
    "TTIP",
    "IPIP",
    "IDIP",
    "ITIP",
    "MPIP",
    "MDIP",
    "MTIP",
    "RPIP",
    "RDIP",
    "RTIP",
    "PPIP",
    "PDIP",
    "PTIP",
)
"""Joints of the files: wrist, then MCP of thumb, index, middle, ring, pinky, then the PIP,
DIP and TIP (fingertip) of each finger."""
N_SUBJECTS = 6
VAL_FRACTION = 0.2
_HELP = (
    f"FPHA is a gated Hugging Face dataset: log in on {PAGE}, accept its terms (academic, "
    "non-commercial use, automatic approval), create a read token (Settings > Access "
    "Tokens) and set HF_TOKEN or run `hf auth login`. Or give the downloaded files with "
    f"fetch_fpha(archive='<folder holding {ZIP} and {SPLIT_FILE}>')."
)


def read_split(path):
    """Official split file -> DataFrame ``id``, ``label_index`` (0-based), ``official``."""
    rows, side = [], None
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("Training", "Test"):
            side = "train" if parts[0] == "Training" else "test"
        elif len(parts) == 2 and side is not None:
            rows.append(
                {"id": parts[0], "label_index": int(parts[1]), "official": side}
            )
    if not rows:
        raise ValueError(f"No sequence in {path}")
    return pd.DataFrame(rows)


def fpha_index(root):
    """Sequences of the split file of ``root``: ``id``, ``label`` (action), ``group``
    (subject folder), ``subject`` (1..6), ``label_index``, ``official`` (train / test)."""
    index = read_split(Path(root) / SPLIT_FILE)
    parts = index["id"].str.split("/", expand=True)
    index.insert(1, "label", parts[1])
    index.insert(2, "group", parts[0])
    index.insert(3, "subject", parts[0].str.removeprefix("Subject_").astype(int))
    return index


def read_skeleton(archive, seq_id):
    """Frames ``(T, 63)`` float64 of sequence ``seq_id`` of the open zip ``archive``."""
    name = f"{Path(ZIP).stem}/{seq_id}/skeleton.txt"
    with archive.open(name) as f:
        data = np.loadtxt(f, ndmin=2)
    return data[:, 1:] if data.size else np.zeros((0, 3 * len(JOINTS)))


def c21(X):
    """21 x 21 joint covariance of joint-major frames ``X`` (n, 63): sum over the three
    coordinates of the Ledoit-Wolf covariance of ``X[:, d::3]``."""
    return sum(
        estimate_covariance(X[:, d::3], "ledoit_wolf", check=False) for d in range(3)
    )


def _process(source, out_dir, *, root, limit):
    index = fpha_index(root)
    index = index.iloc[evenly_spaced(len(index), limit)]
    feats, rows, excluded = [], [], []
    with zipfile.ZipFile(Path(root) / ZIP) as archive:
        for rec in index.to_dict("records"):
            X = read_skeleton(archive, rec["id"])
            reason = (
                "empty file"
                if len(X) == 0
                else "static sequence (every frame identical: zero covariance)"
                if np.ptp(X, axis=0).max() == 0
                else None
            )
            if reason:
                excluded.append(
                    {"id": rec["id"], "label": rec["label"], "reason": reason}
                )
                continue
            feats.append(X)
            rows.append(rec)
    write_processed(out_dir, feats, rows, excluded, 3 * len(JOINTS))


def _covariances(proc_dir, out_dir, *, features):
    proc_dir = Path(proc_dir)
    data = np.load(proc_dir / "features.npy", mmap_mode="r")
    offsets = np.load(proc_dir / "offsets.npy")
    index = pd.read_csv(proc_dir / "index.csv", dtype={"id": str, "label": str}, **CSV)
    excluded = pd.read_csv(proc_dir / "excluded.csv", dtype=str, **CSV).to_dict(
        "records"
    )
    covs, means, rows = [], [], []
    for i, rec in enumerate(index.itertuples(index=False)):
        X = np.asarray(data[offsets[i] : offsets[i + 1]], dtype=np.float64)
        C = (
            estimate_covariance(X, "ledoit_wolf", check=False)
            if features == "c63"
            else c21(X)
        )
        try:
            check_spd(C)
        except NotSPDError as exc:
            excluded.append(exclusion(rec.id, rec.label, exc))
            continue
        covs.append((C + C.T) / 2)
        means.append(channel_mean(X))
        rows.append(i)
    save_covariances(
        out_dir,
        covs,
        means,
        index.iloc[rows].assign(row=rows),
        excluded,
        21 if features == "c21" else 63,
    )


def fpha_splits(meta, labels, groups, fold=1, seed=0):
    """Official 1:1 split (+ seeded validation) and cross-subject folds (module docstring)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(meta))
    side = meta["official"].to_numpy()
    train, val = train_test_split(
        idx[side == "train"],
        test_size=VAL_FRACTION,
        stratify=np.asarray(labels)[side == "train"],
        random_state=seed,
    )
    cross = folds_to_split(meta["subject"].to_numpy(), fold, N_SUBJECTS)
    return {
        "official": {
            "train": np.sort(train),
            "val": np.sort(val),
            "test": idx[side == "test"],
        },
        "cross_subject": cross,
        "recommended": cross,
    }


def _check_files(folder):
    for name, (size, sha) in HF_FILES.items():
        path = Path(folder) / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist. {_HELP}")
        if path.stat().st_size != size or sha256sum(path) != sha:
            raise OSError(
                f"{path} is not the file of {HF_REPO} (size or sha256 differs)"
            )


def download_fpha(cache_dir=None, interactive=None):
    """Folder holding :data:`ZIP` and :data:`SPLIT_FILE` of the pinned revision.

    Downloaded once from Hugging Face into ``<cache_dir>/fpha/downloads/<revision>/``
    with the user's token and checked (size, sha256). Files already there are
    only checked again: no token is needed once both are downloaded.
    """
    from ..core.access import MissingCredentialsError, hf_download

    dest = downloads_dir(cache_dir, "fpha") / HF_REVISION
    for name, (size, sha) in HF_FILES.items():
        if (dest / name).is_file():
            continue
        try:
            hf_download(
                HF_REPO,
                name,
                dest,
                revision=HF_REVISION,
                gated=True,
                checksum=sha,
                size=size,
                interactive=interactive,
            )
        except MissingCredentialsError as exc:
            raise MissingCredentialsError(_HELP) from exc
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise
            raise MissingCredentialsError(
                f"Hugging Face refused the download (HTTP {exc.code}). {_HELP}"
            ) from exc
    _check_files(dest)
    return dest


def fetch_fpha(
    data_dir=None,
    cache_dir=None,
    keep=None,
    estimator="ledoit_wolf",
    force=False,
    verify="size",
    features="c63",
    limit=None,
    fold=1,
    archive=None,
):
    """Ledoit-Wolf covariances of the FPHA hand-pose sequences.

    Parameters
    ----------
    data_dir : path, optional
        Read-only copy (default ``<data root>/SKELETON/FPHA``).
    estimator : {"ledoit_wolf"}
        The only estimator (rigid palm, see the module docstring); any other
        value raises ``ValueError``.
    features : {"c63", "c21"}
        See the module docstring.
    limit : int, optional
        At most ``limit`` sequences, evenly spread over the split file.
    fold : int
        Cross-subject fold (1..6): test subject of ``splits["cross_subject"]``.
    archive : path, optional
        Downloaded files, used when ``data_dir`` does not exist (see "Download").
    cache_dir, keep, force, verify
        See :func:`spdnet_datasets.core.fetch.run_pipeline`; ``verify`` checks the
        copy against its manifest.

    Returns
    -------
    Bunch
        ``covariances`` (B, p, p) unscaled, ``means`` (B, 63), ``labels`` (action
        names), ``groups`` (subject), ``meta``, ``excluded``, ``splits``
        (``official``, ``cross_subject``, ``recommended``), ``processed_path``,
        ``covariance_path``.
    """
    if estimator != "ledoit_wolf":
        raise ValueError(
            "FPHA covariances are singular with the SCM (rigid palm): only "
            "estimator='ledoit_wolf' is available"
        )
    if features not in FEATURES:
        raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
    if not 1 <= fold <= N_SUBJECTS:
        raise ValueError(f"fold must be in 1..{N_SUBJECTS}, got {fold}")
    root = dataset_path(DOMAIN, NAME, data_dir)
    if root.is_dir():
        check_local(root, verify=verify, required=(ZIP, SPLIT_FILE))
    elif archive is not None:
        root = Path(archive).expanduser()
        root = root.parent if root.is_file() else root
        _check_files(root)
    else:
        root = download_fpha(cache_dir)
    run = run_pipeline(
        "fpha",
        params={"data_dir": str(root.resolve()), "limit": limit},
        covariance_params={"features": features, "estimator": estimator},
        process_fn=partial(_process, root=root, limit=limit),
        covariance_fn=partial(_covariances, features=features),
        cache_dir=cache_dir,
        keep=keep,
        force=force,
    )
    return load_result(run, fpha_splits, fold=fold)


@DatasetManager.register_dataset("fpha")
class FPHADataset(SequenceCovarianceDataset):
    """FPHA hand-pose covariances (see :mod:`spdnet_datasets.skeleton.fpha`).

    Parameters
    ----------
    features : {"c63", "c21"}
        See :func:`fetch_fpha`.
    split : {"official", "cross_subject", "recommended", "random"}
        Default ``"official"`` (within-subject 600 / 575, the literature protocol).
    **kwargs
        :class:`~spdnet_datasets.audio._common.SequenceCovarianceDataset`
        arguments; ``fold`` (1..6) selects the cross-subject fold; ``estimator``
        defaults to (and must be) ``"ledoit_wolf"``.
    """

    DOMAIN, NAME = DOMAIN, NAME
    DOWNLOADABLE = True

    def __init__(self, data_dir=None, *, features="c63", split="official", **kwargs):
        self.features = features
        kwargs.setdefault("estimator", "ledoit_wolf")
        super().__init__(data_dir, split=split, **kwargs)

    def _fetch(self):
        return fetch_fpha(
            self.data_dir, features=self.features, fold=self.fold, **self.fetch_kwargs
        )

    def _make_splits(self, meta, labels, groups):
        return fpha_splits(meta, labels, groups, fold=self.fold, seed=0)


__all__ = [
    "FPHADataset",
    "HF_FILES",
    "JOINTS",
    "c21",
    "download_fpha",
    "fetch_fpha",
    "fpha_index",
    "fpha_splits",
    "read_skeleton",
    "read_split",
]
