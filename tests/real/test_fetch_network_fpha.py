"""Gated Hugging Face download of FPHA (terms accepted, user's token).

``pytest -m "network and not slow"``: the split file of the pinned revision;
``-m network`` also downloads the 29 MB hand-pose zip and builds the covariances.
Skipped without a Hugging Face token (``HF_TOKEN`` or ``~/.cache/huggingface/token``).
"""

import pytest

from spdnet_datasets.core.access import hf_token
from spdnet_datasets.skeleton import fpha

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        hf_token(interactive=False, required=False) is None,
        reason="no Hugging Face token",
    ),
]


def test_split_file_of_the_pinned_revision(tmp_path):
    from spdnet_datasets.core.access import hf_download

    size, sha = fpha.HF_FILES[fpha.SPLIT_FILE]
    path = hf_download(
        fpha.HF_REPO,
        fpha.SPLIT_FILE,
        tmp_path,
        revision=fpha.HF_REVISION,
        gated=True,
        checksum=sha,
        size=size,
        interactive=False,
    )
    split = fpha.read_split(path)
    assert split["official"].value_counts().to_dict() == {"train": 600, "test": 575}


@pytest.mark.slow
def test_download_and_covariances(tmp_path):
    root = fpha.download_fpha(tmp_path, interactive=False)
    assert root == tmp_path / "fpha" / "downloads" / fpha.HF_REVISION
    with pytest.warns(UserWarning, match="No split"):  # 60 sequences: too few per class
        b = fpha.fetch_fpha(tmp_path / "absent", cache_dir=tmp_path, limit=60)
    assert b.covariances.shape[1:] == (63, 63) and len(b.labels) + len(b.excluded) == 60
