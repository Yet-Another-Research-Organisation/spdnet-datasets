"""Zenodo source of MUESLI (``pytest -m "slow and network"``).

The small files (ground truth, class table, README) are downloaded and checked
against the md5 of the record; the 33.6 GB tile archive is probed with a 4-byte
HTTP Range request (zip magic bytes and total size from ``Content-Range``).
"""

import urllib.parse
import urllib.request

import pytest

from spdnet_datasets.core.fetch import download, md5sum
from spdnet_datasets.hyperspectral import muesli as M

pytestmark = [pytest.mark.slow, pytest.mark.network]
SMALL = [n for n in M.SOURCES if n != M.TILES_ZIP]


def _url(name):
    return M.ZENODO + urllib.parse.quote(name) + "?download=1"


@pytest.mark.parametrize("name", SMALL)
def test_small_files_match_the_record(name, tmp_path):
    md5, size = M.SOURCES[name]
    path = download(_url(name), tmp_path / name, checksum=md5, algo="md5", size=size)
    assert path.stat().st_size == size and md5sum(path) == md5
    assert _url(name) in M.FILES


def test_tile_archive_is_served():
    req = urllib.request.Request(_url(M.TILES_ZIP), headers={"Range": "bytes=0-3"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        head = resp.read(4)  # never read() the body: a server ignoring Range sends it all
        assert resp.status == 206
        total = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
    assert head == b"PK\x03\x04" and total == M.SOURCES[M.TILES_ZIP][1]
