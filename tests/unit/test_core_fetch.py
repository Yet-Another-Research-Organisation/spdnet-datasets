"""core.fetch: simulated downloads, checksums, manifest checks, staged cache, keep."""

import hashlib
import io
from pathlib import Path

import pytest

from spdnet_datasets.core import fetch as F


class _FakeResponse(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def fake_net(monkeypatch):
    """Serve PAYLOAD for any URL and count the requests."""
    calls = []
    payload = b"spd" * 1000

    def urlopen(req, timeout=None):
        calls.append(req)
        rng = req.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return _FakeResponse(payload[start:], status=206)
        return _FakeResponse(payload)

    monkeypatch.setattr(F.urllib.request, "urlopen", urlopen)
    return payload, calls


def test_download_verifies_checksum_and_is_idempotent(tmp_path, fake_net):
    payload, calls = fake_net
    sha = hashlib.sha256(payload).hexdigest()
    dest = F.download("http://x/file.bin", tmp_path / "file.bin", checksum=sha)
    assert dest.read_bytes() == payload
    F.download("http://x/file.bin", dest, checksum=sha)
    assert len(calls) == 1  # second call served from disk


def test_download_resumes_partial_file(tmp_path, fake_net):
    payload, calls = fake_net
    part = tmp_path / "f.bin.part"
    part.write_bytes(payload[:100])
    F.download("http://x/f.bin", tmp_path / "f.bin", checksum=hashlib.sha256(payload).hexdigest())
    assert calls[0].headers["Range"] == "bytes=100-"
    assert (tmp_path / "f.bin").read_bytes() == payload


@pytest.mark.parametrize("good", [True, False])
def test_download_complete_part_answered_416(tmp_path, monkeypatch, good):
    payload = b"spd" * 1000

    def urlopen(req, timeout=None):
        raise F.urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)

    monkeypatch.setattr(F.urllib.request, "urlopen", urlopen)
    (tmp_path / "f.bin.part").write_bytes(payload if good else payload[:-1])
    sha = hashlib.sha256(payload).hexdigest()
    if good:
        assert F.download("http://x/f.bin", tmp_path / "f.bin", checksum=sha).read_bytes() == payload
        assert not (tmp_path / "f.bin.part").exists()
    else:
        with pytest.raises(OSError, match="Checksum"):
            F.download("http://x/f.bin", tmp_path / "f.bin", checksum=sha)
        assert not list(tmp_path.iterdir())
    with pytest.raises(F.urllib.error.HTTPError):  # 416 without a .part is an error
        F.download("http://x/g.bin", tmp_path / "g.bin")


def test_download_bad_checksum_leaves_no_file(tmp_path, fake_net):
    with pytest.raises(OSError, match="Checksum"):
        F.download("http://x/f.bin", tmp_path / "f.bin", checksum="0" * 64)
    assert not list(tmp_path.iterdir())


class _Server:
    """Serve ``payload`` with Range support; cut the first ``cuts`` answers after ``chunk`` bytes."""

    def __init__(self, payload, *, cuts=0, chunk=1000, length=True):
        self.payload, self.cuts, self.chunk, self.length = payload, cuts, chunk, length
        self.calls = []

    def __call__(self, req, timeout=None):
        self.calls.append(req.headers.get("Range"))
        rng = req.headers.get("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        body = self.payload[start:]
        resp = _FakeResponse(body[:self.chunk] if len(self.calls) <= self.cuts else body,
                             status=206 if rng else 200)
        resp.headers = {}
        if self.length:
            resp.headers["Content-Length"] = str(len(body))
            if rng:
                resp.headers["Content-Range"] = (f"bytes {start}-{len(self.payload) - 1}/"
                                                 f"{len(self.payload)}")
        return resp


def test_download_connection_cut_is_resumed(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 20
    server = _Server(payload, cuts=2)
    monkeypatch.setattr(F, "_open", server)
    dest = F.download("http://x/f.bin", tmp_path / "f.bin", size=len(payload))
    assert dest.read_bytes() == payload
    assert server.calls == [None, "bytes=1000-", "bytes=2000-"]


def test_download_incomplete_after_retries_keeps_part(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 20
    server = _Server(payload, cuts=99)
    monkeypatch.setattr(F, "_open", server)
    with pytest.raises(OSError, match="Incomplete download.*4000 bytes of 5120"):
        F.download("http://x/f.bin", tmp_path / "f.bin", retries=3)
    assert len(server.calls) == 4  # first attempt + 3 retries
    assert not (tmp_path / "f.bin").exists()
    assert (tmp_path / "f.bin.part").read_bytes() == payload[:4000]
    server.cuts = 0  # a later call resumes the kept .part
    assert F.download("http://x/f.bin", tmp_path / "f.bin").read_bytes() == payload
    assert server.calls[-1] == "bytes=4000-"


def test_download_without_content_length_uses_size(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 20
    server = _Server(payload, cuts=1, length=False)
    monkeypatch.setattr(F, "_open", server)
    dest = F.download("http://x/f.bin", tmp_path / "f.bin", size=len(payload))
    assert dest.read_bytes() == payload and len(server.calls) == 2


def test_download_network_error_is_retried(tmp_path, monkeypatch):
    payload = b"abc" * 100
    server = _Server(payload)
    calls = []

    def flaky(req, timeout=None):
        calls.append(req)
        if len(calls) == 1:
            raise ConnectionResetError("reset")
        return server(req, timeout)

    monkeypatch.setattr(F, "_open", flaky)
    assert F.download("http://x/f.bin", tmp_path / "f.bin").read_bytes() == payload
    assert len(calls) == 2


def test_download_wrong_size_raises_without_looping(tmp_path, monkeypatch):
    payload = b"abc" * 100
    server = _Server(payload)
    monkeypatch.setattr(F, "_open", server)
    with pytest.raises(OSError, match="announces 300 bytes, expected 301"):
        F.download("http://x/f.bin", tmp_path / "f.bin", size=301)
    assert len(server.calls) == 1
    (tmp_path / "g.bin").write_bytes(payload)  # complete file, wrong expected size
    with pytest.raises(OSError, match="expected 299"):
        F.download("http://x/g.bin", tmp_path / "g.bin", size=299)
    (tmp_path / "h.bin.part").write_bytes(payload)  # complete .part answered 416
    monkeypatch.setattr(F, "_open", lambda req, timeout=None: (_ for _ in ()).throw(
        F.urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)))
    with pytest.raises(OSError, match="no more, expected 400"):
        F.download("http://x/h.bin", tmp_path / "h.bin", size=400)
    assert (tmp_path / "h.bin.part").exists() and len(server.calls) == 1


def test_download_keeps_announced_total_across_retries(tmp_path, monkeypatch):
    """A total announced once is kept; a 206 without total does not redefine it."""
    payload = bytes(range(250)) * 4  # 1000 bytes
    calls = []

    def server(req, timeout=None):
        calls.append(req.headers.get("Range"))
        if len(calls) == 1:  # announces 1000 bytes, delivers 100
            resp = _FakeResponse(payload[:100])
            resp.headers = {"Content-Length": "1000"}
        else:  # unknown total, only a short range
            start = int(req.headers["Range"].split("=")[1].rstrip("-"))
            resp = _FakeResponse(payload[start:start + 100], status=206)
            resp.headers = {"Content-Range": f"bytes {start}-{start + 99}/*",
                            "Content-Length": "100"}
        return resp

    monkeypatch.setattr(F, "_open", server)
    with pytest.raises(OSError, match="Incomplete download.*of 1000"):
        F.download("http://x/f.bin", tmp_path / "f.bin", retries=2)
    assert not (tmp_path / "f.bin").exists()
    assert (tmp_path / "f.bin.part").stat().st_size == 300


def test_download_without_resume_restarts_from_zero(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 20
    server = _Server(payload, cuts=1)

    def no_ranges(req, timeout=None):
        if req.headers.get("Range"):
            raise F.urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
        return server(req, timeout)

    monkeypatch.setattr(F, "_open", no_ranges)
    dest = F.download("http://x/f.bin", tmp_path / "f.bin", resume=False)
    assert dest.read_bytes() == payload and server.calls == [None, None]


def test_download_http_error_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def forbidden(req, timeout=None):
        calls.append(req)
        raise F.urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(F, "_open", forbidden)
    with pytest.raises(F.urllib.error.HTTPError):
        F.download("http://x/f.bin", tmp_path / "f.bin")
    assert len(calls) == 1


def _make_local_dataset(root: Path):
    (root / "sub").mkdir(parents=True)
    (root / "a.npy").write_bytes(b"12345")
    (root / "sub" / "b.npy").write_bytes(b"xy")
    md5 = hashlib.md5(b"xy").hexdigest()
    (root / "MANIFEST_NAS.tsv").write_text(
        "path\tsize\tmtime\tmd5\na.npy\t5\t2026-01-01\t\nsub/b.npy\t2\t2026-01-01\t" + md5 + "\n")


def test_verify_local_against_manifest(tmp_path):
    _make_local_dataset(tmp_path)
    rep = F.verify_local(tmp_path, verify="md5", required=["a.npy"])
    assert rep.n_checked == 2 and not (rep.missing or rep.wrong_size or rep.wrong_md5)
    (tmp_path / "a.npy").write_bytes(b"1")
    (tmp_path / "sub" / "b.npy").write_bytes(b"zz")
    rep = F.verify_local(tmp_path, verify="md5")
    assert rep.wrong_size == ["a.npy"] and rep.wrong_md5 == ["sub/b.npy"]


def test_verify_local_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        F.verify_local(tmp_path / "nope")
    _make_local_dataset(tmp_path)
    with pytest.raises(FileNotFoundError, match="required"):
        F.verify_local(tmp_path, required=["absent.h5"])
    (tmp_path / "a.npy").unlink()
    assert F.verify_local(tmp_path).missing == ["a.npy"]


@pytest.mark.parametrize("present, expected", [
    ((), None),
    (("MANIFEST_NAS.tsv",), "MANIFEST_NAS.tsv"),
    (("MANIFEST.tsv",), "MANIFEST.tsv"),
    (("MANIFEST.tsv", "MANIFEST_NAS.tsv"), "MANIFEST.tsv"),
])
def test_find_manifest_order(tmp_path, present, expected):
    for name in present:
        (tmp_path / name).write_text("path\tsize\tmtime\n")
    found = F.find_manifest(tmp_path)
    assert (found.name if found else None) == expected


def test_verify_local_prefers_the_new_manifest(tmp_path):
    _make_local_dataset(tmp_path)  # legacy MANIFEST_NAS.tsv, consistent with the files
    assert F.verify_local(tmp_path).n_checked == 2
    (tmp_path / "MANIFEST.tsv").write_text("path\tsize\tmtime\na.npy\t99\t2026-01-01\n")
    assert F.verify_local(tmp_path).wrong_size == ["a.npy"]
    rep = F.verify_local(tmp_path, manifest="MANIFEST_NAS.tsv")  # explicit name honoured
    assert rep.n_checked == 2 and not rep.wrong_size


def test_write_manifest_round_trip(tmp_path):
    root = tmp_path / "copy"
    (root / "sub").mkdir(parents=True)
    (root / "b.npy").write_bytes(b"12345")
    (root / "sub" / "a.npy").write_bytes(b"xy")
    (root / "B.npy").write_bytes(b"z")
    (root / ".hidden").write_bytes(b"h")
    (root / "MANIFEST_NAS.tsv").write_text("path\tsize\tmtime\n")
    out = F.write_manifest(root)
    assert out == root / "MANIFEST.tsv" and F.find_manifest(root) == out
    lines = out.read_text().splitlines()
    assert lines[0] == "path\tsize\tmtime"
    assert [ln.split("\t")[0] for ln in lines[1:]] == ["B.npy", "b.npy", "sub/a.npy"]
    rep = F.verify_local(root, verify="size")
    assert rep.n_checked == 3 and not (rep.missing or rep.wrong_size)
    (root / "b.npy").write_bytes(b"1")
    assert F.verify_local(root).wrong_size == ["b.npy"]


def test_write_manifest_md5_and_out(tmp_path):
    root = tmp_path / "copy"
    root.mkdir()
    (root / "a.npy").write_bytes(b"xy")
    out = F.write_manifest(root, md5=True, out=tmp_path / "m" / "MANIFEST.tsv")
    assert not (root / "MANIFEST.tsv").exists()
    header, row = out.read_text().splitlines()
    assert header == "path\tsize\tmtime\tmd5" and row.endswith(hashlib.md5(b"xy").hexdigest())
    (root / "MANIFEST.tsv").write_text(out.read_text())
    assert not F.verify_local(root, verify="md5").wrong_md5
    (root / "a.npy").write_bytes(b"zz")
    assert F.verify_local(root, verify="md5").wrong_md5 == ["a.npy"]


def test_check_local_raises_or_warns(tmp_path):
    _make_local_dataset(tmp_path)
    assert F.check_local(tmp_path, verify="md5").n_checked == 2
    (tmp_path / "a.npy").write_bytes(b"1")
    with pytest.raises(OSError, match="1 wrong size"):
        F.check_local(tmp_path)
    with pytest.warns(UserWarning, match="1 wrong size"):
        rep = F.check_local(tmp_path, strict=False)
    assert rep.wrong_size == ["a.npy"]
    with pytest.raises(FileNotFoundError):
        F.check_local(tmp_path, required=["absent.h5"])


class _Pipeline:
    """Counts the calls of each stage; can fail once in the covariance stage."""

    def __init__(self, fail_cov=False):
        self.n = {"raw": 0, "process": 0, "cov": 0}
        self.fail_cov = fail_cov

    def raw(self, raw_dir):
        self.n["raw"] += 1
        (raw_dir / "src.bin").write_bytes(b"raw")
        return raw_dir

    def process(self, source, out):
        self.n["process"] += 1
        (out / "x.npy").write_bytes(b"proc")

    def cov(self, proc, out):
        self.n["cov"] += 1
        if self.fail_cov:
            self.fail_cov = False
            raise RuntimeError("boom")
        (out / "covs.npy").write_bytes((proc / "x.npy").read_bytes())

    def run(self, tmp_path, keep, raw=True, **kw):
        return F.run_pipeline("toy", params={"w": 15}, raw_fn=self.raw if raw else None,
                              process_fn=self.process, covariance_fn=self.cov,
                              cache_dir=tmp_path, keep=keep, **kw)


@pytest.mark.parametrize("keep,has_proc,has_raw", [
    ("keep_covariance", False, False),
    ("keep_processed", True, False),
    ("keep_full", True, True),
])
def test_keep_policies(tmp_path, keep, has_proc, has_raw):
    out = _Pipeline().run(tmp_path, keep)
    assert (out.covariance_dir / "covs.npy").exists()
    assert (out.processed_dir is not None) == has_proc
    assert (out.raw_dir is not None) == has_raw


def test_default_keep_depends_on_source(tmp_path):
    assert _Pipeline().run(tmp_path / "a", None).keep == "keep_processed"
    assert _Pipeline().run(tmp_path / "b", None, raw=False).keep == "keep_full"


def test_pipeline_is_idempotent_and_force_recomputes(tmp_path):
    p = _Pipeline()
    p.run(tmp_path, "keep_full")
    p.run(tmp_path, "keep_full")
    assert p.n == {"raw": 1, "process": 1, "cov": 1}
    p.run(tmp_path, "keep_full", force=True)
    assert p.n == {"raw": 2, "process": 2, "cov": 2}


def test_failed_covariance_replays_from_cache_without_download(tmp_path):
    p = _Pipeline(fail_cov=True)
    with pytest.raises(RuntimeError):
        p.run(tmp_path, "keep_full")
    out = p.run(tmp_path, "keep_full")
    assert p.n == {"raw": 1, "process": 1, "cov": 2}
    assert (out.covariance_dir / ".done").exists()


def test_params_change_the_stage_directory(tmp_path):
    a = F.Stage(tmp_path, "toy", "covariance", {"w": 15})
    b = F.Stage(tmp_path, "toy", "covariance", {"w": 16})
    assert a.path != b.path
    assert a.hash == F.params_hash({"w": 15, "_core_cache_version": F.CACHE_VERSION})


def test_bad_keep(tmp_path):
    with pytest.raises(ValueError, match="keep"):
        _Pipeline().run(tmp_path, "keep_everything")


def test_bunch_attribute_access():
    b = F.Bunch(covariances=1)
    b.labels = 2
    assert b.covariances == 1 and b["labels"] == 2
    with pytest.raises(AttributeError):
        _ = b.missing


def test_covariance_params_do_not_redo_preprocessing(tmp_path):
    p = _Pipeline()
    for est in ("scm", "tyler", "scm"):
        F.run_pipeline("toy", params={"w": 15}, covariance_params={"estimator": est},
                       raw_fn=p.raw, process_fn=p.process, covariance_fn=p.cov,
                       cache_dir=tmp_path, keep="keep_full")
    assert p.n == {"raw": 1, "process": 1, "cov": 2}
