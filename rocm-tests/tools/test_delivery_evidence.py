"""Verify the staged TriFlow attachment and nvdiffrast's patched sources without hardware or remotes."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "rocm-tests/triflow-delivery"
NVDR = ROOT / "code/release/wheels-rocm/nvdiffrast"
sys.path.insert(0, str(NVDR))
from check_notices import check


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def test_triflow_attachment_matches_git_blobs_and_four_nested_pins():
    manifest = json.loads((DELIVERY / "manifest.json").read_text())
    root = Path(os.environ.get("TRIFLOW_DELIVERY_CHECKOUT", ROOT / "code/triflow"))
    pin = git(ROOT, "rev-parse", "HEAD:code/triflow").decode().strip()
    assert manifest["revisions"]["."] == pin
    assert manifest["file"] == f"triflow-{pin}.tar.gz"
    assert git(root, "bundle", "list-heads", DELIVERY / "documentation.bundle").decode().splitlines() == [
        f"{pin} refs/heads/rocm"
    ]
    cover = (DELIVERY / "cover-note.md").read_text()
    assert pin in cover and manifest["sha256"] in cover
    assert manifest["file"] in (DELIVERY / "README.md").read_text()
    archive = DELIVERY / "payload" / manifest["file"]
    expected = {}
    assert len(manifest["revisions"]) == 5
    for prefix, rev in manifest["revisions"].items():
        src = root / prefix
        assert git(src, "rev-parse", "HEAD").decode().strip() == rev
        for line in git(src, "ls-tree", "-rz", rev).split(b"\0"):
            if not line:
                continue
            meta, name = line.split(b"\t", 1)
            name = str(Path(prefix) / os.fsdecode(name))
            mode, kind, sha = meta.decode().split()
            if kind == "commit":
                assert manifest["revisions"][name] == sha
            else:
                expected["triflow/" + name] = (int(mode, 8) & 0o777, sha)
    with archive.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["sha256"]
        assert f.tell() == manifest["bytes"]
    with tarfile.open(archive) as tar:
        for entry in tar:
            mode, sha = expected.pop(entry.name)
            assert entry.mode == mode
            data = os.fsencode(entry.linkname) if entry.issym() else tar.extractfile(entry).read()
            assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == sha
            if entry.name == "triflow/CHANGES.md":
                assert data == (DELIVERY / "CHANGES.md").read_bytes()
    assert not expected


def test_nvdiffrast_patch_and_wheel(tmp_path):
    upstream = ROOT / "code/whl-rocm/build/nvdiffrast/base"
    revision = "933724c7d81c58f0231cb5d5e8bc70024ac01b29"
    wheel, = (ROOT / "code/whl-rocm").glob("nvdiffrast-*.whl")
    # A clean tree of exactly the pinned source paths used by the build, with its own writable files.
    paths = ["csrc", "nvdiffrast", "setup.py", "pyproject.toml", "LICENSE.txt", "MANIFEST.in", "README.md"]
    with tarfile.open(fileobj=io.BytesIO(git(upstream, "archive", revision, *paths))) as archive:
        archive.extractall(tmp_path, filter="data")
    # --no-index applies only to this temporary, non-checkout work tree.
    subprocess.run(["git", "apply", "--no-index", str(NVDR / "nvdiffrast-rocm.patch")], cwd=tmp_path, check=True)
    (tmp_path / ".git").write_text("gitdir: " + str((upstream / ".git").resolve()) + "\n")
    check(tmp_path, revision, wheel)
    bogus = tmp_path / "bad.whl"
    with ZipFile(bogus, "w") as test_wheel:
        test_wheel.writestr("nvdiffrast.dist-info/licenses/LICENSE.txt", b"truncated")
    with pytest.raises(ValueError, match="Wheel licence"):
        check(tmp_path, revision, bogus)
    (tmp_path / "csrc/common/hipraster/impl/Util.inl").write_text("// Copyright only\n")
    with pytest.raises(ValueError, match="Original notice"):
        check(tmp_path, revision)
