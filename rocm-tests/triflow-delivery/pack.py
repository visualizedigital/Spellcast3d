"""Build the contributor attachment from pinned Git blobs, including nested gitlinks."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
REVISION = "6ff913142504fd3928aeaf876c761083408db056"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def add_tree(archive, repo, revision, prefix, manifest):
    assert git(repo, "rev-parse", "HEAD").decode().strip() == revision, repo
    manifest[prefix.rstrip("/") or "."] = revision
    for record in git(repo, "ls-tree", "-rz", revision).split(b"\0"):
        if not record:
            continue
        meta, name = record.split(b"\t", 1)
        mode, kind, sha = meta.decode().split()
        path = os.fsdecode(name)
        if kind == "commit":
            add_tree(archive, repo / path, sha, prefix + path + "/", manifest)
            continue
        data = git(repo, "cat-file", "blob", sha)
        entry = tarfile.TarInfo("triflow/" + prefix + path)
        entry.mode = int(mode, 8) & 0o777
        if mode == "120000":
            entry.type = tarfile.SYMTYPE
            entry.linkname = os.fsdecode(data)
            archive.addfile(entry)
        else:
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))


def pack(repo, destination):
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"triflow-{REVISION}.tar.gz"
    manifest = {}
    with tempfile.TemporaryFile(dir=destination) as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as gz:
            with tarfile.open(mode="w|", fileobj=gz) as archive:
                add_tree(archive, repo, REVISION, "", manifest)
        raw.seek(0)
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        with target.open("wb") as f:
            shutil.copyfileobj(raw, f)
    return {"file": target.name, "bytes": target.stat().st_size, "sha256": digest, "revisions": manifest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    print(json.dumps(pack(args.checkout, HERE / "payload"), indent=2))
