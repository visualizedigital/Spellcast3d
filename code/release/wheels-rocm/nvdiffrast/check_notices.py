"""Check the HIP raster source notices and the distribution licence against the pinned Git blobs."""
import argparse
from pathlib import Path
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def check(repo, revision, wheel=None):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])

    upstream_license = git("show", revision + ":LICENSE.txt")
    if (HERE / "LICENSE.txt").read_bytes() != upstream_license:
        raise ValueError("Licence beside the patch differs from the pinned licence")
    cuda = "csrc/common/cudaraster/"
    files = git("ls-tree", "-r", "--name-only", revision, cuda).decode().splitlines()
    for name in files:
        notice = git("show", revision + ":" + name).split(b"\n\n", 1)[0]
        copied = repo / name.replace(cuda, "csrc/common/hipraster/")
        if copied.suffix == ".cu":
            copied = copied.with_suffix(".hip")
        if not notice.startswith(b"// Copyright") or notice not in copied.read_bytes():
            raise ValueError(f"Original notice missing from {copied.name}")
    if not files:
        raise ValueError("Pinned raster sources missing")
    if wheel:
        with ZipFile(wheel) as archive:
            paths = [n for n in archive.namelist() if ".dist-info/" in n and n.endswith("/LICENSE.txt")]
            if len(paths) != 1 or archive.read(paths[0]) != upstream_license:
                raise ValueError("Wheel licence differs from the pinned licence")
    print(f"Checked {len(files)} copied notices and the pinned licence" + (" in the wheel" if wheel else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    check(args.repo, args.revision, args.wheel)
