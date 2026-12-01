"""Build a private CuMesh ray-predicate experiment from the cached, installed ROCm wheel build.

Invoke with the pixal3d Python. Requires the wheel's retained build.log, hipified sources and
objects under code/whl-rocm/build/cumesh/work. No device, network or venv writes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sysconfig


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "code/whl-rocm/build/cumesh/work"
PACKAGE = Path(sysconfig.get_path("purelib")) / "cumesh"
PREDICATE = "float d = safe_divide(1.0f, rd.dot(n));"
UNCLAMPED = """float determinant = rd.dot(n);
        if (determinant == 0.0f) return 1e6f;
        float d = 1.0f / determinant;"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(destination):
    src = BUILD / "src"
    lib, = PACKAGE.glob("_cubvh.*.so")
    cached, = (src / "build").glob(f"lib.*/cumesh/{lib.name}")
    if digest(lib) != digest(cached):
        raise ValueError("the cached build and installed _cubvh differ")

    # Reuse the exact build flags and unchanged binding objects, varying only the triangle test.
    lines = (BUILD / "build.log").read_text().splitlines()
    compile_line, = (s for s in lines if " -c third_party/cubvh/src/bvh.hip " in s)
    link_line, = (s for s in lines if " -shared " in s and s.endswith("/cumesh/" + lib.name))
    compile_args = shlex.split(compile_line)
    link_args = shlex.split(link_line)
    if Path(compile_args[0]).name != "hipcc" or Path(link_args[0]).name != "g++":
        raise ValueError("unrecognized cached compiler commands")
    obj = compile_args[compile_args.index("-o") + 1]
    include = src / "third_party/cubvh/include"
    header = Path("gpu/triangle_hip.cuh")
    text = (include / header).read_text()
    if text.count(PREDICATE) != 1:
        raise ValueError("expected exactly one clamped ray-triangle denominator")

    destination.mkdir(parents=True, exist_ok=False)
    # Only this header shadows the pinned tree. Its includers use <gpu/triangle_hip.cuh>.
    (destination / header.parent).mkdir()
    (destination / header).write_text(text.replace(PREDICATE, UNCLAMPED))
    overlay = destination / "cumesh"
    overlay.mkdir()
    for path in PACKAGE.iterdir():
        if path.is_file() and path != lib:
            (overlay / path.name).symlink_to(path)
    private_obj = destination / "bvh.o"
    compile_args[compile_args.index("-o") + 1] = str(private_obj)
    compile_args.insert(1, f"-I{destination}")
    link_args[link_args.index(obj)] = str(private_obj)
    link_args[link_args.index("-o") + 1] = str(overlay / lib.name)
    with (destination / "build.log").open("w") as log:
        for cmd in (compile_args, link_args):
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, cwd=src, check=True, stdout=log, stderr=subprocess.STDOUT)
    manifest = {"stock": digest(lib), "experiment": digest(overlay / lib.name),
                "header": str(include / header), "header_sha256": digest(include / header)}
    if manifest["experiment"] == manifest["stock"]:
        raise RuntimeError("unchanged _cubvh binary")
    (destination / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new scratch directory outside the venv")
    target = parser.parse_args().destination.resolve()
    if target.is_relative_to(PACKAGE.parent):
        parser.error("use a scratch directory outside site-packages")
    print(json.dumps(build(target), indent=2))
