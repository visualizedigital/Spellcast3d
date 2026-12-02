"""Drive the Pixal3D launcher with a fresh output and work folder. Run in the hub venv."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import uuid

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from spellcast import paths, procman
from spellcast.adapters.pixal3d import Pixal3DAdapter


def parse_glb(path):
    """Read the actual embedded mesh through trimesh in the Pixal3D venv (CPU only)."""
    import numpy as np
    import trimesh

    with path.open("rb") as file:
        if struct.unpack("<4sII", file.read(12)) != (b"glTF", 2, path.stat().st_size):
            raise ValueError(f"{path}: invalid GLB header or truncated file")
        file.seek(0)
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    scene = trimesh.load_scene(path, process=False)
    if not scene.graph.nodes_geometry:
        raise ValueError(f"{path}: empty scene")
    for mesh in scene.geometry.values():
        if (not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all()
                or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices)):
            raise ValueError(f"{path}: invalid triangle mesh")
    print(f"{path} {path.stat().st_size} bytes sha256 {digest}", flush=True)


def submit(client, body):
    for item in body["items"]:
        path = Path(item["out_path"])
        if os.path.lexists(path):
            raise FileExistsError(f"Output already exists before submission: {path}")
    response = client.post("/spellcast/batch", json=body, timeout=120)
    response.raise_for_status()


def validate_result(status, items):
    if status["state"] != "done" or status.get("error"):
        raise RuntimeError(f"Batch did not succeed: {status}")
    for item in items:
        entry = status["items"].get(item["id"])
        if not entry or entry.get("state") != "done" or entry.get("error"):
            raise RuntimeError(f"Item {item['id']} did not succeed: {entry}")
        subprocess.run([str(paths.venv_python(paths.PIXAL3D)), __file__, "--check-glb", item["out_path"]], check=True)


def run(args):
    name = args.name
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Use one filename component for the prop name")
    root = paths.PROJECTS / "rocm-test"
    root.mkdir(parents=True, exist_ok=True)
    attempt = args.attempt_dir or Path(tempfile.mkdtemp(prefix=name + "-", dir=root))
    attempt = attempt.resolve()
    if not attempt.is_relative_to(paths.PROJECTS):
        raise ValueError("Attempt must be under the launcher's projects root")
    attempt.mkdir(parents=True, exist_ok=True)
    (attempt / "mesh").mkdir()  # caller may have reserved the attempt and opened its console log
    src = attempt / ("reference" + args.image.suffix)
    shutil.copyfile(args.image, src)
    item = {"id": name, "image_path": str(src), "out_path": str(attempt / "mesh/mesh.glb"), "seed": 42,
            "resolution": args.resolution, "decimation_target": 300_000, "texture_size": 4096,
            "geometry": args.geometry, "textured": True}
    bid = uuid.uuid4().hex
    body = {"batch_id": bid, "work_dir": str(root / "temp" / f"mesh-{bid}"), "items": [item],
            "wave_size": 0, "resume": False, "spill": False}
    spec = Pixal3DAdapter().launch_spec(args.port, {})
    argv = spec.argv
    profile = os.environ.get("PYSPY_OUT")
    if profile:
        argv = [str(Path(sys.executable).with_name("py-spy")), "record", "--rate", "40", "--format", "raw",
                "--nonblocking", "--idle", "-o", profile, "--", *argv]
    start = time.monotonic()
    print(f"Attempt {attempt}", flush=True)
    with (attempt / "launcher.log").open("x") as log, httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}", timeout=30, trust_env=False) as client:
        # Refuse an occupied port before starting our child (including another ready launcher).
        if not procman.port_is_free(args.port):
            raise RuntimeError(f"Port {args.port} is occupied")
        proc = subprocess.Popen(argv, cwd=spec.cwd, env=spec.env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            while time.monotonic() - start < 300:
                if proc.poll() is not None:
                    raise RuntimeError(f"Launcher exited {proc.returncode}: {attempt / 'launcher.log'}")
                try:
                    response = client.get("/spellcast/health")
                    response.raise_for_status()
                    if response.json().get("ready"):
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Launcher did not become ready")
            submit(client, body)
            last = None
            while time.monotonic() - start < 3600:
                response = client.get(f"/spellcast/batch/{bid}")
                response.raise_for_status()
                status = response.json()
                if status.get("batch_id") != bid:
                    raise RuntimeError(f"Unexpected batch id: {status}")
                if status["state"] != "running":
                    print(json.dumps(status), flush=True)
                    (attempt / "result.json").write_text(json.dumps(status, indent=2) + "\n")
                    validate_result(status, [item])
                    return
                current = status["items"][name]["part"]
                if current != last:
                    print(f"{time.monotonic() - start:.1f}s {current}", flush=True)
                    last = current
                time.sleep(2)
            raise TimeoutError(f"Batch {bid} exceeded one hour")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT if profile else signal.SIGTERM)
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check-glb"]:
        parse_glb(Path(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("image", type=Path)
        parser.add_argument("name")
        parser.add_argument("geometry", choices=("hi3d", "pixal3d"))
        parser.add_argument("resolution", type=int, nargs="?", default=1536)
        parser.add_argument("port", type=int, nargs="?", default=7861)
        parser.add_argument("--attempt-dir", type=Path)
        run(parser.parse_args())
