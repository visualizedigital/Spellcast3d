"""Exercise the Linux texturing routes against a new scratch hub and the checkout's installed tools."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time

import httpx
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "projects/gpu-jobs/texturing"
REF = ROOT / "rocm-tests/refs/bunker.png"
MESH = ROOT / "projects/rocm-test/bunker-1536/mesh/mesh.glb"
CHECKPOINT = "sd_xl_turbo_1.0_fp16.safetensors"


def ports(names):
    sockets = []
    try:
        for _ in names:
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
        return {name: sock.getsockname()[1] for name, sock in zip(names, sockets)}
    finally:
        for sock in sockets:
            sock.close()


def setup(run, mode, env):
    code = run / "code"
    venvs = code / "venvs"
    venvs.mkdir(parents=True)
    shutil.copytree(ROOT / "code/spellcast", code / "spellcast", ignore=shutil.ignore_patterns("__pycache__"))
    (run / "tools").mkdir()
    (run / "tools/python").symlink_to(ROOT / "tools/python", target_is_directory=True)
    (run / "models").mkdir()
    backend = "forge" if mode == "forge" else "qwen"
    (run / "spellcast3d-config.ini").write_text(f"[image generator]\nbackend = {backend}\n")
    sources = {"hub": ROOT / "code/venvs/hub"}
    entries = {}
    if mode == "forge":
        shutil.copytree(ROOT / "code/forge", code / "forge", ignore=shutil.ignore_patterns(".git", "__pycache__"))
        shutil.copyfile(ROOT / "code/install.py", code / "install.py")
        (code / "whl-rocm").symlink_to(ROOT / "code/whl-rocm", target_is_directory=True)
        (venvs / "forge").symlink_to(ROOT / "code/venvs/forge", target_is_directory=True)
        # This venv belongs to the Forge job. Attach the shared hub only after installation.
        with (run / "forge-install.log").open("w") as log:
            install = subprocess.run([run / "tools/python/bin/python3", code / "install.py", "--only", "forge", "--yes"],
                                     cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        if install.returncode:
            raise RuntimeError(f"Forge installer exited {install.returncode}; see {log.name}")
        entries = json.loads((venvs / "install-state.json").read_text())
        assert entries["forge"]["status"] == "installed", entries
        (run / "models/checkpoints").mkdir(exist_ok=True)
        (run / "models/checkpoints" / CHECKPOINT).symlink_to(JOB / "checkpoints" / CHECKPOINT)
        assert (run / "models/checkpoints" / CHECKPOINT).is_file()
    else:
        sources["imesh"] = JOB / "imesh"
        (code / "instant-meshes").symlink_to(ROOT / "code/instant-meshes", target_is_directory=True)
    if mode == "texture":
        sources.update(qwen=ROOT / "code/venvs/qwen", pixal3d=ROOT / "code/venvs/pixal3d")
        (code / "release").mkdir()
        (code / "release/engine").symlink_to(ROOT / "code/release/engine", target_is_directory=True)
        (run / "models/qwen-image").symlink_to(ROOT / "models/qwen-image", target_is_directory=True)
        (code / "pixal3d").symlink_to(ROOT / "code/pixal3d", target_is_directory=True)
    for name, source in sources.items():
        if not (source / "bin/python").is_file():
            raise FileNotFoundError(f"{name} venv missing at {source}")
        (venvs / name).symlink_to(source, target_is_directory=True)
        entries[name] = {"status": "installed"}
    (venvs / "install-state.json").write_text(json.dumps(entries))
    chosen_ports = ports(["hub", "imesh", "pixal3d", "qwen", "forge", "lato2", "triflow"])
    (code / "settings.json").write_text(json.dumps({"ports": chosen_ports, "imesh": {"threads": 4}}))
    return chosen_ports


def call(client, method, route, **kwargs):
    reply = client.request(method, route, **kwargs)
    if reply.is_error:
        raise RuntimeError(f"{route} HTTP {reply.status_code}: {reply.text[:1600]}")
    return reply.json()


def stage(client, project, pid, name, params, report):
    began = time.monotonic()
    queued = call(client, "POST", "/api/jobs", json={"project": project, "stage": name, "prop_ids": [pid],
                                                      "params": params})
    last = None
    while time.monotonic() - began < 3600:
        job = call(client, "GET", "/api/jobs/" + queued["id"])
        status = (job["status"], job.get("message"))
        if status != last:
            print(name, *status, flush=True)
            last = status
        if status[0] in ("done", "cancelled", "error"):
            report["jobs"].append(dict(id=job["id"], stage=name, wall_s=round(time.monotonic()-began, 2),
                                       errors=job.get("errors"), warnings=job.get("warnings")))
            if status[0] != "done" or job.get("errors") or job.get("warnings"):
                raise RuntimeError(json.dumps(job))
            data = call(client, "GET", f"/api/projects/{project}")
            return next(p for p in data["props"] if p["id"] == pid)
        time.sleep(1)
    raise TimeoutError(name)


def check_glb(path):
    with path.open("rb") as f:
        magic, version, size, json_len, tag = struct.unpack("<4sIII4s", f.read(20))
        assert (magic, version, size, tag) == (b"glTF", 2, path.stat().st_size, b"JSON")
        data = json.loads(f.read(json_len))
        assert data["meshes"] and data["images"] and data["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
        f.seek(0)
        return hashlib.file_digest(f, "sha256").hexdigest()


def exercise(client, run, mode, report):
    status = call(client, "GET", "/api/status")
    report["gpu"] = status["gpu"]
    if mode == "cpu":
        report["gpu_probe"] = "phase2 fixture; only CPU tools are installed"
    if mode != "cpu":
        assert status["gpu"]["arch"] == "gfx1201", status["gpu"]
        tool = "qwen" if mode == "texture" else "forge"
        assert status["tools"][tool]["supported"], status["tools"][tool]
    name = call(client, "POST", "/api/projects", json={"name": "Bunker"})["id"]
    project = f"/api/projects/{name}"
    pid = call(client, "POST", project + "/props", json={"name": "Bunker"})["id"]
    url = f"{project}/props/{pid}"
    folder = run / "projects" / name / "props" / pid
    report.update(project=name, prop=pid)

    if mode == "forge":
        params = dict(prompt="a weathered concrete bunker, isolated game prop", checkpoint=CHECKPOINT,
                      seed=42, steps=4, cfg_scale=1, width=512, height=512, sampler="Euler")
        report["checkpoint"] = CHECKPOINT
        new = stage(client, name, pid, "images", params, report)
        for method in ("txt2img", "img2img"):
            if method == "img2img":
                new = stage(client, name, pid, "images", {**params, "from_viewport": new["images"]["chosen"]}, report)
            image = folder / new["images"]["chosen"]
            with Image.open(image) as im:
                assert im.size == (512, 512) and max(ImageStat.Stat(im.convert("RGB")).stddev) > 2
            shutil.copyfile(image, run / f"{method}.png")
            report[method] = {"path": new["images"]["chosen"], "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
        assert len(new["images"]["candidates"]) == 2
        assert report["txt2img"]["sha256"] != report["img2img"]["sha256"]
        return

    with MESH.open("rb") as mesh:
        prop = call(client, "POST", url + "/mesh/import", files={"files": ("bunker.glb", mesh, "model/gltf-binary")})
    high = prop["mesh"]["glb"]
    with REF.open("rb") as image:
        prop = call(client, "POST", url + "/images/upload", files={"file": (REF.name, image, "image/png")})
    reference = prop["images"]["chosen"]
    assert (folder / reference).read_bytes() == REF.read_bytes() and prop["mesh"]["glb"] == high
    report["reference"] = reference
    call(client, "PATCH", url, json={"retopo": {"settings": {"method": "imesh", "sizes": [2]}},
                                     "omnitexture": {"settings": {"chosen": True, "detail": "detailed"}}})
    if mode == "texture":
        prop = stage(client, name, pid, "omnitexture", {"seed": 42}, report)
        omni = prop["omnitexture"]
        stats = omni["stats"]
        assert stats["model"] == "turbo" and stats["albedo"] == "painting" and not stats.get("warning"), stats
        assert len(omni["views"]) == len(omni["projected"]) == 8, omni
        assert all((folder / p).is_file() for p in omni["views"] + omni["projected"])
        assert stats.get("detail_seconds", 0) > 0 and len(omni["steps"]) >= 2, omni
        assert any(folder.glob("omnitexture/**/detailed.png")), omni
        requests = [json.loads(p.read_text()) for p in folder.glob("omnitexture/**/request.json")]
        assert requests and all(f"picture 2: prop: {reference}" in q["pictures"] for q in requests), requests
        high = omni["glb"]
        report.update(omnitexture=str(folder / high), omni_stats=stats)
    prop = stage(client, name, pid, "retopo", {}, report)
    assert prop["retopo"]["stats"]["has_uv"], prop["retopo"]
    prop = stage(client, name, pid, "projection", {"texture_size": 1024, "quality": 2}, report)
    baked = prop["projection"]
    assert baked["source_mesh"] == high and not baked["stale"] and baked["maps"], baked
    report.update(baked=str(folder / baked["glb"]), bake_stats=baked["stats"])
    for fmt in ("glb", "fbx", "obj"):
        saved = call(client, "POST", url + "/export", json={"stage": "projection", "format": fmt})
        dest = Path(saved["folder_path"])
        files = [dest / f for f in saved["files"]]
        assert dest.is_relative_to(run) and all(p.is_file() and p.stat().st_size for p in files)
        artifact = next(p for p in files if p.suffix.lower() == f".{fmt}")
        report[fmt] = str(artifact)
        if fmt == "glb":
            report["sha256"] = check_glb(artifact)
            assert report["sha256"] == check_glb(folder / baked["glb"])


def main(mode, run=None):
    run = run or Path(tempfile.mkdtemp(prefix=mode + "-", dir=JOB))
    print("Output", run, flush=True)
    env = dict(os.environ, SPELLCAST_NO_BROWSER="1", SPELLCAST_NO_EXPLORER="1", HF_HUB_OFFLINE="1",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    env.pop("SPELLCAST_CONFIG", None)
    env.pop("PYTHONPATH", None)
    if mode == "cpu":
        env["PATH"] = str(ROOT / "projects/gpu-jobs/phase2/probe") + ":" + env["PATH"]
    chosen = setup(run, mode, env)
    report = {"jobs": [], "mode": mode, "output": str(run)}
    with (run / "hub.log").open("w") as log:
        hub = subprocess.Popen([ROOT / "code/venvs/hub/bin/python", "-m", "spellcast", "--no-install", "--port", str(chosen["hub"])],
                               env=env, cwd=run / "code", stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{chosen['hub']}", trust_env=False, timeout=300) as client:
                for _ in range(160):
                    if hub.poll() is not None:
                        raise RuntimeError(f"hub exited {hub.returncode}; see {log.name}")
                    try:
                        if client.get("/").is_success:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.25)
                else:
                    raise TimeoutError("hub startup")
                exercise(client, run, mode, report)
                report["ok"] = True
        finally:
            if hub.poll() is None:
                hub.terminate()
                try:
                    hub.wait(45)
                except subprocess.TimeoutExpired:
                    os.killpg(hub.pid, signal.SIGKILL)
                    hub.wait()
            (run / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["forge", "texture", "cpu"])
    parser.add_argument("--run", type=Path, help="a new scratch directory inside projects/gpu-jobs/texturing")
    args = parser.parse_args()
    if args.run and (args.run.resolve().parent != JOB or (args.run / "code").exists()):
        parser.error("--run must be a new scratch directory directly under the job folder")
    main(args.mode, args.run)
