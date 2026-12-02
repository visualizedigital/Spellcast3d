"""Host-only ROCm coverage via scratch hub jobs. Run under the shared GPU lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import httpx

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "projects/gpu-jobs/fix-ui-evidence"
TOOLS = Path(__file__).resolve().parent
CASES = ("wave", "spill", "resume")


def prepare(run):
    root = run / "spellcast"
    code = root / "code"
    venvs = code / "venvs"
    venvs.mkdir(parents=True)
    for rel in ("tools", "models", "code/hi3d", "code/venvs/pixal3d", "code/venvs/hub"):
        (root / rel).symlink_to(ROOT / rel, target_is_directory=True)
    # app.py cleans its tmp directory at startup. Give this hub its own repo and
    # warmed flex_gemm cache, sharing only the installed weights and venv.
    pixal = code / "pixal3d"
    shutil.copytree(ROOT / "code/pixal3d", pixal, symlinks=True,
                    ignore=lambda directory, names: {".git", "__pycache__", "tmp", "MODELS", "models"}
                    if Path(directory) == ROOT / "code/pixal3d" else {"__pycache__"})
    for name in ("MODELS", "models"):
        (pixal / name).symlink_to(ROOT / "models/pixal3d", target_is_directory=True)
    shutil.copyfile(ROOT / "code/venvs/install-state.json", venvs / "install-state.json")
    shutil.copytree(ROOT / "code/spellcast", code / "spellcast", ignore=shutil.ignore_patterns("__pycache__"))
    launcher = code / "spellcast/launchers/pixal3d_server.py"
    shutil.copyfile(TOOLS / "pixal3d_mode_probe.py", launcher.with_name("pixal3d_mode_probe.py"))
    source = launcher.read_text()
    # Install observation and scoped fault injection in the copied launcher only.
    for old, new in [
        ("        self.unload()\n        needs_views", "        import pixal3d_mode_probe as probe\n"
         "        control = probe.begin(batch.batch_id, work_dir, plans, resume, spill, wave_size)\n"
         "        self.unload()\n        needs_views"),
        ("            batch.on_event(event)\n", "            batch.on_event(event)\n"
         "            probe.observed(event, batch, work_dir, control, resume)\n"),
    ]:
        if source.count(old) != 1:
            raise RuntimeError("Scratch launcher instrumentation anchor changed")
        source = source.replace(old, new)
    compile(source, str(launcher), "exec")
    launcher.write_text(source)
    return root


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def api(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    response.raise_for_status()
    return response.json()


def evidence(case, events, jid, ids):
    events = [e for e in events if e.get("batch") == jid or e.get("prop") in ids]
    batches = [e for e in events if e["kind"] == "batch"]
    assert batches and set(batches[0]["ids"]) == set(ids)
    done = {e["prop"] for e in events if e["kind"] == "prop_done"}
    assert done == set(ids) and not any(e["kind"] == "prop_failed" for e in events)
    if case == "wave":
        assert batches[0]["wave"] == 2
        assert any(e["kind"] == "part_start" and set(e["detail"]["props"]) == set(ids)
                   and (e["detail"]["wave"], e["detail"]["waves"]) == (1, 1) for e in events)
    if case == "spill":
        assert batches[0]["spill"]
        assert [e["mode"] for e in events if e["kind"] == "allocator_oom"] == ["normal", "tight"]
        assert any(e["kind"] == "prop_spilled" and e["part"] == "ss" for e in events)
    if case == "resume":
        assert len(batches) == 2 and [b["resume"] for b in batches] == [False, True]
        first, second = batches
        assert first["work"] == second["work"] and first["pid"] != second["pid"]
        assert any(e["kind"] == "interrupt" and e["pid"] == first["pid"] for e in events)
        assert any(e["kind"] == "prop_resumed" and e["pid"] == second["pid"] for e in events)
        stages = [[e["part"] for e in events if e["pid"] == b["pid"] and e["kind"] == "prop_start"] for b in batches]
        assert stages[1] == ["finish"] and "tex" in stages[0]
        return {"skipped_on_resume": stages[0], "executed_on_resume": stages[1], "work_dir": first["work"]}
    return {}


def add_prop(client, base, name):
    pid = api(client, "POST", base + "/props", json={"name": name})["id"]
    url = base + "/props/" + pid
    multi = name == "multi"
    path = ROOT / "rocm-tests" / ("parity/bunker-1536.jpg" if multi else "refs/bunker.png")
    picture = api(client, "POST", url + "/images/upload",
                  files={"file": (path.name, path.read_bytes(), "image/jpeg" if multi else "image/png")})
    if multi:
        # The tracked comparison sheet has two 640px AMD views 180 degrees apart
        # on its top row. Crop below the device label. This uses the UI's slice API.
        src = picture["images"]["chosen"]
        views = [{"src": src, "view": view, "rect": [x, 30, 640, 610]} for x, view in ((0, "front"), (640, "back"))]
        api(client, "PUT", url + "/images/views", json={"views": views})
    api(client, "PATCH", url, json={"mesh": {"settings": {"geometry": "pixal3d", "seed": 42, "resolution": 1024,
                                                          "texture_size": 2048}}})
    return pid


def run_case(client, root, run, case, launcher_port):
    api(client, "PATCH", "/api/settings", json={"ports": {"pixal3d": launcher_port},
        "pixal3d": {"allow_spill": case == "spill", "wave_size": 2 if case == "wave" else 1}})
    project = api(client, "POST", "/api/projects", json={"name": "Evidence-" + case})["id"]
    base = "/api/projects/" + project
    ids = [add_prop(client, base, name) for name in (["multi", "bunker"] if case == "wave" else ["bunker"])]
    (run / "case.json").write_text(json.dumps({"case": case, "ids": ids}))
    jid = api(client, "POST", "/api/jobs", json={"project": project, "stage": "mesh", "prop_ids": ids,
                                                "params": {"textured": True}})["id"]
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        status = api(client, "GET", "/api/jobs/" + jid)
        if status["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(1)
    else:
        api(client, "POST", f"/api/jobs/{jid}/cancel")
        raise TimeoutError(jid)
    (run / f"{case}-job.json").write_text(json.dumps(status, indent=2))
    assert status["status"] == "done" and not status["errors"], status
    assert all(status["props"][pid]["state"] == "done" for pid in ids)
    props = {p["id"]: p for p in api(client, "GET", base)["props"]}
    results = []
    for pid in ids:
        mesh = props[pid]["mesh"]
        assert mesh["geometry"] == "pixal3d" and mesh["textured"]
        if case == "wave" and pid == ids[0]:
            assert (mesh["stats"]["mode"], mesh["stats"]["views"]) == ("multi", 2), mesh
        rel = f"props/{pid}/{mesh['glb']}"
        path = root / "projects" / project / rel
        subprocess.run([str(ROOT / "code/venvs/pixal3d/bin/python"), str(TOOLS / "run_pixal3d_batch.py"),
                        "--check-glb", str(path)], check=True)
        response = client.get(f"/files/{project}/{rel}")
        response.raise_for_status()
        digest = hashlib.sha256(response.content).hexdigest()
        with path.open("rb") as f:
            assert digest == hashlib.file_digest(f, "sha256").hexdigest()
        results.append({"id": pid, "path": str(path), "sha256": digest, "stats": mesh["stats"]})
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    return {"job": jid, "items": results, **evidence(case, events, jid, ids)}


def selected_cases(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="Run one case (default: all three)")
    case = parser.parse_args(argv).case
    return (case,) if case else CASES


def main():
    cases = selected_cases()
    if not __debug__:
        raise RuntimeError("Run the acceptance driver with assertions enabled")
    JOB.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="modes-", dir=JOB))
    root = prepare(run)
    print(run, flush=True)
    revs = {p: subprocess.check_output(["git", "-C", str(ROOT / p), "rev-parse", "HEAD"], text=True).strip()
            for p in (".", "code/pixal3d")}
    hub_port, launcher_port = port(), port()
    while launcher_port == hub_port:
        launcher_port = port()
    env = dict(os.environ, HF_HUB_OFFLINE="1", SPELLCAST_NO_BROWSER="1", SPELLCAST_MODE_JOB=str(run),
               PYTHONUNBUFFERED="1")
    dirty = {p: subprocess.check_output(["git", "-C", str(ROOT / p), "status", "--short"], text=True).splitlines()
             for p in revs}
    results = {"revisions": revs, "working_tree_changes": dirty, "cases": {}, "errors": {}}
    with (run / "hub.log").open("w") as log, httpx.Client(base_url=f"http://127.0.0.1:{hub_port}",
                                                         timeout=120, trust_env=False) as client:
        hub = subprocess.Popen([sys.executable, "-m", "spellcast", "--no-install", "--port", str(hub_port)],
                               cwd=root / "code", env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if hub.poll() is not None:
                    raise RuntimeError(f"Hub exited {hub.returncode}: {run / 'hub.log'}")
                try:
                    client.get("/").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(.25)
            status = api(client, "GET", "/api/status")
            assert status["gpu"]["arch"] == "gfx1201" and status["tools"]["pixal3d"]["installed"], status
            for case in cases:
                try:
                    if case == "wave" and not status["multiview"]["available"]:
                        raise RuntimeError("The pinned multi-view files are missing")
                    results["cases"][case] = run_case(client, root, run, case, launcher_port)
                except Exception as exc:
                    results["errors"][case] = repr(exc)
                print(case, results["errors"].get(case, "complete"), flush=True)
                (run / "result.json").write_text(json.dumps(results, indent=2) + "\n")
        finally:
            hub.terminate()
            try:
                hub.wait(60)
            except subprocess.TimeoutExpired:
                sys.path.insert(0, str(ROOT / "code"))
                from spellcast.procman import kill_tree
                kill_tree(hub.pid)
                hub.wait(15)
    if results["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
