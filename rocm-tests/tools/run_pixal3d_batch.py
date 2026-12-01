"""Drive Pixal3D's launcher as the hub does (adapters/pixal3d.py launch_spec + _start), outside the hub: one prop.
Runs in the hub venv. usage: run_pixal3d_batch.py <image> <name> <geometry hi3d|pixal3d> [resolution] [port]"""
import json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from spellcast import gpu, paths
image, name, geometry = sys.argv[1:4]
resolution = int(sys.argv[4]) if len(sys.argv) > 4 else 1536
port = int(sys.argv[5]) if len(sys.argv) > 5 else 7861
proj = paths.PROJECTS / "rocm-test" / name; (proj / "mesh").mkdir(parents=True, exist_ok=True)
src = proj / ("reference" + Path(image).suffix); shutil.copyfile(image, src)
work = paths.PROJECTS / "rocm-test" / "temp" / f"mesh-{name}"; work.mkdir(parents=True, exist_ok=True)
argv = [str(paths.venv_python(paths.PIXAL3D)), str(paths.LAUNCHERS / "pixal3d_server.py"), "--repo", str(paths.PIXAL3D_DIR),
        "--port", str(port), "--attn-backend", "flash_attn", "--sage", "auto", "--int8", "auto", "--coarse-exact", "on",
        "--projects-root", str(paths.PROJECTS)]
env = paths.clean_env(paths.PIXAL3D, extra=gpu.pixal3d_card_env(gpu.primary_gpu()))
profile = os.environ.get("PYSPY_OUT")      # profile the launcher with py-spy (it must start the process: no ptrace)
if profile:
    argv = [str(Path(sys.executable).with_name("py-spy")), "record", "--rate", "40", "--format", "raw",
            "--nonblocking", "--idle", "-o", profile, "--"] + argv
log = open(proj / "launcher.log", "w")
proc = subprocess.Popen(argv, cwd=paths.PIXAL3D_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
base = f"http://127.0.0.1:{port}"; t0 = time.time()
try:
    with httpx.Client(timeout=30) as c:
        while True:
            if proc.poll() is not None: sys.exit(f"launcher exited {proc.returncode}; see {proj/'launcher.log'}")
            try:
                if c.get(f"{base}/spellcast/health").json().get("ready"): break
            except Exception: pass
            time.sleep(3)
        print(f"ready after {time.time()-t0:.0f} s", flush=True)
        out = proj / "mesh" / "mesh.glb"
        item = {"id": name, "image_path": str(src), "out_path": str(out), "seed": 42, "resolution": resolution,
                "decimation_target": 300_000, "texture_size": 4096, "views": None, "views_dir": None,
                "geometry": geometry, "textured": True}
        bid = uuid.uuid4().hex[:8]
        r = c.post(f"{base}/spellcast/batch", json={"batch_id": bid, "work_dir": str(work), "wave_size": 0,
                                                    "resume": False, "spill": False, "items": [item]}, timeout=120)
        print("batch", r.status_code, r.text[:300], flush=True); t1 = time.time(); last = None
        while True:
            st = c.get(f"{base}/spellcast/batch/{bid}").json()
            p = (st.get("items") or [{}])[0] if isinstance(st.get("items"), list) else st
            line = json.dumps({k: p.get(k) for k in ("state", "part", "label", "error") if k in p})[:240]
            if line != last: print(f"{time.time()-t1:6.0f}s {line}", flush=True); last = line
            if st.get("done") or st.get("state") in ("done", "failed", "cancelled", "ended"):
                print(json.dumps(st)[:3000], flush=True); break
            time.sleep(5)
        print(f"total {time.time()-t1:.0f} s; glb exists {out.exists()}", flush=True)
finally:
    if profile:     # py-spy writes its file on Ctrl-C only (SIGTERM loses it); it then stops the launcher itself
        import signal
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(120)
        except subprocess.TimeoutExpired:
            pass
        subprocess.run(["pkill", "-f", f"pixal3d_server.py .*--port {port}"])
    proc.terminate(); proc.wait(30); log.close()
