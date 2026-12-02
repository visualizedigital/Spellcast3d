"""CPU checks for the remote header and the active Qwen engine's two stage settings."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest
import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from spellcast import gpu, server
from spellcast.adapters import qwen
from spellcast.projects import ProjectStore
from spellcast.settings import SettingsStore


def app(tmp, adapters, card):
    return server.create_app(adapters=adapters, settings=SettingsStore(user_file=tmp / "settings.json"),
                             logs_dir=tmp / "logs", store=ProjectStore(tmp / "projects"),
                             gpu_probe=lambda: card, allow_remote=True)


@pytest.mark.parametrize("vendor,fast", [("amd", False), ("nvidia", True)])
def test_qwen_status_and_cross_stage_restart(tmp_path, vendor, fast):
    card = gpu.GpuInfo(0, "fixture", 12.0, 16000, None, "fixture", vendor=vendor)
    adapter = qwen.QwenAdapter()
    adapter._gpu = card
    with TestClient(app(tmp_path, {"qwen": adapter}, card), base_url="http://artist.test") as client:
        status = client.get("/api/status")
        status.raise_for_status()
        assert status.json()["qwen_fast_matmul"] is fast
    saved = {"qwen": {"int8_matmul": True, "int8_matmul_omnitexture": True}}
    with patch.object(qwen, "_matmul", "mmq"):
        for stage in ("images", "omnitexture"):
            assert adapter._matmul_arg(saved, stage) == ("int8" if fast else "mmq")
            assert adapter.serves({"stage": stage}, saved) is (not fast)


def test_remote_source_header(tmp_path):
    from playwright.sync_api import sync_playwright

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        srv = uvicorn.Server(uvicorn.Config(app(tmp_path, {}, None), log_level="error"))
        thread = threading.Thread(target=srv.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=os.environ.get("TEST_CHROMIUM"), args=[
                    "--disable-gpu", "--no-proxy-server", "--host-resolver-rules=MAP artist.test 127.0.0.1"])
                page = browser.new_page()
                page.goto(f"http://artist.test:{port}/")
                link = page.locator('header').get_by_role("link", name="Source code")
                link.wait_for(state="visible")
                sha = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
                assert link.get_attribute("href") == f"https://github.com/visualizedigital/Spellcast3d/tree/{sha}"
                browser.close()
        finally:
            srv.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


def test_source_tree_resolves_pinned_submodules_from_clean_local_client(tmp_path):
    # Private local clones: exercise the graph an immutable /tree/<sha> identifies
    # while publication of the final commits is deferred to the owner.
    seen = []

    def checkout(repo, dest, sha):
        subprocess.run(["git", "clone", "-q", "--local", "--no-checkout", str(repo), str(dest)], check=True)
        listing = subprocess.check_output(["git", "-C", dest, "ls-tree", "-rz", sha])
        for entry in listing.split(b"\0"):
            if entry.startswith(b"160000 commit "):
                meta, path = entry.decode().split("\t", 1)
                clone = dest / path
                clone.parent.mkdir(parents=True, exist_ok=True)
                nested = repo / path
                if not (nested / ".git").exists():
                    # Only initialized sources can verify their exact objects offline.
                    raise AssertionError(f"Missing local source for {nested}")
                seen.append(nested.relative_to(ROOT).as_posix())
                checkout(nested, clone, meta.split()[2])

    revision = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    checkout(ROOT, tmp_path / "client", revision)
    assert "code/pixal3d" in seen and "code/triflow/third_party/TRELLIS/trellis/representations/mesh/flexicubes" in seen


def test_mode_job_inputs_follow_hub_routes(tmp_path):
    from pixal3d_mode_job import add_prop

    with TestClient(app(tmp_path, {}, None), base_url="http://artist.test") as client:
        pid = client.post("/api/projects", json={"name": "CPU evidence"}).json()["id"]
        base = "/api/projects/" + pid
        ids = [add_prop(client, base, name) for name in ("multi", "bunker")]
        props = {p["id"]: p for p in client.get(base).json()["props"]}
        assert [v["view"] for v in props[ids[0]]["images"]["views"]] == ["front", "back"]
        assert props[ids[1]]["images"]["chosen"]
        assert all(props[i]["mesh"]["settings"]["seed"] == 42 for i in ids)
