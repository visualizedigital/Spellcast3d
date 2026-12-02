"""Run the batch evidence checks in a process so false success is visible as exit status."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class BatchProof(unittest.TestCase):
    def verdict(self, case):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, __file__, case, tmp], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            return result.stderr

    def test_failed_second_item(self):
        self.assertIn("Item second did not succeed", self.verdict("failed"))

    def test_cancelled_batch(self):
        self.assertIn("Batch did not succeed", self.verdict("cancelled"))

    def test_stale_glb(self):
        self.assertIn("Output already exists before submission", self.verdict("stale"))

    def test_error_response(self):
        self.assertIn("503 Service Unavailable", self.verdict("http"))

    def test_invalid_glb(self):
        self.assertIn("invalid GLB header", self.verdict("malformed"))

    def test_shell_propagates_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "rocm-tests/tools"
            tools.mkdir(parents=True)
            script = tools / "amd_runs.sh"
            shutil.copy(HERE / script.name, script)
            python = root / "code/venvs/hub/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text("#!/bin/sh\nexit 23\n")
            python.chmod(0o755)
            self.assertEqual(subprocess.run(["bash", script], capture_output=True).returncode, 23)


def fixture(case, tmp):
    from types import SimpleNamespace
    from unittest.mock import patch

    import httpx
    import run_pixal3d_batch as runner

    root = Path(tmp)
    image = root / "image.png"
    image.touch()
    args = SimpleNamespace(image=image, name="second", geometry="pixal3d", resolution=1024,
                           port=7861, attempt_dir=root / "attempt")
    output = args.attempt_dir / "mesh/mesh.glb"
    bid = None

    def receive(request):
        nonlocal bid
        if request.url.path.endswith("/health"):
            if case == "stale":
                output.write_bytes(b"glTF" + bytes(16))
            return httpx.Response(200, json={"ready": True})
        if request.method == "POST":
            if case == "stale":
                raise AssertionError("stale output was submitted")
            bid = json.loads(request.content)["batch_id"]
            return httpx.Response(503 if case == "http" else 200, json={})
        if case == "malformed":
            output.write_bytes(bytes(32))
        return httpx.Response(200, json={"batch_id": bid, "state": "cancelled" if case == "cancelled" else "done",
                              "items": {"first": {"state": "done"},
                                        "second": {"state": "failed" if case == "failed" else "done"}}})

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(receive))
    spec = SimpleNamespace(argv=[sys.executable, "-c", "import time; time.sleep(60)"], cwd=root, env=None)
    with patch.object(runner.paths, "PROJECTS", root), patch.object(httpx, "Client", return_value=client), \
            patch.object(runner.Pixal3DAdapter, "launch_spec", return_value=spec), \
            patch.object(runner.procman, "port_is_free", return_value=True):
        runner.run(args)


if __name__ == "__main__" and len(sys.argv) == 3:
    fixture(*sys.argv[1:])
elif __name__ == "__main__":
    unittest.main()
