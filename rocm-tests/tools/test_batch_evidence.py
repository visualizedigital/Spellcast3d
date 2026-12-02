"""Run the batch evidence checks in a process so false success is visible as exit status."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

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

    def test_spill_only_and_default_batch(self):
        from pixal3d_mode_job import selected_cases

        self.assertEqual(selected_cases(["--case", "spill"]), ("spill",))
        self.assertEqual(selected_cases([]), ("wave", "spill", "resume"))

    def test_spill_probe_caps_the_current_device_on_both_retries(self):
        cuda = Mock()
        cuda.current_device.return_value = 2
        torch = SimpleNamespace(cuda=cuda, uint8="uint8", OutOfMemoryError=MemoryError,
                                empty=Mock(side_effect=MemoryError("test allocation")))

        def original(ctx, prop, mode):
            return mode

        parts = SimpleNamespace(TABLE={"ss": original})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SPELLCAST_MODE_JOB=tmp), \
                patch.dict(sys.modules, {"torch": torch, "pixal3d.staged": SimpleNamespace(parts=parts)}):
            import pixal3d_mode_probe as probe

            job = Path(tmp)
            (job / "case.json").write_text(json.dumps({"case": "spill", "ids": ["item"]}))
            with patch.object(probe, "JOB", job):
                probe.begin("batch", job, ["item"], False, True, 1)
                ctx, prop = SimpleNamespace(device="cuda"), SimpleNamespace(id="item")
                for mode in ("normal", "tight"):
                    with self.assertRaises(MemoryError):
                        parts.TABLE["ss"](ctx, prop, mode)
                self.assertEqual(parts.TABLE["ss"](ctx, prop, "uncapped"), "uncapped")
            self.assertEqual(cuda.set_per_process_memory_fraction.call_args_list, [call(0.001, 2)] * 2)
            self.assertEqual(torch.empty.call_args_list, [call(64 << 20, dtype="uint8", device="cuda")] * 2)
            events = [json.loads(line) for line in (job / "events.jsonl").read_text().splitlines()]
            self.assertEqual([e["mode"] for e in events if e["kind"] == "allocator_oom"], ["normal", "tight"])


def fixture(case, tmp):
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
