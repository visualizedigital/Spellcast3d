"""The gfx1201 image engine's build, repair and launcher selections, without a GPU."""
import json
import os
import sys

import pytest

from spellcast import gpu, paths
from spellcast.adapters.qwen import QwenAdapter
from spellcast.install import components, sdcpp
from spellcast.install.runner import Ctx, Output

sys.path.insert(0, str(paths.LAUNCHERS))
import qwen_sdcpp
import qwen_server

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Linux HIP engine")
AMD = gpu.GpuInfo(0, "RX 9070 XT", 12, 16384, None, "ROCm", vendor="amd", arch="gfx1201")


def test_installer_and_hub_select_the_same_hip_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [AMD])
    monkeypatch.setattr(components, "torch_build", lambda: components.ROCM)
    monkeypatch.setattr(paths, "QWEN_SDCPP", tmp_path)
    monkeypatch.setattr(sdcpp, "hip_sdk_available", lambda: False)
    folder = tmp_path / "hip"
    folder.mkdir()
    ctx = Ctx(Output(), dry_run=True, base_python=paths.PORTABLE_PYTHON)
    commands = []
    monkeypatch.setattr(ctx, "run", lambda argv, **kwargs: commands.append((argv, kwargs["cwd"])))
    q = components.Qwen()
    assert q.supported(AMD) == (True, "")
    assert sdcpp.hip_build_pin() in q.inputs()["runtime"]
    q._install_runtime(ctx, 0.1)
    q._verify_runtime(ctx)
    sdk, build, verify = commands
    assert components.ROCM.pixal_extras[0] in sdk[0] and components.ROCM.index in sdk[0]
    assert build[0] == ["bash", str(sdcpp.HIP_BUILD_SCRIPT), str(folder)]
    assert verify == ([q._python(), "-c", sdcpp.verify_code(True)], folder)
    assert "ROCm" in verify[0][-1] and "ROCm" not in sdcpp.VERIFY_CODE
    adapter = QwenAdapter()
    settings = {"qwen": {"int8_matmul": True}}
    spec = adapter.launch_spec(12345, settings)
    assert spec.cwd == folder and spec.argv[spec.argv.index("--sdcpp") + 1] == str(folder)
    assert spec.argv[spec.argv.index("--matmul") + 1] == "mmq"
    assert adapter.serves({"stage": "images"}, settings)
    assert spec.env["LD_LIBRARY_PATH"].split(":")[:2] == [str(folder), str(folder / "rocm/lib")]
    monkeypatch.setattr(components, "torch_build", lambda: components.CU128)
    assert sdcpp.SDCPP.sha256 in q.inputs()["runtime"]
    assert q._missing_runtime() == sdcpp.missing()


def test_installed_hip_engine_requires_complete_build_and_sdk(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "QWEN_SDCPP", tmp_path)
    folder = tmp_path / "hip"
    sdk = folder / "rocm/lib"
    sdk.mkdir(parents=True)
    for name in sdcpp.HIP_FILES:
        (folder / name).write_bytes(b"engine")
    for name in ("libamdhip64.so", "librocblas.so", "libhipblas.so"):
        (sdk / name).touch()
    assert sdcpp.hip_missing()
    (folder / sdcpp.HIP_BUILD_MARK).write_text(json.dumps({"build": sdcpp.hip_build_pin(), "files": sdcpp.HIP_FILES}))
    assert sdcpp.hip_missing()
    sdcpp.record_hip_build(folder)
    assert sdcpp.hip_missing() == [] and qwen_sdcpp.missing_files(folder) == []
    (folder / "libggml-hip.so").unlink()
    assert sdcpp.hip_missing() and qwen_sdcpp.missing_files(folder) == ["libggml-hip.so"]
    (folder / "libggml-hip.so").write_bytes(b"engine")
    (sdk / "librocblas.so").unlink()
    assert sdcpp.hip_missing()


def test_hip_device_has_no_nvidia_compute_capability():
    class Runtime:
        def hipGetDeviceCount(self, count):
            count._obj.value = 1
            return 0

        def hipSetDevice(self, index):
            return index

        def hipMemGetInfo(self, free, total):
            free._obj.value, total._obj.value = 12 << 30, 16 << 30
            return 0

        def hipDeviceGetName(self, name, length, index):
            name.value = b"AMD Radeon RX 9070 XT"
            return 0

    hip = qwen_server.Hip.__new__(qwen_server.Hip)
    hip.rt = Runtime()
    card, = hip.devices()
    assert (card["total_mb"], card["free_mb"], card["capability"]) == (16384, 12288, None)
    cc = card["capability"]
    assert qwen_server.attention_choice("sage", True, cc) == "flash"
    assert qwen_server.flux3_attention_choice("sage", cc) == "flash"
    assert not qwen_server.first_block_cache_on(None, cc)
    assert not qwen_server.vae_direct(10000, capability=cc)
    env = {}
    qwen_server.set_prefix_pass(cc, True, env)
    assert env[qwen_server.PASS_ENV] == "0"
