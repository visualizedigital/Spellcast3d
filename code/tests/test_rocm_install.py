"""The Linux AMD install and hub launch recipe, exercised without a GPU or any downloads."""
import builtins
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from spellcast import gpu, paths
from spellcast.adapters.pixal3d import Pixal3DAdapter
from spellcast.install import components, models, preflight, wheels
from spellcast.install.runner import Ctx, InstallError, Output

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the gfx1201 wheels are Linux builds")
AMD = gpu.GpuInfo(0, "AMD Radeon RX 9070 XT", 12.0, 16384, None, "rocm", vendor="amd", arch="gfx1201")


@pytest.fixture
def amd(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [AMD])
    monkeypatch.setattr(components, "_card", lambda: AMD)
    monkeypatch.setattr(wheels, "ROCM_DIR", tmp_path)
    for path in wheels.rocm_files():
        path.write_bytes(path.name.encode())
    components.torch_build.cache_clear()
    yield
    components.torch_build.cache_clear()


def test_hip_plan_pins_the_sdk_launcher_and_local_wheels(amd, monkeypatch, tmp_path):
    build = components.torch_build()
    assert build is components.ROCM and build.over == ()
    assert build.index == "https://rocm.nightlies.amd.com/v2/gfx120X-all/"
    assert build.torch == ("torch==2.11.0+rocm7.13.0a20260425", "torchvision==0.26.0+rocm7.13.0a20260425")
    monkeypatch.setattr(paths, "INSTALL_TMP", tmp_path / "pip")
    pixal = components.Pixal3D()
    monkeypatch.setattr(pixal, "missing_files", lambda: [])
    ctx = Ctx(Output(), dry_run=True, base_python=Path(sys.executable))
    commands = []
    monkeypatch.setattr(ctx, "run", lambda argv, **kwargs: commands.append(" ".join(argv)))
    pixal.install(ctx)
    assert any(build.index in cmd and all(pin in cmd for pin in (*build.torch, *build.pixal_extras))
               for cmd in commands)
    assert any(all(pin in cmd for pin in components.PIXAL3D_GRADIO) for cmd in commands)
    assert any(components.PIXAL3D_SPACES in cmd and components.HF_XET in cmd for cmd in commands)
    assert any(all(str(p) in cmd for p in wheels.rocm_files()) and "--no-deps" in cmd for cmd in commands)
    assert any("pyfqmr==0.5.0" in cmd for cmd in commands)
    assert any("pixal3d.calibrate" in cmd for cmd in commands)
    for excluded in ("--models-only", "pixal3d_kernels", "flash_attn", "natten", "sageattention", "cu126",
                     "cu128", "xformers", "torchaudio"):
        assert not any(excluded in cmd for cmd in commands)
    old = pixal.fingerprint()
    wheels.rocm_files()[0].write_bytes(b"rebuilt")
    assert old != pixal.fingerprint()
    wheels.rocm_files()[0].unlink()
    with pytest.raises(InstallError, match="build_cumesh_rocm.sh"):
        pixal._packages_elsewhere(ctx, None)


def test_rocm_calibration_does_not_schedule_cuda_steps(amd, monkeypatch, tmp_path):
    record = tmp_path / "calibration.json"
    monkeypatch.setattr(components, "pixal3d_calibration_file", lambda: record)
    assert components.pixal3d_calibration_work()
    assert components.pixal3d_calibration_command(only="spconv") is None
    record.write_text(json.dumps({"version": components.PIXAL3D_CALIBRATION, "arch": AMD.arch, "card": AMD.name,
                                  "torch": components.ROCM.torch[0].split("==")[1], "rocm_flex_gemm": {"ok": True}}))
    assert components.pixal3d_calibration_work() is None


def test_rocm_preflight_ignores_the_cuda_linker_stub(amd, monkeypatch):
    monkeypatch.setattr(preflight, "system_libraries", lambda: {preflight.DRIVER_LIBRARY: "/wsl/libcuda.so.1"})
    calls = []
    monkeypatch.setattr(preflight, "c_compiler_problem", lambda library: calls.append(library))
    report = preflight.Report()
    preflight._check_system(report, [components.Pixal3D()], AMD)
    assert calls == [None] and not report.blocked


def test_rocm_adapter_uses_sdpa_and_reports_unknown_usage(amd):
    spec = Pixal3DAdapter().launch_spec(12345, {"pixal3d": {"attn_backend": "flash_attn", "sage": True}})
    assert spec.argv[spec.argv.index("--attn-backend") + 1] == "sdpa"
    assert spec.argv[spec.argv.index("--sage") + 1] == "off"
    assert AMD.to_dict()["vram_used_mb"] is None and AMD.to_dict()["arch"] == "gfx1201"
    for component in (components.Forge(), components.Qwen(), components.Triflow(), components.Lato2()):
        ok, reason = component.supported(AMD)
        assert not ok and "ROCm" in reason


def test_pixal3d_verification_checks_only_the_hip_dependencies(monkeypatch):
    installer = runpy.run_path(str(paths.PIXAL3D_DIR / "install.py"))
    assert installer["HF_HOME"] == paths.PIXAL3D_MODELS_LINK
    verify = installer["verify_installation"]
    monkeypatch.setitem(verify.__globals__, "_has_flex_gemm_triton", lambda: True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="test", version=SimpleNamespace(hip="7.13"), cuda=SimpleNamespace(
            is_available=lambda: True, get_device_name=lambda i: AMD.name)))
    imports = []
    missing = set()
    original = builtins.__import__

    def check(name, *args, **kwargs):
        imports.append(name)
        if name in missing:
            raise ImportError(name)
        if name in (*wheels.ROCM_VERSIONS, "moge.model.v2", "utils3d"):
            return object()
        if name == "PIL":
            return SimpleNamespace(Image=object())
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check)
    assert verify()
    assert set(wheels.ROCM_VERSIONS) <= set(imports)
    assert not {"flash_attn", "natten", "pixal3d_kernels"}.intersection(imports)
    missing.add("nvdiffrast")
    assert not verify()


def test_split_legacy_weight_caches_are_reused(tmp_path, monkeypatch):
    upper = tmp_path / "code" / "pixal3d" / "MODELS"
    target = tmp_path / "models" / "pixal3d"
    target.mkdir(parents=True)
    upper.parent.mkdir(parents=True)
    upper.symlink_to(target, target_is_directory=True)
    lower = upper.with_name("models")
    for name in ("hub", "torch"):
        (lower / name).mkdir(parents=True)
        (lower / name / "weight").write_bytes(b"existing")
    monkeypatch.setattr(paths, "PIXAL3D_MODELS_LINK", upper)
    models.pixal3d_one_models_folder()
    models.pixal3d_one_models_folder()
    for name in ("hub", "torch"):
        assert (upper / name / "weight").samefile(lower / name / "weight")


def test_hip_calibration_dispatch_warms_both_decoders_without_weights(monkeypatch, tmp_path):
    # The CLI's import sets Triton and flex_gemm cache paths. Keep those local to this test.
    for name in ("FLEX_GEMM_AUTOTUNE_CACHE_PATH", "TRITON_CACHE_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    entry = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d" / "calibrate.py"))["main"]
    props = SimpleNamespace(name=AMD.name, gcnArchName="gfx1201:sramecc-")
    cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0, get_device_properties=lambda _: props)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip="7"),
                                                              device=lambda *args: args, __version__="2.11"))
    records = []
    measured = []
    calibration = SimpleNamespace(save=lambda data: records.append(data) or tmp_path / "record.json")

    def measure(device, *, say, grid, drop):
        measured.append((grid, drop))
        return {"keys": [1], "summary": "one key"}

    monkeypatch.setitem(sys.modules, "pixal3d", SimpleNamespace(calibration=calibration))
    monkeypatch.setitem(sys.modules, "pixal3d.modules.sparse.conv", SimpleNamespace(tuning=SimpleNamespace(calibrate=measure)))
    monkeypatch.setitem(entry.__globals__, "_query", lambda *_: pytest.fail("ROCm queried nvidia-smi"))
    assert entry(["--only", "spconv"]) == 0 and not measured
    assert entry(["--version", "3"]) == 0
    grid, drop = measured[0]
    assert (1024, 4096) in grid and (1056, 1056) in grid and drop is False
    assert records[0]["complete"] and records[0]["arch"] == AMD.arch
    assert "flex_gemm" not in records[0]  # partial warm-up keeps on-demand tile selection
