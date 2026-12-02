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
    monkeypatch.setattr(wheels, "LINUX_DIR", tmp_path / "cache")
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
    assert any("--models-only" in cmd for cmd in commands)
    for excluded in ("pixal3d_kernels", "flash_attn", "natten", "sageattention", "cu126",
                     "cu128", "xformers", "torchaudio"):
        assert not any(excluded in cmd for cmd in commands)
    old = pixal.fingerprint()
    (wheels.ROCM_DIR / next(iter(wheels.ROCM_WHEELS.values()))["file"]).write_bytes(b"unpublished rebuild")
    assert old == pixal.fingerprint()
    assert any("rocm_wheel.py gfx1201" in cmd for cmd in commands)


def test_rocm_calibration_does_not_schedule_cuda_steps(amd, monkeypatch, tmp_path):
    record = tmp_path / "calibration.json"
    monkeypatch.setattr(paths, "PIXAL3D_DIR", tmp_path)
    monkeypatch.setattr(paths, "venv_dir", lambda _: tmp_path / "venv")
    monkeypatch.setattr(components, "pixal3d_calibration_file", lambda: record)
    assert components.pixal3d_calibration_work()
    assert components.pixal3d_calibration_command(only="spconv") is None
    command = components.pixal3d_calibration_command(check=False)
    assert command[command.index("--version") + 1] == "4" and components.PIXAL3D_CALIBRATION == 3
    old = {"version": components.PIXAL3D_CALIBRATION, "arch": AMD.arch, "card": AMD.name, "complete": True,
           "torch": components.ROCM.torch[0].split("==")[1], "rocm_flex_gemm": {"ok": True}}
    record.write_text(json.dumps(old))
    assert components.pixal3d_calibration_work()
    record.write_text(json.dumps({**old, "flex_gemm": {}, "triton": {}}))
    (tmp_path / "autotune_cache.json").write_text("{}")
    assert components.pixal3d_calibration_work()
    cache = tmp_path / "venv/triton-cache"
    cache.mkdir(parents=True)
    assert components.pixal3d_calibration_work()
    (cache / "hash").mkdir()
    (cache / "hash/kernel.hsaco").touch()
    assert components.pixal3d_calibration_work()


def test_rocm_preflight_ignores_the_cuda_linker_stub(amd, monkeypatch):
    monkeypatch.setattr(preflight, "system_libraries", lambda: {preflight.DRIVER_LIBRARY: "/wsl/libcuda.so.1"})
    calls = []
    monkeypatch.setattr(preflight, "c_compiler_problem", lambda library: calls.append(library))
    report = preflight.Report()
    preflight._check_system(report, [components.Pixal3D()], AMD)
    assert calls == [None] and not report.blocked


@pytest.mark.parametrize("build", [components.ROCM, components.CU128])
def test_forge_installs_and_keeps_the_selected_torch(build, monkeypatch):
    monkeypatch.setattr(components, "torch_build", lambda: build)
    monkeypatch.setattr(components, "share_torch_files", lambda *_: None)
    ctx = Ctx(Output(), dry_run=True, base_python=Path(sys.executable))
    monkeypatch.setattr(ctx, "env", lambda tool, extra=None: extra or {})
    commands = []
    monkeypatch.setattr(ctx, "run", lambda argv, **kw: commands.append((argv, kw["env"])))
    components.Forge().install(ctx)
    torch_install, (setup, env), (verify, _) = commands
    assert all(pin in torch_install[0] for pin in build.torch)
    assert "launch.py" in setup and "--exit" in setup
    if build is components.ROCM:
        assert torch_install[0][-2:] == ["--extra-index-url", build.index]
        assert set(components.Forge.rocm_preprocessors) <= set(torch_install[0])
        assert set(build.torch) <= set(Path(env["PIP_CONSTRAINT"]).read_text().splitlines())
        assert "torch.version.hip" in verify[-1]
    else:
        assert torch_install[0][-2:] == ["--index-url", build.index]
        assert set(components.Forge.rocm_preprocessors).isdisjoint(torch_install[0])
        assert "PIP_CONSTRAINT" not in env and "torch.version.hip" not in verify[-1]


def test_rocm_adapter_uses_sdpa_and_reports_unknown_usage(amd):
    spec = Pixal3DAdapter().launch_spec(12345, {"pixal3d": {"attn_backend": "flash_attn", "sage": True}})
    assert spec.argv[spec.argv.index("--attn-backend") + 1] == "sdpa"
    assert spec.argv[spec.argv.index("--sage") + 1] == "off"
    assert components.Triflow().supported(AMD) == components.Lato2().supported(AMD) == (True, "")
    assert AMD.to_dict()["vram_used_mb"] is None and AMD.to_dict()["arch"] == "gfx1201"
    assert components.Forge().supported(AMD) == components.Qwen().supported(AMD) == (True, "")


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
        if name in (*wheels.ROCM_WHEELS, "moge.model.v2", "utils3d"):
            return object()
        if name == "PIL":
            return SimpleNamespace(Image=object())
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check)
    assert verify()
    assert set(wheels.ROCM_WHEELS) <= set(imports)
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


@pytest.mark.parametrize("failed_sampler", [True, False])
def test_hip_calibration_dispatch_warms_both_decoders_without_weights(monkeypatch, tmp_path, failed_sampler):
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
    calibration = SimpleNamespace(load=lambda: records[-1] if records else None,
                                  save=lambda data: records.append(data) or tmp_path / "record.json")

    def measure(device, grid, vae, card):
        measured.append((grid, vae))
        return {"cache_keys": {"tuner": {"key": 1}}, "summary": "all sizes", "ok": True}

    monkeypatch.setitem(sys.modules, "pixal3d", SimpleNamespace(calibration=calibration))
    monkeypatch.setitem(entry.__globals__, "_rocm_conv", measure)
    monkeypatch.setitem(entry.__globals__, "_rocm_cached_step", lambda step: {**step(), "cache_files": {"a/_row_product.hsaco": 1}})
    monkeypatch.setitem(entry.__globals__, "_rocm_triton", lambda _: {"ok": not failed_sampler})
    assert entry(["--only", "spconv"]) == 0 and not measured
    assert entry(["--version", "4", "--only", "triton"]) == int(failed_sampler) and not measured
    assert entry(["--version", "4", "--only", "convolutions"]) == 0
    grid, fp32_shapes = measured[0]
    assert (1024, 4096) in grid and (1056, 1056) in grid
    assert len(grid) == 23 and len(fp32_shapes) == 10 and (128, 40) in fp32_shapes
    assert records[-1]["complete"] == (not failed_sampler) and records[-1]["arch"] == AMD.arch
    assert "flex_gemm" in records[-1] and records[-1]["triton"] == records[0]["triton"]
    assert entry(["--version", "4"]) == int(failed_sampler)


@pytest.mark.parametrize(("hip", "borrowed_split"), [("7.13", 1), (None, 4)])
def test_calibrated_lookup_preserves_exact_splits_and_matches_tile_dtype(monkeypatch, hip, borrowed_split):
    # Exercise the runtime lookup without loading torch or either decoder.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip=hip)))
    module = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d/modules/sparse/conv/tuning.py"))
    module["_grid_cache"]["grid"] = {(128, 128, 27): {17}}
    cache = module["NearestCache"]({"(2^17, 128, 128, 27)": {"SPLITK": 4}}, "splitk")
    assert cache["(2^17, 128, 128, 27)"]["SPLITK"] == 4
    key = "(2^21, 128, 128, 27)"
    assert key in cache and cache[key] == {"SPLITK": borrowed_split}
    tile_key = (17, 128, 128, 27, False, "torch.float16")
    tiles = module["NearestCache"]({str(tile_key): "half"}, "masked")
    assert str((21, *tile_key[1:])) in tiles
    float_key = (21, 128, 128, 27, False, "torch.float32")
    assert str(float_key) not in tiles
    tiles[str((17, *float_key[1:]))] = "float"
    assert str(float_key) in tiles and tiles[str(float_key)] == "float"


def test_calibration_accounts_for_the_wider_vae_tensors(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="fp16"))
    conv = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d/modules/sparse/conv/calibrate_conv.py"))
    # Two million rows at this Hi3D width fit the install's limit only in half precision.
    assert conv["rows_for"](21, 128, 40, 32, 2) is not None
    assert conv["rows_for"](21, 128, 40, 32, 4) is None
