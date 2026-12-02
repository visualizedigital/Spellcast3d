"""CPU regressions for the public HIP wheel, model, device and calibration paths."""
import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import runpy
import struct
import sys
from types import SimpleNamespace
import zipfile

import pytest
from test_retopo_install import _RangeHandler, server

from spellcast import gpu, multiview, paths
from spellcast.install import components, models, pixal_models, preflight, rocm_wheel, wheels

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Linux HIP installer")
RX = gpu.GpuInfo(0, "RX 9070 XT", 12.0, 16384, None, "rocm", vendor="amd", arch="gfx1201")


def test_pinned_wheel_download_reuse_and_corruption(server, tmp_path, monkeypatch):
    good = b"trusted wheel"
    _RangeHandler.files["/fixture.whl"] = good
    local, cached = tmp_path / "local", tmp_path / "cache"
    local.mkdir()
    monkeypatch.setattr(wheels, "ROCM_DIR", local)
    monkeypatch.setattr(wheels, "LINUX_DIR", cached)
    monkeypatch.setattr(models, "VERIFIED_RECORDS", tmp_path / "verified.json")
    pin = dict(file="fixture.whl", bytes=len(good), sha256=hashlib.sha256(good).hexdigest(), url=server + "/fixture.whl")
    monkeypatch.setattr(wheels, "ROCM_WHEELS", {"fixture": pin})
    def fetch():
        return wheels.fetch_rocm(["fixture"], lambda _: None)[0]

    assert fetch().read_bytes() == good
    del _RangeHandler.files["/fixture.whl"]
    assert fetch() == cached / "fixture.whl"  # offline cache hit
    cached.joinpath("fixture.whl").write_bytes(b"x" * len(good))
    _RangeHandler.files["/fixture.whl"] = b"z" * len(good)
    with pytest.raises(models.ChecksumError):
        fetch()
    local.joinpath("fixture.whl").write_bytes(good)
    assert fetch() == local / "fixture.whl"
    local.joinpath("fixture.whl").write_bytes(b"z" * len(good))
    _RangeHandler.files["/fixture.whl"] = good
    assert fetch() == cached / "fixture.whl"
    assert local.joinpath("fixture.whl").read_bytes() != good


def test_code_object_and_torch_abi_gate(tmp_path, monkeypatch):
    abi = wheels.ROCM_MANIFEST
    torch = SimpleNamespace(version=SimpleNamespace(hip="7"), __version__=abi["torch"],
                            compiled_with_cxx11_abi=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    rocm_wheel.validate_abi(abi, "gfx1201")
    with pytest.raises(ValueError, match="ABI mismatch"):
        rocm_wheel.validate_abi(abi, "gfx1100")
    torch.__version__ = "2.11.0+cu128"
    with pytest.raises(ValueError, match="ABI mismatch"):
        rocm_wheel.validate_abi(abi, "gfx1201")
    wheel = tmp_path / "same-name.whl"
    for arch, machine in (("gfx1201", 0x4e), ("gfx1100", 0x41), ("gfx1201", 0x41)):
        target = ("hipv4-amdgcn-amd-amdhsa--" + arch).encode()
        magic = b"__CLANG_OFFLOAD_BUNDLE__"
        header = magic + struct.pack("<QQQQ", 1, len(magic) + 32 + len(target), 64, len(target)) + target
        elf = bytearray(64)
        elf[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<H", elf, 18, 224)
        struct.pack_into("<I", elf, 48, machine)
        with zipfile.ZipFile(wheel, "w") as z:
            z.writestr("extension.so", header + elf)
        if arch == "gfx1201" and machine == 0x4e:
            rocm_wheel.validate_wheel(wheel, arch)
        else:
            with pytest.raises(ValueError, match="targets"):
                rocm_wheel.validate_wheel(wheel, "gfx1201")


def test_mixed_inventories_and_launch_binding(monkeypatch):
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", gpu.HANDED_DOWN):
        monkeypatch.delenv(key, raising=False)
    gtx = gpu.GpuInfo(0, "GTX 980", 5.2, 4096, 0, "580", "GPU-980")
    large = replace(RX, arch="gfx1100", compute_cap=11, vram_total_mb=24576)
    monkeypatch.setattr(gpu, "_query_nvidia", lambda _: [gtx])
    monkeypatch.setattr(gpu, "query_amd_gpus", lambda _: [large, replace(RX, index=1)])
    inventory = gpu.query_gpus()
    assert [c.index for c in inventory] == [0, 1, 2]
    assert gpu.pick([gtx, inventory[2]]) == gpu.pick(inventory[1:]) == gpu.pick(inventory) == inventory[2]
    assert gpu.pick(inventory, "1") == replace(large, index=1, hip_index=0)
    monkeypatch.setattr(gpu, "_decided", None)
    monkeypatch.setattr("spellcast.config.graphics_card", lambda: "auto")
    env = gpu.tools_env()
    assert env == {"HIP_VISIBLE_DEVICES": "1", gpu.HANDED_DOWN: "amd:1"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(gpu, "_decided", None)
    assert gpu.primary_gpu() == inventory[2]
    assert gpu.pick(inventory, "GPU-980") == gtx


def test_cmake_blocks_only_a_required_hip_build(monkeypatch):
    monkeypatch.setattr(preflight, "system_libraries", lambda: None)
    monkeypatch.setattr(preflight.shutil, "which", lambda _: None)
    monkeypatch.setattr(components.sdcpp, "hip_missing", lambda: ["engine"])
    report = preflight.Report()
    preflight._check_system(report, [components.Qwen(), components.Imesh()], RX)
    assert list(report.blocked) == ["qwen"] and "cmake" in report.blocked["qwen"]
    monkeypatch.setattr(components.sdcpp, "hip_missing", lambda: [])
    report = preflight.Report()
    preflight._check_system(report, [components.Qwen()], RX)
    assert not report.blocked


def test_multiview_pin_checks_cache_before_availability_and_after_download(tmp_path, monkeypatch):
    root = tmp_path / "pixal3d"
    ref = "a" * 40
    digest = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setattr(pixal_models, "PINS", {"hf": {pixal_models.PIXAL: ref},
                                            "multi_view": {"test.bin": [4, digest]}})
    monkeypatch.setattr(components, "torch_build", lambda: components.ROCM)
    target = pixal_models.snapshot(root, pixal_models.PIXAL) / "test.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"good")
    pixal_models.ensure(root, mv=True)
    assert multiview.available(tmp_path)
    stamp = target.stat()
    target.write_bytes(b"evil")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert not multiview.available(tmp_path)
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda *a, **kw: calls.append(kw)))
    with pytest.raises(models.ChecksumError):
        pixal_models.ensure(root, mv=True)
    assert calls[0]["revision"] == ref and calls[0]["force_download"]
    assert not multiview.available(tmp_path)


def test_single_view_repair_checks_old_cache_and_offline_ref(tmp_path, monkeypatch):
    rev = "b" * 40
    folder = "hub/models--TencentARC--Pixal3D/snapshots/" + rev + "/"
    root = tmp_path / "models"
    naf = root / pixal_models.NAF
    naf.mkdir(parents=True)
    (naf / "hubconf.py").write_text("pass")
    pins = {folder + "pipeline.json": b"good", pixal_models.NAF_WEIGHTS: b"checkpoint"}
    for rel, data in pins.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setattr(pixal_models, "PINS", {"hf": {pixal_models.PIXAL: rev}, "archives": {},
                        "naf": {"tree_sha256": models.tree_digest(naf)},
                        "files": {rel: [len(data), hashlib.sha256(data).hexdigest()] for rel, data in pins.items()}})
    monkeypatch.setattr(components, "PIXAL3D_MODELS", root)
    monkeypatch.setattr(components, "torch_build", lambda: components.ROCM)
    monkeypatch.setattr(components.Pixal3D, "_missing_in", staticmethod(lambda _: []))
    installer = components.Pixal3D()
    assert installer.missing_files()
    pixal_models.ensure(root)
    assert not installer.missing_files()
    (root / (folder + "pipeline.json")).write_bytes(b"evil")
    assert installer.missing_files()
    attempts = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda *a, **kw: attempts.append(kw)))
    with pytest.raises(models.ChecksumError):
        pixal_models.ensure(root)
    assert attempts[0]["force_download"] and attempts[0]["revision"] == rev
    assert installer.missing_files()


@pytest.mark.parametrize("enabled,check,calls,expected", [(True, True, 0, False), (True, False, 2, False),
                                                        (False, False, 0, True), (True, True, 2, True)])
def test_sampler_requires_calls_and_checks_only_for_enabled_stages(monkeypatch, enabled, check, calls, expected):
    run = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d/calibrate.py"))["_rocm_triton"]
    torch = SimpleNamespace(zeros=lambda *a, **kw: None, cuda=SimpleNamespace(synchronize=lambda _: None, empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    modules = SimpleNamespace(fused=SimpleNamespace(MODE="rounded", _check=lambda _: True),
                              int8=SimpleNamespace(policy=lambda: "detail" if enabled else None),
                              int8mm=SimpleNamespace(ready=lambda _: (check, "self-check")),
                              naf_sliced=SimpleNamespace(FUSED_ROPE=True))
    monkeypatch.setitem(sys.modules, "pixal3d.modules", modules)
    monkeypatch.setitem(sys.modules, "pixal3d.modules.sparse.conv", SimpleNamespace(codes=SimpleNamespace(
                        ENABLED=True, _usable=lambda *_: True)))
    for name in ("_warm_fused", "_warm_codes", "_warm_rope"):
        monkeypatch.setitem(run.__globals__, name, lambda _: 2)
    monkeypatch.setitem(run.__globals__, "_warm_int8", lambda _: calls)
    monkeypatch.setitem(run.__globals__, "_warm_hi3d", lambda _, stages: stages.update(
        hi3d_int8=2, hi3d_fused=2, hi3d_attention=2, hi3d_voxelize=2))
    result = run("mock")
    assert result["ok"] is expected
    assert ("int8_layers" in result["disabled"]) != enabled


def test_repair_checks_recorded_tiles_and_specific_binaries(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "PIXAL3D_DIR", tmp_path)
    monkeypatch.setattr(paths, "venv_dir", lambda _: tmp_path)
    stages = ("int8_layers", "fused", "codes", "rope", "hi3d_int8", "hi3d_fused", "hi3d_attention", "hi3d_voxelize")
    switches = {s: "" for s in ("PIXAL3D_INT8", "PIXAL3D_FUSED", "PIXAL3D_HI3D_INT8_ATTN")}
    for key in switches:
        monkeypatch.delenv(key, raising=False)
    files = {"key/kernel.hsaco": 1}
    section = dict(ok=True, cache_files=files)
    entries = {"masked": {"shape": {"tile": 32}}}
    conv = dict(section, cache_keys=entries)
    triton = dict(section, checks=dict.fromkeys(stages, True), warmed={s: {"calls": 1} for s in stages}, disabled={})
    record = dict(complete=True, card=RX.name, switches=switches, triton=triton, flex_gemm=conv)
    folder = tmp_path / "triton-cache/key"
    folder.mkdir(parents=True)
    (folder / "unrelated.hsaco").write_bytes(b"x")
    tiles = tmp_path / "autotune_cache.json"
    tiles.write_text(json.dumps({RX.name: entries}))
    assert not components._rocm_cache_ready(record)
    (folder / "kernel.hsaco").write_bytes(b"x")
    assert components._rocm_cache_ready(record)
    tiles.write_text(json.dumps({RX.name: {"masked": {}}}))
    assert not components._rocm_cache_ready(record)


def test_calibrator_invalidates_only_broken_groups_and_changed_tiles(monkeypatch, tmp_path):
    repair = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d/calibrate.py"))["_repair_rocm_caches"]
    monkeypatch.setitem(sys.modules, "filelock", SimpleNamespace(FileLock=nullcontext))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    tiles = tmp_path / "tiles.json"
    monkeypatch.setenv("FLEX_GEMM_AUTOTUNE_CACHE_PATH", str(tiles))
    group = tmp_path / "key"
    group.mkdir()
    for name in ("broken", "truncated", "untouched"):
        (group / f"__grp__{name}.json").write_bytes(b"x")
    old = {"triton": {"cache_files": {"key/broken.hsaco": 42, "key/__grp__truncated.json": 12}},
           "flex_gemm": {"cache_keys": {"masked": {"shape1": 16, "shape2": 8}}}}
    tiles.write_text(json.dumps({"RX": {"masked": {"shape1": 12, "shape2": 8, "other": 2}}}))
    repair(old, "RX")
    assert sorted(p.name for p in group.iterdir()) == ["__grp__untouched.json"]
    assert json.loads(tiles.read_text()) == {"RX": {"masked": {"shape2": 8, "other": 2}}}
    tiles.write_text("partial JSON")
    repair(old, "RX")
    assert not tiles.exists() and tiles.with_suffix(".invalid.json").read_text() == "partial JSON"
