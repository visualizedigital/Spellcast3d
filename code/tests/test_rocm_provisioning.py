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
import threading
import time
from types import SimpleNamespace
import zipfile

import pytest
from test_retopo_install import _RangeHandler, server

from spellcast import gpu, multiview, paths
from spellcast.adapters.pixal3d import Pixal3DAdapter
from spellcast.install import components, models, pixal_models, preflight, rocm_wheel, state, wheels
from spellcast.procman import ProcessManager, ToolError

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
    monkeypatch.setattr(wheels, "rocm_wheels", lambda: {"fixture": pin})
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
    abi = wheels.rocm_manifest()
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
    monkeypatch.setattr(pixal_models, "pins", lambda: {"hf": {pixal_models.PIXAL: ref},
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
    monkeypatch.setattr(pixal_models, "pins", lambda: {"hf": {pixal_models.PIXAL: rev}, "archives": {},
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


@pytest.fixture
def installed_blob(tmp_path, monkeypatch):
    root = tmp_path / "pixal3d"
    rev = "d" * 40
    repo = models.hf_repo_folder(root / "hub", pixal_models.PIXAL)
    snap = repo / "snapshots" / rev
    snap.mkdir(parents=True)
    blobs = repo / "blobs"
    blobs.mkdir()
    data = b"a" * 131072  # both snapshot entries point at the same blob above the small-file cutoff
    blob = blobs / "weights"
    blob.write_bytes(data)
    pin = [len(data), hashlib.sha256(data).hexdigest()]
    for name in ("single.bin", "multi.bin"):
        (snap / name).symlink_to(blob)
    other = root / pixal_models.NAF_WEIGHTS
    other.parent.mkdir(parents=True)
    other.write_bytes(b"b" * len(data))
    naf = root / pixal_models.NAF
    naf.mkdir()
    (naf / "hubconf.py").write_text("pass")
    pins = {"hf": {pixal_models.PIXAL: rev}, "archives": {}, "multi_view": {"multi.bin": pin},
            "files": {str((snap / "single.bin").relative_to(root)): pin,
                      pixal_models.NAF_WEIGHTS: [len(data), models.sha256_file(other)]},
            "naf": {"tree_sha256": models.tree_digest(naf)}}
    monkeypatch.setattr(pixal_models, "pins", lambda: pins)
    monkeypatch.setattr(components, "PIXAL3D_MODELS", root)
    monkeypatch.setattr(components, "torch_build", lambda: components.ROCM)
    monkeypatch.setattr(paths, "venv_python", lambda _: Path(sys.executable))
    monkeypatch.setattr(state, "load", lambda: {paths.PIXAL3D: {"status": state.INSTALLED}})
    for mv in (False, True):
        pixal_models.ensure(root, mv=mv)
    hashed = []
    sha256 = models.sha256_file

    def measured(path):
        if path.stat().st_size == len(data):
            hashed.append(path.name)
        return sha256(path)

    monkeypatch.setattr(models, "sha256_file", measured)
    return root, blob, hashed


def test_hub_remains_installed_after_hard_links_and_chmod(installed_blob, tmp_path):
    root, blob, hashed = installed_blob
    receipt = pixal_models._receipt(root, False)
    original = receipt.stat()
    adapter = Pixal3DAdapter()
    link = tmp_path / "other-install.bin"
    os.link(blob, link)
    assert adapter.install_status()["status"] == state.INSTALLED
    link.unlink()
    assert adapter.install_status()["status"] == state.INSTALLED
    blob.chmod(0o400)
    assert adapter.install_status()["status"] == state.INSTALLED
    assert multiview.available(tmp_path)
    assert hashed == []
    assert receipt.stat().st_ino == original.st_ino


@pytest.mark.parametrize("change", ["touch", "replace_identical", "replace_different", "modify"])
def test_hub_rehashes_only_changed_weights_and_recovers(installed_blob, tmp_path, change):
    root, blob, hashed = installed_blob
    before = blob.stat()
    original = blob.read_bytes()
    if change.startswith("replace"):
        replacement = tmp_path / "replacement"
        replacement.write_bytes(original if change == "replace_identical" else b"x" * len(original))
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(blob)  # same size and mtime, different inode
    else:
        if change == "modify":
            blob.write_bytes(b"x" * len(original))
        os.utime(blob, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    valid = change in ("touch", "replace_identical")
    adapter = Pixal3DAdapter()
    hub = ProcessManager({paths.PIXAL3D: adapter}, settings=None, client=None)
    def settled():
        deadline = time.monotonic() + 3
        while hub.status(paths.PIXAL3D)["state"] == state.VERIFYING:
            assert time.monotonic() < deadline
            time.sleep(0.005)

    for _ in range(2):
        settled()
        assert hub.status(paths.PIXAL3D)["installed"] == valid
        if valid:
            assert hub.check_available(paths.PIXAL3D).adapter is adapter
        else:
            with pytest.raises(ToolError, match="model files failed verification"):
                hub.check_available(paths.PIXAL3D)
        assert multiview.available(tmp_path) == valid
    assert hashed == ["single.bin", "multi.bin"]
    if valid:
        # A fresh process can use the refreshed receipts.
        pixal_models._weight_digest.cache_clear()
    else:
        replacement = tmp_path / "restored"
        replacement.write_bytes(original)
        replacement.replace(blob)
    settled()
    assert hub.check_available(paths.PIXAL3D).adapter is adapter and multiview.available(tmp_path)
    assert len(hashed) == (2 if valid else 4)


def test_legacy_and_missing_receipts_recover_offline(installed_blob, tmp_path):
    root, _, hashed = installed_blob
    receipt = pixal_models._receipt(root, False)
    legacy = json.loads(receipt.read_text())
    for name, (signature, _) in legacy.items():
        if name == pixal_models.NAF:
            for rel, sig in signature.items():
                signature[rel] = sig[:4] + [123]  # old source tree had just stats
        else:
            signature.insert(4, 123)  # obsolete ctime, e.g. before a scratch link was removed
    receipt.write_text(json.dumps(legacy))
    adapter = Pixal3DAdapter()
    assert pixal_models.verification_status(root, wait=True)
    assert adapter.install_status()["status"] == state.INSTALLED
    assert hashed == []
    for broken in (None, "{"):
        if broken is None:
            receipt.unlink()
        else:
            receipt.write_text(broken)
        pixal_models._weight_digest.cache_clear()
        hashed.clear()
        assert pixal_models.verification_status(root, wait=True)
        assert adapter.install_status()["status"] == state.INSTALLED
        assert set(hashed) == {"single.bin", "naf_release.pth"}
        assert json.loads(receipt.read_text()) != legacy


def test_model_receipt_cannot_substitute_for_a_tool_install(installed_blob, tmp_path, monkeypatch):
    adapter = Pixal3DAdapter()
    monkeypatch.setattr(paths, "venv_python", lambda _: tmp_path / "missing-python")
    assert adapter.install_status()["status"] == state.NOT_INSTALLED
    monkeypatch.setattr(state, "load", lambda: {})
    monkeypatch.setattr(paths, "venv_python", lambda _: Path(sys.executable))
    assert adapter.install_status()["status"] == state.NOT_INSTALLED
    monkeypatch.setattr(state, "load", lambda: {paths.PIXAL3D: {"status": state.INSTALLED}})
    monkeypatch.setattr(components, "torch_build", lambda: components.CU128)
    monkeypatch.setattr(pixal_models, "verified", lambda *a, **kw: pytest.fail("CUDA used the ROCm receipt"))
    assert adapter.install_status()["status"] == state.INSTALLED


def test_concurrent_blob_replacement_cannot_be_attested(installed_blob, tmp_path, monkeypatch):
    root, blob, _ = installed_blob
    receipt = pixal_models._receipt(root, False)
    before = receipt.read_bytes()
    stamp = blob.stat()
    os.utime(blob, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    replacement = tmp_path / "changed.bin"
    replacement.write_bytes(b"x" * stamp.st_size)
    sha256 = models.sha256_file

    def replace_after_hash(path):
        digest = sha256(path)
        if path.name == "single.bin" and replacement.exists():
            replacement.replace(blob)
        return digest

    monkeypatch.setattr(models, "sha256_file", replace_after_hash)
    assert not pixal_models.verified(root)
    assert receipt.read_bytes() == before
    assert not pixal_models.verified(root)


@pytest.mark.parametrize("enabled,check,calls,expected", [(True, True, 0, False), (True, False, 2, False),
                                                        (False, False, 0, True), (True, True, 2, True)])
@pytest.mark.parametrize("hi3d_linear", [False, True])
def test_sampler_requires_calls_and_checks_only_for_enabled_stages(monkeypatch, enabled, check, calls, expected,
                                                                   hi3d_linear):
    run = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d/calibrate.py"))["_rocm_triton"]
    torch = SimpleNamespace(zeros=lambda *a, **kw: None, cuda=SimpleNamespace(synchronize=lambda _: None, empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    modules = SimpleNamespace(fused=SimpleNamespace(MODE="rounded", _check=lambda _: True),
                              int8=SimpleNamespace(policy=lambda: "detail" if enabled else None, hi3d_enabled=lambda: enabled and hi3d_linear),
                              int8mm=SimpleNamespace(ready=lambda _: (check, "self-check")),
                              naf_sliced=SimpleNamespace(FUSED_ROPE=True))
    monkeypatch.setitem(sys.modules, "pixal3d.modules", modules)
    monkeypatch.setitem(sys.modules, "pixal3d.modules.sparse.conv", SimpleNamespace(codes=SimpleNamespace(
                        ENABLED=True, _usable=lambda *_: True)))
    for name in ("_warm_fused", "_warm_codes", "_warm_rope"):
        monkeypatch.setitem(run.__globals__, name, lambda _: 2)
    monkeypatch.setitem(run.__globals__, "_warm_int8", lambda _: calls)
    monkeypatch.setitem(run.__globals__, "_warm_hi3d", lambda _, stages: stages.update(
        hi3d_int8=2, hi3d_fused=2, hi3d_attention=2, hi3d_voxelize=2, hi3d_row_product=2))
    result = run("mock")
    assert result["ok"] is expected
    assert ("int8_layers" in result["disabled"]) != enabled
    assert ("hi3d_int8" in result["warmed"]) == (enabled and hi3d_linear)
    if enabled and not hi3d_linear:
        assert result["disabled"]["hi3d_int8"] == "PIXAL3D_HI3D_INT8"


def test_repair_checks_recorded_tiles_and_specific_binaries(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "PIXAL3D_DIR", tmp_path)
    monkeypatch.setattr(paths, "venv_dir", lambda _: tmp_path)
    stages = ("int8_layers", "fused", "codes", "rope", "hi3d_int8", "hi3d_fused", "hi3d_attention", "hi3d_voxelize", "hi3d_row_product")
    switches = {s: "" for s in ("PIXAL3D_INT8", "PIXAL3D_FUSED", "PIXAL3D_HI3D_INT8", "PIXAL3D_HI3D_INT8_ATTN")}
    for key in switches:
        monkeypatch.delenv(key, raising=False)
    files = {"key/_row_product.hsaco": 1}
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
    (folder / "_row_product.hsaco").write_bytes(b"x")
    assert components._rocm_cache_ready(record)
    monkeypatch.setenv("PIXAL3D_HI3D_INT8", "off")
    assert not components._rocm_cache_ready(record)
    switches["PIXAL3D_HI3D_INT8"] = "off"
    triton["disabled"]["hi3d_int8"] = "PIXAL3D_HI3D_INT8"
    del triton["checks"]["hi3d_int8"], triton["warmed"]["hi3d_int8"]
    assert components._rocm_cache_ready(record)
    triton["warmed"]["hi3d_row_product"]["calls"] = 0
    assert not components._rocm_cache_ready(record)
    triton["warmed"]["hi3d_row_product"]["calls"] = 1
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


@pytest.mark.parametrize("hardlink", [True, False], ids=["hard-link", "plain-file"])
def test_repair_atomically_replaces_snapshot_entry_and_retries_offline(installed_blob, monkeypatch, hardlink):
    root, blob, _ = installed_blob
    path = pixal_models.snapshot(root, pixal_models.PIXAL) / "multi.bin"
    good = path.read_bytes()
    path.unlink()
    if hardlink:
        os.link(blob, path)
    path.write_bytes(b"x" * len(good))
    original = path.stat()
    payload = b"z" * len(good)
    calls = []

    def download(repo, name, *, local_dir, force_download, revision):
        assert force_download and Path(local_dir).is_relative_to(path.parent)
        calls.append(name)
        (Path(local_dir) / name).write_bytes(payload)
        assert path.stat().st_ino == original.st_ino

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    with pytest.raises(models.ChecksumError):
        pixal_models.ensure(root, mv=True)
    assert path.stat().st_ino == original.st_ino and path.read_bytes() == b"x" * len(good)
    payload = good
    pixal_models.ensure(root, mv=True)
    assert path.stat().st_ino != original.st_ino and path.read_bytes() == good
    assert not hardlink or blob.read_bytes() == b"x" * len(good)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda *a, **kw: pytest.fail("offline retry attempted a download")))
    pixal_models.ensure(root, mv=True)
    assert calls == ["multi.bin"] * 2 and pixal_models.verified(root, mv=True)


@pytest.mark.parametrize("manifest", ["rocm-wheels.json", "pixal3d-models.json"])
def test_cuda_hub_import_with_missing_amd_manifest(manifest, tmp_path):
    import subprocess
    code = """
import sys
from pathlib import Path
name = sys.argv[1]
original = Path.read_text
reads = []
def withheld(path, *args, **kwargs):
    if path.name == name:
        reads.append(path)
        raise FileNotFoundError(path)
    return original(path, *args, **kwargs)
Path.read_text = withheld
import spellcast.server
from spellcast.install import components, pixal_models, wheels
from spellcast.install.runner import InstallError
components.torch_build = lambda: components.CU128
components.Pixal3D().fingerprint()
assert not reads
try:
    (wheels.rocm_manifest if name.startswith("rocm-") else pixal_models.pins)()
except InstallError as error:
    assert name in str(error) and "Restore" in str(error)
else:
    raise AssertionError("missing manifest accepted")
assert len(reads) == 1
"""
    subprocess.run([sys.executable, "-c", code, manifest], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(paths.CODE)), check=True)


@pytest.mark.parametrize("wheel", [True, False])
def test_rocm_manifest_validation(tmp_path, wheel):
    from spellcast.install import rocm_manifests
    from spellcast.install.runner import InstallError

    path = tmp_path / "pins.json"
    data = json.loads((wheels.ROCM_PINS_FILE if wheel else pixal_models.MANIFEST).read_text())
    path.write_text(json.dumps(data))
    assert rocm_manifests.load(path, wheels=wheel) == data
    if wheel:
        data["wheels"]["cumesh"]["sha256"] = "invalid"
    else:
        data["files"].pop(next(k for k in data["files"] if k.endswith("fp16.safetensors")))
    for broken in (json.dumps(data), "{"):
        bad = tmp_path / "broken.json"
        bad.write_text(broken)
        with pytest.raises(InstallError, match="Restore.*broken.json"):
            rocm_manifests.load(bad, wheels=wheel)


def test_status_and_unrelated_request_while_one_verifier_runs(installed_blob, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from test_core import make_settings
    from spellcast.projects import ProjectStore
    from spellcast.server import create_app

    root, _, _ = installed_blob
    pixal_models._receipt(root, False).unlink()
    entered, release = threading.Event(), threading.Event()
    calls = []
    verify = pixal_models.verified

    def delayed(root, mv):
        calls.append((root, mv))
        entered.set()
        assert release.wait(5), "hub request blocked on weight I/O"
        return verify(root, mv)

    monkeypatch.setattr(pixal_models, "verified", delayed)
    adapter = Pixal3DAdapter()
    adapter._gpu = RX
    store = ProjectStore(tmp_path / "projects")
    store.create_project("Check")
    prop = store.add_prop("Check", "Crate")["id"]
    monkeypatch.setattr(adapter, "launch_spec", lambda *a: pytest.fail("verification admitted a tool launch"))
    app = create_app({paths.PIXAL3D: adapter}, settings=make_settings(tmp_path), store=store,
                     logs_dir=tmp_path / "logs", gpu_probe=lambda: RX,
                     multiview_download=multiview.BackgroundDownload(models_root=tmp_path))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        try:
            for _ in range(2):
                response = client.get("/api/status")
                assert response.json()["tools"][paths.PIXAL3D]["state"] == state.VERIFYING
                assert entered.wait(2)
            assert client.get("/api/projects").status_code == 200
            job = client.post("/api/jobs", json={"stage": "mesh", "project": "Check", "prop_ids": [prop]})
            assert job.status_code == 409 and "verifying" in job.text
            assert not client.get("/api/jobs").json()
            assert calls == [(root, False)]
        finally:
            release.set()
        assert pixal_models.verification_status(root, wait=True)
        assert client.get("/api/status").json()["tools"][paths.PIXAL3D]["installed"]
        assert app.state.hub.procman.check_available(paths.PIXAL3D).adapter is adapter

def test_amd_hub_reports_missing_model_manifest_without_losing_status(tmp_path, monkeypatch):
    monkeypatch.setattr(pixal_models, "MANIFEST", tmp_path / "pixal3d-models.json")
    monkeypatch.setattr(components, "torch_build", lambda: components.ROCM)
    download = multiview.BackgroundDownload(tmp_path)
    result = download.snapshot()
    assert not result["available"] and "Restore the ROCm manifest pixal3d-models.json" in result["error"]
    with pytest.raises(ToolError, match="Restore the ROCm manifest"):
        download.start()


def test_hip_warmup_skips_disabled_linears_and_runs_production_row_product(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    module = runpy.run_path(str(paths.PIXAL3D_DIR / "pixal3d/calibrate.py"))
    warm = module["_warm_hi3d"]
    monkeypatch.setitem(warm.__globals__, "_hi3d_code", lambda: paths.CODE)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    torch = SimpleNamespace(version=SimpleNamespace(hip="7"), nn=None, no_grad=nullcontext,
                            Generator=Mock(), tensor=Mock(), int32="int32", cuda=SimpleNamespace(synchronize=Mock()))
    probe = Mock(side_effect=AssertionError("disabled Hi3D linears checked the card"))
    modules = SimpleNamespace(int8=SimpleNamespace(policy=lambda: "detail", hi3d_enabled=lambda: False, available=probe),
                              int8mm=None, fused=SimpleNamespace(MODE="off"))
    row_product = Mock(return_value=32)
    for name, value in {
        "torch": torch, "pixal3d.modules": modules,
        "pixal3d.staged": SimpleNamespace(hi3d=SimpleNamespace(accelerate=Mock(), STRUCTURES=())),
        "sparc3d.nn": SimpleNamespace(fused=None, int8_linear=None),
        "sparc3d.nn.sparse.attention": SimpleNamespace(int8_attention=SimpleNamespace(state=lambda: {"ok": False})),
        "sparc3d.ops.triton.voxelize": SimpleNamespace(coarse_voxelize=Mock()),
        "sparc3d.ops.triton.row_product": SimpleNamespace(warm_row_products=row_product),
    }.items():
        monkeypatch.setitem(sys.modules, name, value)
    stages = {}
    assert warm("mock-device", stages) == 34
    assert stages == dict(hi3d_int8=0, hi3d_fused=0, hi3d_attention=0, hi3d_voxelize=2, hi3d_row_product=32)
    probe.assert_not_called()
    row_product.assert_called_once_with("mock-device")
