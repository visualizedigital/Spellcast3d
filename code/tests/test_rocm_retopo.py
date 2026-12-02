"""ROCm retopology installation and hub support, without a GPU or downloads."""
from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

from spellcast import gpu, paths
from spellcast.adapters.triflow import TriflowAdapter
from spellcast.install import components, preflight, wheels


pytestmark = pytest.mark.skipif(os.name == "nt", reason="gfx1201 wheels are built for Linux")
AMD = gpu.GpuInfo(0, "AMD Radeon RX 9070 XT", 12.0, 16384, None, "rocm", vendor="amd", arch="gfx1201")


@pytest.mark.parametrize(("tool", "names", "downloads"), [
    (components.Lato2(), {"flex_gemm", "o_voxel"}, ()),
    (components.Triflow(), {"flex_gemm", "pyfqmr_triflow"}, ("pyfqmr_triflow",)),
])
def test_retopo_pins_replace_cuda_packages(tool, names, downloads, tmp_path, monkeypatch):
    monkeypatch.setattr(components, "torch_build", lambda: components.ROCM)
    monkeypatch.setattr(paths, "INSTALL_TMP", tmp_path / "reqs")
    monkeypatch.setattr(wheels, "ROCM_DIR", tmp_path / "wheels")
    wheels.ROCM_DIR.mkdir()
    monkeypatch.setattr(wheels, "LINUX_DIR", tmp_path / "cache")
    projects, files = tool._wheel_plan()
    assert projects == downloads and {p.name.split("-")[0] for p in files} == names
    assert tool.supported(AMD) == (True, "")
    assert not tool.supported(replace(AMD, arch="gfx1100"))[0]
    before = tool.fingerprint()
    (wheels.ROCM_DIR / wheels.ROCM_WHEELS["flex_gemm"]["file"]).write_bytes(b"unpublished build")
    assert before == tool.fingerprint()
    validated = []
    def provision(ctx, component, projects):
        validated.extend(projects)
        return wheels.rocm_files(projects)
    monkeypatch.setattr(components, "hip_wheels", provision)
    commands = []
    ctx = SimpleNamespace(dry_run=False, pip=lambda _, *args, **kwargs: commands.append(args))
    tool._pip_packages(ctx)
    assert tuple(validated) == tool.rocm_wheels
    assert set(map(str, files)) <= set(commands[-1])
    lines = [line.split("#", 1)[0] for p in paths.INSTALL_TMP.iterdir() for line in p.read_text().splitlines()]
    assert not any(line.startswith(("spconv", "cumm", "torchsparse", "flash_attn")) for line in lines)


def test_retopo_linux_compiler_and_sdpa(monkeypatch):
    monkeypatch.setattr(gpu, "query_gpus", lambda: [AMD])
    monkeypatch.setattr(preflight, "c_compiler_problem", lambda _: "missing test compiler")
    monkeypatch.setattr(preflight, "system_libraries", lambda: {"libGL.so.1": "", "libX11.so.6": ""})
    report = preflight.Report()
    preflight._check_system(report, [components.Triflow(), components.Lato2(), components.Imesh()], AMD)
    assert set(report.blocked) == {"triflow", "lato2"}
    assert all("missing test compiler" in msg and "GLU" not in msg for msg in report.blocked.values())
    adapter = TriflowAdapter()
    adapter._gpu = AMD
    assert adapter.launch_spec(1234, {}).env["ATTN_BACKEND"] == "sdpa"
