"""Prepare a scratch Phase 2 hub flow for a single Hi3D bunker, with a tap at the VAE input."""

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]


def append(path, code):
    with path.open("a") as f:
        f.write("\n\n" + code + "\n")


def prepare(run):
    scratch = run / "spellcast"
    code = scratch / "code"
    venvs = code / "venvs"
    venvs.mkdir(parents=True)
    for folder in ("tools", "models"):
        (scratch / folder).symlink_to(ROOT / folder)
    for tool in ("hub", "pixal3d"):
        (venvs / tool).symlink_to(ROOT / "code/venvs" / tool)
    (code / "pixal3d").symlink_to(ROOT / "code/pixal3d")
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "code/spellcast", code / "spellcast", ignore=skip)
    package = code / "hi3d/sparc3d"
    shutil.copytree(ROOT / "code/hi3d/sparc3d", package, ignore=skip)

    sys.path.insert(0, str(code))
    from spellcast import paths
    from spellcast.install import components, models

    assert paths.ROOT == scratch
    assert paths.venv_python("pixal3d").is_file()
    assert not components.Pixal3D._missing_in(paths.PIXAL3D_MODELS_LINK)
    assert models.hi3d_on_disk()
    # Scratch inventory for the verified, preinstalled venv and models. This job skips the installer.
    (venvs / "install-state.json").write_text('{"pixal3d": {"status": "installed"}}\n')
    # Derive the single-geometry job from the same API, timeouts, shutdown and served-file checks as phase 2.
    flow = (ROOT / "projects/gpu-jobs/phase2/hub_flow.py").read_text()
    updates = [
        ('job.parents[2] / "rocm-tests" / "refs" / "bunker.png"', repr_path(ROOT / "rocm-tests/refs/bunker.png")),
        ('for geometry in ("pixal3d", "hi3d"):', 'for geometry in ("hi3d",):'),
        ('len(result["runs"]) == 2', 'len(result["runs"]) == 1'),
    ]
    for old, new in updates:
        if flow.count(old) != 1:
            raise ValueError(f"Phase 2 driver has changed at {old}")
        flow = flow.replace(old, new)
    (run / "hub_flow.py").write_text(flow)

    append(package / "pipelines/streamed_decode.py", f"""
from pathlib import Path
_decode = decode_and_extract

def decode_and_extract(vae, latents_coords, latents_feats, structure, **kwargs):
    path = {repr_path(run / "bunker-p3.pt")}
    if structure == 192 and not path.exists():
        tmp = path.with_suffix(".partial")
        torch.save(dict(coords=latents_coords.detach().cpu(), feats=latents_feats.detach().cpu(),
                        structure=structure), tmp)
        tmp.replace(path)
    return _decode(vae, latents_coords, latents_feats, structure, **kwargs)
""")
    # Observe one completed call at each VAE backend through the real hub job.
    append(package / "ops/sparse_backend.py", """
_flex_forward = FlexSubMConv3d._flex
def _observe_flex(self, tensor, data):
    result = _flex_forward(self, tensor, data)
    print("[hi3d capture] flex_gemm returned", flush=True)
    FlexSubMConv3d._flex = _flex_forward
    return result
FlexSubMConv3d._flex = _observe_flex
""")
    append(package / "models/autoencoders/blocks.py", """
def _observe_sdpa(fn):
    def call(*args):
        result = fn(*args)
        print(f"[hi3d capture] {fn.__name__} returned", flush=True)
        globals()[fn.__name__] = fn
        return result
    return call
sdpa_windows = _observe_sdpa(sdpa_windows)
sdpa_spans = _observe_sdpa(sdpa_spans)
""")


def repr_path(path):
    return f"Path({str(path)!r})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    prepare(parser.parse_args().run.resolve())
