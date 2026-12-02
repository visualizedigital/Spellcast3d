"""Read release metadata only when a ROCm consumer requests it."""
from functools import lru_cache
import json
from pathlib import Path
import re

from .runner import InstallError


def _hash(value, length):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _pin(size, digest):
    return type(size) is int and size > 0 and _hash(digest, 64)


def _model_manifest(data):
    from .components import _pixal3d_hf_files
    from .models import PIXAL3D_MULTI_VIEW_FILES

    hf = data["hf"]
    if (set(hf) != {"TencentARC/Pixal3D", "Ruicheng/moge-2-vitl"} or not all(_hash(r, 40) for r in hf.values())
            or not _hash(data["naf"]["revision"], 40) or not _hash(data["naf"]["tree_sha256"], 64)
            or set(data["archives"]) != {"RMBG-2.0", "dinov3"}
            or set(data["multi_view"]) != set(PIXAL3D_MULTI_VIEW_FILES)):
        return False
    required = {"torch/hub/checkpoints/naf_release.pth", "dinov3/model.safetensors", "dinov3/config.json",
                "dinov3/preprocessor_config.json", "RMBG-2.0/model.safetensors", "RMBG-2.0/config.json",
                "RMBG-2.0/preprocessor_config.json", "RMBG-2.0/BiRefNet_config.py", "RMBG-2.0/birefnet.py"}
    for repo, revision in hf.items():
        folder = f"hub/models--{repo.replace('/', '--')}/snapshots/{revision}"
        names = _pixal3d_hf_files() if repo == "TencentARC/Pixal3D" else ("model.pt",)
        required.update(f"{folder}/{name}" for name in names)
    if not required <= data["files"].keys():
        return False
    for group in ("files", "multi_view", "archives"):
        for name, pin in data[group].items():
            if not name or Path(name).is_absolute() or ".." in Path(name).parts or not _pin(*pin):
                return False
    return True


def _wheel_manifest(data):
    wheels = data["wheels"]
    return (data["arch"] == "gfx1201" and isinstance(data["torch"], str) and "+rocm" in data["torch"]
            and isinstance(data["cxx11_abi"], bool)
            and set(wheels) == {"cumesh", "flex_gemm", "nvdiffrast", "nvdiffrec_render", "o_voxel"}
            and all(Path(p["file"]).name == p["file"] and p["file"].endswith(".whl")
                    and p["url"].startswith("https://") and _pin(p["bytes"], p["sha256"]) for p in wheels.values()))


@lru_cache(maxsize=2)
def load(path, *, wheels=False):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not (_wheel_manifest(data) if wheels else _model_manifest(data)):
            raise ValueError("incomplete or invalid pins")
        return data
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise InstallError(f"Restore the ROCm manifest {path.name} from this Spellcast3D release "
                           f"and retry provisioning ({error}).") from error
