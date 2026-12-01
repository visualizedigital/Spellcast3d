"""Hi3D's models by the app's own pins (install/models.py HI3D_SOURCES / HI3D_FILES) into paths.MODELS_HI3D, sha256 checked."""
import hashlib, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from spellcast import paths
from spellcast.install import models
from huggingface_hub import hf_hub_download
dest = paths.MODELS_HI3D; dest.mkdir(parents=True, exist_ok=True); print("into", dest, flush=True)
for rel, (repo, rev, path) in models.HI3D_SOURCES.items():
    size, sha = models.HI3D_FILES[rel]; out = dest / rel
    if out.is_file() and out.stat().st_size == size:
        print("have", rel, flush=True); continue
    got = Path(hf_hub_download(repo, path, revision=rev, cache_dir=str(dest / ".hf-cache")))
    h = hashlib.sha256()
    with open(got, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""): h.update(block)
    if h.hexdigest() != sha: sys.exit(f"CHECKSUM MISMATCH {rel}")
    out.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(got, out); got.unlink(missing_ok=True)
    print("ok", rel, size, flush=True)
shutil.rmtree(dest / ".hf-cache", ignore_errors=True); print("all Hi3D models ok", models.hi3d_on_disk(dest), flush=True)
