"""The resolved upstream Pixal3D model set, pinned for the ROCm installer and optional multi-view download."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import functools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import zipfile

from .. import paths
from . import models, rocm_manifests

MANIFEST = Path(__file__).with_name("pixal3d-models.json")
PIXAL = "TencentARC/Pixal3D"
NAF = "torch/hub/valeoai_NAF_main"
NAF_WEIGHTS = "torch/hub/checkpoints/naf_release.pth"


def pins():
    return rocm_manifests.load(MANIFEST)


def __getattr__(name):
    # Keep the standalone fork installer and earlier attestation scripts compatible.
    if name == "PINS":
        return pins()
    raise AttributeError(name)


def snapshot(root, repo):
    return models.hf_repo_folder(root / "hub", repo) / "snapshots" / pins()["hf"][repo]


def _files(root, mv):
    if mv:
        return {snapshot(root, PIXAL) / rel: pin for rel, pin in pins()["multi_view"].items()}
    return {root / rel: pin for rel, pin in pins()["files"].items()}


def _signature(path):
    stat = path.stat()
    # Linking a shared HF blob into another installation, chmod and chown all move ctime.
    signature = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
    if stat.st_size <= 65536:
        signature.append(models.sha256_file(path))
    return signature


def _tree_signature(folder):
    return {p.relative_to(folder).as_posix(): _signature(p) for p in folder.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


def _receipt(root, mv):
    return root / (".spellcast-mv-verified.json" if mv else ".spellcast-models-verified.json")


def _state(root, mv):
    files = {}
    for path, (size, digest) in _files(root, mv).items():
        sig = _signature(path)
        if sig[2] != size:
            raise models.ChecksumError(f"{path}: expected {size} bytes, found {sig[2]}")
        files[str(path.relative_to(root))] = [sig, digest]
    if not mv:
        files[NAF] = [_tree_signature(root / NAF), pins()["naf"]["tree_sha256"]]
    return files


def _read_receipt(root, mv):
    """Read the last verified signatures, including receipts with ctime in their fifth slot."""
    try:
        entries = json.loads(_receipt(root, mv).read_text())
        for name, (signature, _) in entries.items():
            signatures = signature.values() if name == NAF else (signature,)
            for sig in signatures:
                if isinstance(sig, list) and len(sig) >= 5 and isinstance(sig[4], int):
                    del sig[4]
        return entries
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _refs_current(root, mv):
    for repo in ([PIXAL] if mv else pins()["hf"]):
        ref = models.hf_repo_folder(root / "hub", repo) / "refs/main"
        if ref.read_text().strip() != pins()["hf"][repo]:
            return False
    return True


@functools.lru_cache(maxsize=64)
def _weight_digest(path, signature):
    # Cache the slow read between status polls. Its key includes ctime while the receipt
    # is stale, so editing a damaged file can retry even when its mtime was restored.
    return models.sha256_file(path)


def verified(root, mv=False):
    """Reconcile installed files locally. Only a stale or absent receipt needs further verification."""
    try:
        if not _refs_current(root, mv):
            return False
        previous = _read_receipt(root, mv)
        current = _state(root, mv)
        if previous == current:
            return True
        for rel, entry in current.items():
            if previous.get(rel) == entry:
                continue
            sig, expected = entry
            if rel == NAF:
                digest = models.tree_digest(root / rel)
            elif len(sig) > 4:
                digest = sig[4]  # small files were hashed while collecting their signatures
            else:
                path = root / rel
                digest = _weight_digest(path, (*sig, path.stat().st_ctime_ns))
            if digest != expected:
                return False
        # Provisioning may run concurrently. Recheck the files before publishing the snapshot.
        if current != _state(root, mv) or not _refs_current(root, mv):
            return False
        try:
            paths.write_text_atomic(_receipt(root, mv), json.dumps(current))
        except OSError:
            pass  # A read-only or full disk can still serve locally verified models.
        return True
    except (OSError, ValueError):
        return False


# Status polls and job admission share one verifier. Bound disk I/O even if both model groups are stale.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pixal-model-check")
_pending = {}
_pending_lock = threading.Lock()


def verification_status(root, mv=False, *, wait=False):
    """True or False for a settled check, None while the hub verifies changed weights off its event loop."""
    root = root.resolve()
    key = (root, mv)
    while True:
        try:
            if not _refs_current(root, mv):
                return False
            current = _state(root, mv)
            previous = _read_receipt(root, mv)
            if previous == current:
                with _pending_lock:
                    if key in _pending and _pending[key][1].done():
                        del _pending[key]
                return True
            # Retry a failed check when bytes might have changed, even if the artist restored mtime.
            ctimes = [(root / rel).stat().st_ctime_ns for rel in current if rel != NAF]
        except (OSError, ValueError):
            return False
        stamp = (current, previous, ctimes)
        with _pending_lock:
            old, task = _pending.get(key, (None, None))
            if task is None or task.done():
                if task is not None and old == stamp:
                    return task.result()
                task = _executor.submit(verified, root, mv)
                _pending[key] = (stamp, task)
        if not wait:
            return None
        task.result()  # recheck the caller's current signatures before returning


def _matches(path, pin):
    return path.is_file() and path.stat().st_size == pin[0] and models.sha256_file(path) == pin[1]


def _archive(root, folder, log):
    name = folder + ".zip"
    url = "https://github.com/IgorAherne/TRELLIS.2-stableprojectorz/releases/download/extra-models/" + name
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / name
        models.download_file(url, archive, *pins()["archives"][folder], log)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(tmp)  # archive already pinned by size and SHA-256
        for rel, pin in pins()["files"].items():
            if rel.startswith(folder + "/") and not _matches(Path(tmp) / rel, pin):
                raise models.ChecksumError(f"{name}: {rel} differs from its pinned SHA-256")
        # Keep upstream's complete mirrored folder including its licence.
        dest = root / folder
        dest.mkdir(exist_ok=True)
        for file in (Path(tmp) / folder).iterdir():
            os.replace(file, dest / file.name)


@contextmanager
def _group_lock(root, mv):
    import fcntl  # ROCm installs run on Linux.

    root.mkdir(parents=True, exist_ok=True)
    with _receipt(root, mv).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ensure(root, mv=False, log=print):
    """Verify old caches before use, resume the pinned HF downloads, then publish offline refs and a receipt."""
    with _group_lock(root, mv):
        _ensure_locked(root, mv, log)


def _discard_copies(source):
    if source.suffix == ".safetensors":
        for suffix in (".model-dtypes.safetensors", ".int8.model-dtypes.safetensors"):
            source.with_suffix(suffix).unlink(missing_ok=True)


def _rebuild_copies(root, folder):
    env = dict(os.environ, HF_HOME=str(root), TORCH_HOME=str(root / "torch"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1")
    subprocess.run([str(paths.venv_python(paths.PIXAL3D)), "-m", models.PIXAL3D_COPIES_MODULE, str(folder)],
                   cwd=paths.PIXAL3D_DIR, env=env, check=True)


def full_repair(root, mv=False, log=print):
    """Hash every installed source and regenerate both derived formats from the verified checkpoints."""
    root = root.resolve()
    folder = snapshot(root, PIXAL)
    with ExitStack() as locks:
        # The copy builder walks both pipelines. Keep both groups stable until it finishes.
        for group in (False, True):
            locks.enter_context(_group_lock(root, group))
        groups = [False]
        if mv or _receipt(root, True).exists() or (folder / "pipeline_mv.json").exists():
            groups.append(True)
        # Release the derived storage before repairs need room. A failed rebuild falls back to source.
        for group in groups:
            for source in _files(root, group):
                if source.is_relative_to(folder):
                    _discard_copies(source)
        for group in groups:
            _ensure_locked(root, group, log)
        _rebuild_copies(root, folder)


def _restore_hf(root, folder, repo, path, pin, log):
    from huggingface_hub import hf_hub_download

    name = path.relative_to(folder).as_posix()
    revision = pins()["hf"][repo]
    log(f"Downloading {repo} at {revision}: {name}")
    if not path.exists() and not path.is_symlink():
        hf_hub_download(repo, name, revision=revision, cache_dir=str(root / "hub"))
        if _matches(path, pin):
            return
    # HF may replace a cache blob without updating an existing plain or hard-linked snapshot entry.
    # Stage on the snapshot filesystem and verify independent bytes before exchanging the directory entry.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        hf_hub_download(repo, name, revision=revision, local_dir=tmp, force_download=True)
        replacement = Path(tmp) / name
        if not _matches(replacement, pin):
            raise models.ChecksumError(f"{path}: expected SHA-256 {pin[1]}")
        _discard_copies(path)
        os.replace(replacement, path)


def _ensure_locked(root, mv, log):
    files = _files(root, mv)
    # Take a stat signature before and after hashing. Never attest bytes replaced during verification.
    signatures = {}
    for path, pin in files.items():
        before = _signature(path) if path.is_file() else None
        if _matches(path, pin) and before == _signature(path):
            signatures[path] = before
    if len(signatures) != len(files):
        _receipt(root, mv).unlink(missing_ok=True)
    for folder in pins()["archives"] if not mv else ():
        if any(path not in signatures and path.parent == root / folder for path in files):
            _archive(root, folder, log)
    for repo in ([PIXAL] if mv else pins()["hf"]):
        folder = snapshot(root, repo)
        for path in files:
            if path not in signatures and path.is_relative_to(folder):
                _restore_hf(root, folder, repo, path, files[path], log)
    if not mv:
        naf = pins()["naf"]
        if models.tree_digest(root / NAF) != naf["tree_sha256"]:
            rev = naf["revision"]
            models.download_code(f"https://github.com/valeoai/NAF/archive/{rev}.zip", f"NAF-{rev}/",
                                 naf["tree_sha256"], root / NAF, "NAF source", log)
        if root / NAF_WEIGHTS not in signatures:
            models.download_file("https://github.com/valeoai/NAF/releases/download/model/naf_release.pth",
                                 root / NAF_WEIGHTS, *files[root / NAF_WEIGHTS], log)
    state = _state(root, mv)
    for path, pin in files.items():
        sig = _signature(path)
        if signatures.get(path) != sig and not _matches(path, pin):
            raise models.ChecksumError(f"{path}: expected SHA-256 {pin[1]}")
        if sig != _signature(path) or state.get(str(path.relative_to(root))) != [sig, pin[1]]:
            raise OSError(f"{path} changed during verification; retry")
    if not mv and models.tree_digest(root / NAF) != pins()["naf"]["tree_sha256"]:
        raise models.ChecksumError("NAF source differs from its pinned tree")
    for repo in ([PIXAL] if mv else pins()["hf"]):
        ref = models.hf_repo_folder(root / "hub", repo) / "refs/main"
        paths.write_text_atomic(ref, pins()["hf"][repo])
    paths.write_text_atomic(_receipt(root, mv), json.dumps(state))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify and provision the pinned ROCm Pixal3D weights.")
    parser.add_argument("root", type=Path)
    parser.add_argument("--mv", action="store_true", help="provision the optional multi-view weights")
    parser.add_argument("--full-repair", action="store_true",
                        help="verify all installed sources and rebuild dtype and int8 copies on the CPU")
    args = parser.parse_args()
    (full_repair if args.full_repair else ensure)(args.root, mv=args.mv)
