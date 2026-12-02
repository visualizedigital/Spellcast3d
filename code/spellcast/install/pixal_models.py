"""The resolved upstream Pixal3D model set, pinned for the ROCm installer and optional multi-view download."""
import functools
import json
import os
from pathlib import Path
import tempfile
import zipfile

from .. import paths
from . import models

MANIFEST = Path(__file__).with_name("pixal3d-models.json")
PINS = json.loads(MANIFEST.read_text())
PIXAL = "TencentARC/Pixal3D"
NAF = "torch/hub/valeoai_NAF_main"
NAF_WEIGHTS = "torch/hub/checkpoints/naf_release.pth"


def snapshot(root, repo):
    return models.hf_repo_folder(root / "hub", repo) / "snapshots" / PINS["hf"][repo]


def _files(root, mv):
    if mv:
        return {snapshot(root, PIXAL) / rel: pin for rel, pin in PINS["multi_view"].items()}
    return {root / rel: pin for rel, pin in PINS["files"].items()}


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
        files[NAF] = [_tree_signature(root / NAF), PINS["naf"]["tree_sha256"]]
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
    for repo in ([PIXAL] if mv else PINS["hf"]):
        ref = models.hf_repo_folder(root / "hub", repo) / "refs/main"
        if ref.read_text().strip() != PINS["hf"][repo]:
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


def _matches(path, pin):
    return path.is_file() and path.stat().st_size == pin[0] and models.sha256_file(path) == pin[1]


def _archive(root, folder, log):
    name = folder + ".zip"
    url = "https://github.com/IgorAherne/TRELLIS.2-stableprojectorz/releases/download/extra-models/" + name
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / name
        models.download_file(url, archive, *PINS["archives"][folder], log)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(tmp)  # archive already pinned by size and SHA-256
        for rel, pin in PINS["files"].items():
            if rel.startswith(folder + "/") and not _matches(Path(tmp) / rel, pin):
                raise models.ChecksumError(f"{name}: {rel} differs from its pinned SHA-256")
        # Keep upstream's complete mirrored folder including its licence.
        dest = root / folder
        dest.mkdir(exist_ok=True)
        for file in (Path(tmp) / folder).iterdir():
            os.replace(file, dest / file.name)


def ensure(root, mv=False, log=print):
    """Verify old caches before use, resume the pinned HF downloads, then publish offline refs and a receipt."""
    root.mkdir(parents=True, exist_ok=True)
    import fcntl  # ROCm installs run on Linux. Serialize same-group repairs and archive replacements.
    with _receipt(root, mv).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _ensure_locked(root, mv, log)


def _ensure_locked(root, mv, log):
    files = _files(root, mv)
    # Take a stat signature before and after hashing. Never attest bytes replaced during verification.
    signatures = {}
    for path, pin in files.items():
        before = _signature(path) if path.is_file() else None
        if _matches(path, pin) and before == _signature(path):
            signatures[path] = before
    for folder in PINS["archives"] if not mv else ():
        if any(path not in signatures and path.parent == root / folder for path in files):
            _archive(root, folder, log)
    for repo in ([PIXAL] if mv else PINS["hf"]):
        folder = snapshot(root, repo)
        for path in files:
            if path not in signatures and path.is_relative_to(folder):
                from huggingface_hub import hf_hub_download

                log(f"Downloading {repo} at {PINS['hf'][repo]}: {path.relative_to(folder)}")
                hf_hub_download(repo, path.relative_to(folder).as_posix(), revision=PINS["hf"][repo],
                                cache_dir=str(root / "hub"), force_download=path.is_file())
    if not mv:
        naf = PINS["naf"]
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
    if not mv and models.tree_digest(root / NAF) != PINS["naf"]["tree_sha256"]:
        raise models.ChecksumError("NAF source differs from its pinned tree")
    for repo in ([PIXAL] if mv else PINS["hf"]):
        ref = models.hf_repo_folder(root / "hub", repo) / "refs/main"
        paths.write_text_atomic(ref, PINS["hf"][repo])
    paths.write_text_atomic(_receipt(root, mv), json.dumps(state))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify and provision the pinned ROCm Pixal3D weights.")
    parser.add_argument("root", type=Path)
    parser.add_argument("--mv", action="store_true", help="provision the optional multi-view weights")
    args = parser.parse_args()
    ensure(args.root, mv=args.mv)
