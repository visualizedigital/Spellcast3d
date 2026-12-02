"""Replay the frozen bunker in a fresh process and audit RowProduct disk-cache hits."""

import argparse
import json
import os
from pathlib import Path
import shutil

from hi3d_field_replay import ROOT, load_decoder


def calibration(receipt=None):
    """Find a completed installer calibration that recorded the new product stage."""
    main = ROOT / "code/pixal3d/calibration.json"
    if receipt:
        candidates = [receipt.resolve()]
    else:
        receipts = list((ROOT / "projects/gpu-jobs").glob("fix-installer*/**/calibration.json"))
        candidates = sorted((p for p in [main, *receipts] if p.is_file()), key=lambda p: p.stat().st_mtime,
                            reverse=True)
    for path in candidates:
        record = json.loads(path.read_text())
        stage = record.get("triton", {})
        calls = stage.get("warmed", {}).get("hi3d_row_product", {}).get("calls", 0)
        if record.get("complete") and record.get("arch") == "gfx1201" and calls > 0:
            cache = (ROOT / "code/venvs/pixal3d" if path == main else path.parent / "venv") / "triton-cache"
            return path, cache, calls, stage["cache_files"]
    raise RuntimeError("Run the updated ROCm installer calibration first (missing completed hi3d_row_product stage)")


def replay(run, receipt=None):
    receipt, source, calls, files = calibration(receipt)
    # Seed only receipt-backed products. A cache miss writes into the new job directory.
    binaries = {key for key in files if Path(key).name == "_row_product.hsaco"}
    if not binaries:
        raise RuntimeError(f"No RowProduct binaries in {receipt}")
    cache = run / "triton-cache"
    cache.mkdir()
    for key in binaries:
        binary = source / key
        if binary.stat().st_size != files[key]:
            raise RuntimeError(f"Recorded binary size differs for {binary}")
        shutil.copytree(binary.parent, cache / Path(key).parent, copy_function=os.link)
    os.environ["TRITON_CACHE_DIR"] = str(cache)
    os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = str(ROOT / "code/pixal3d/autotune_cache.json")

    import torch
    from triton import knobs

    events = []

    def observe(*, src, cache_hit, metadata_group, **kwargs):
        if "_row_product.hsaco" in metadata_group:
            binary = Path(metadata_group["_row_product.hsaco"])
            key = f"{binary.parent.name}/{binary.name}"
            # The pinned AMD backend specializes the first pointer (X) on its backing storage range.
            attrs = dict(src.attrs.get((0,), []))
            widths = {src.fn.arg_names[i]: v for (i,), v in src.constants.items()}
            events.append(dict(binary=key, hit=cache_hit, recorded=key in binaries,
                               cin=widths["K"], cout=widths["N"], small_storage=attrs.get("tt.pointer_range") == 32))

    knobs.compilation.listener = observe
    latent = ROOT / "projects/gpu-jobs/fix-hi3d/frozen/bunker-p3.pt"
    decoder, frozen, digest, arch = load_decoder(latent, 12288)
    field = decoder(frozen["coords"].to(decoder.device), frozen["feats"].to(decoder.device), frozen["structure"])
    try:
        torch.cuda.synchronize(decoder.device)
        expected = {(128, 128, True), (128, 40, True), (128, 40, False)}
        observed = {(e["cin"], e["cout"], e["small_storage"]) for e in events}
        passed = (field.n == 6_602_160 and expected <= observed
                  and all(e["hit"] and e["recorded"] for e in events))
        result = dict(passed=passed, arch=arch, budget_mib=12288, latent_sha256=digest, decoded_rows=field.n,
                      calibration=str(receipt), warmup_calls=calls, recorded_binaries=len(binaries),
                      product_hits=sum(e["hit"] for e in events), product_compiles=sum(not e["hit"] for e in events),
                      events=events)
        (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if not passed:
            raise SystemExit("RowProduct replay did not hit the installer cache for every observed product")
    finally:
        field.free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    replay(args.run.resolve(), args.receipt)
