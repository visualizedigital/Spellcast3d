"""Decode one frozen Hi3D pass before meshing; compare the complete fields on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BLOCK = 65_536


def save_array(path, tensor):
    first = tensor[:1].detach().cpu().numpy()
    data = np.lib.format.open_memmap(path, mode="w+", dtype=first.dtype, shape=tuple(tensor.shape))
    for i in range(0, len(tensor), BLOCK):
        data[i:i + BLOCK] = tensor[i:i + BLOCK].detach().cpu().numpy()
    data.flush()


def decode(latent, budget, out):
    import torch

    sys.path[:0] = [str(ROOT / "code/hi3d"), str(ROOT / "code/pixal3d")]
    from pixal3d.modules.sparse.conv import tuning
    from sparc3d.models.autoencoders import streamed
    from sparc3d.models.autoencoders.config import load_sparconv_vae
    from sparc3d.ops import sparse_backend
    from sparc3d.pipelines.streamed_decode import BudgetPlan

    device = torch.device("cuda:0")
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    assert torch.version.hip and arch == "gfx1201" and sparse_backend.backend() == "flex_gemm"
    torch.manual_seed(42)
    tuning.install()  # same lookup the staged engine installs at batch entry
    with latent.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    frozen = torch.load(latent, weights_only=True, map_location="cpu")
    assert frozen["structure"] == 192 and len(frozen["coords"]) > 0
    assert frozen["coords"].shape == (len(frozen["feats"]), 4) and frozen["feats"].shape[1] == 32
    vae = load_sparconv_vae(ROOT / "models/hi3d/Hi3Dv1.0/vae", device=device)
    plan = BudgetPlan(budget, device)
    plan.check_floor(len(frozen["coords"]))
    decoder = streamed.StreamedDecoder(vae.decoder, plan, device, trace=True)
    large_windows = []
    original = streamed.sparse_conv

    def record(conv, feats, coords, resolution, large):
        if large:
            large_windows.append([resolution, conv.in_channels, conv.out_channels, len(coords)])
        return original(conv, feats, coords, resolution, large)

    out.mkdir()
    started = time.monotonic()
    with patch.object(streamed, "sparse_conv", record):
        field = decoder(frozen["coords"].to(device), frozen["feats"].to(device), frozen["structure"])
    torch.cuda.synchronize(device)
    seconds = time.monotonic() - started
    try:
        assert field.n > 0 and field.level.coords.shape == (field.n, 3)
        assert field.store.data.shape == (field.n, streamed.DECODED_CHANNELS) and field.matrix.shape == (4, 4)
        for name, tensor in [("coords", field.level.coords), ("values", field.store.data), ("matrix", field.matrix)]:
            save_array(out / f"{name}.npy", tensor)
        meta = dict(latent_sha256=digest, latents=len(frozen["coords"]), structure=frozen["structure"],
                    torch=torch.__version__, arch=arch, budget_mib=budget, decoded=field.n,
                    peak_alloc_mib=decoder.peak_alloc, peak_reserved_mib=decoder.peak_reserved,
                    host_store_mib=decoder.host_peak / 2**20, seconds=seconds,
                    large_windows=large_windows, sweeps=decoder.sweeps)
        (out / "decode.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{field.n:,} rows at {budget} MiB in {seconds:.1f} s, {len(large_windows)} large conv windows")
    finally:
        field.free()


def compare(a, b, output):
    left, right = (json.loads((p / "decode.json").read_text()) for p in (a, b))
    result = dict(same_latent=left["latent_sha256"] == right["latent_sha256"],
                  budgets_mib=[left["budget_mib"], right["budget_mib"]],
                  large_calls=[len(d["large_windows"]) for d in (left, right)],
                  different_large_windows=left["large_windows"] != right["large_windows"])
    equal = True
    for name in ("coords", "matrix", "values"):
        x, y = (np.load(p / f"{name}.npy", mmap_mode="r", allow_pickle=False) for p in (a, b))
        info = result[name] = dict(shapes=[list(x.shape), list(y.shape)], dtypes=[str(x.dtype), str(y.dtype)])
        if x.shape != y.shape or x.dtype != y.dtype:
            equal = False
            continue
        different = nonfinite = sign_flips = 0
        max_error = 0.
        for i in range(0, len(x), BLOCK):
            v, w = x[i:i + BLOCK], y[i:i + BLOCK]
            bits = np.dtype(f"u{v.dtype.itemsize}")
            different += int(np.count_nonzero(v.view(bits) != w.view(bits)))
            nonfinite += int(np.count_nonzero(~np.isfinite(v) | ~np.isfinite(w)))
            if name == "values" and result["coords"].get("different_elements") == 0:
                sign_flips += int(np.count_nonzero((v[:, :8] >= 0) != (w[:, :8] >= 0)))
                delta = np.abs(v - w)
                max_error = max(max_error, float(delta.max(initial=0, where=np.isfinite(delta))))
        info.update(different_elements=different, nonfinite_pairs=nonfinite)
        if name == "values" and result["coords"].get("different_elements") == 0:
            info.update(max_finite_abs_error=max_error, corner_logit_sign_changes=sign_flips)
        equal &= different == 0 and nonfinite == 0
    result["pass"] = (equal and result["same_latent"] and min(result["large_calls"]) > 0
                      and left["budget_mib"] != right["budget_mib"] and result["different_large_windows"])
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if not result["pass"]:
        raise SystemExit("field comparison failed; see the comparison and per-sweep records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("decode")
    run.add_argument("latent", type=Path)
    run.add_argument("budget_mib", type=int)
    run.add_argument("out", type=Path)
    check = sub.add_parser("compare")
    check.add_argument("a", type=Path)
    check.add_argument("b", type=Path)
    check.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "decode":
        decode(args.latent, args.budget_mib, args.out)
    else:
        compare(args.a, args.b, args.output)
