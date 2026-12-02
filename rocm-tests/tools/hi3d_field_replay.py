"""Decode one frozen Hi3D pass before meshing; compare the complete fields on CPU."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
import weakref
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


def projection_probe(source, fetched, current, get):
    """Reproject one actual slab with the previous tile boundaries, using the same parent rows and weights."""
    import torch

    level, box, fixed_units, _, _ = fetched
    with patch.object(source, "projection_pieces", None):
        old_fetch = source.fetch(level, box)
        old = get(source, old_fetch)
    counts, errors = [], []
    bits = {2: torch.int16, 4: torch.int32}[current.element_size()]
    for i in range(0, len(current), 16384):
        a, b = current[i:i + 16384], old[i:i + 16384]
        counts.append(torch.count_nonzero(a.view(bits) != b.view(bits)))
        errors.append((a.float() - b.float()).abs().max())

    def tiles(units):
        return [source.parent.ranges(p.box)[0] for p in units]

    return dict(box=box, rows=len(current), channels=current.shape[1], dtype=str(current.dtype),
                local_parent_tiles=tiles(old_fetch[2]), fixed_parent_tiles=tiles(fixed_units),
                different_elements=int(torch.stack(counts).sum()), max_abs=float(torch.stack(errors).max()))


def load_decoder(latent, budget):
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
    return decoder, frozen, digest, arch


def decode(latent, budget, out):
    import torch

    decoder, frozen, digest, arch = load_decoder(latent, budget)
    from sparc3d.models.autoencoders import streamed

    device = decoder.device
    large_windows = []
    original = streamed.sparse_conv
    plan_pieces = decoder._pieces
    get = streamed.ChildSource.get
    add = streamed.Moments.add
    stats = streamed.Moments.stats
    samples = {}
    projection = {}
    active_level, pieces = None, None

    def trace_pieces(kind, index, level, *args, **kwargs):
        nonlocal active_level, pieces
        planned = plan_pieces(kind, index, level, *args, **kwargs)
        active_level, pieces = weakref.ref(level), iter(planned)
        return planned

    def fingerprint(label, rows, first, stride=1024):
        # One digest per operation, sampled by whole-level row number even when slabs move.
        sweep = decoder.sweeps[-1]
        name = f"{len(decoder.sweeps) - 1:02d}-{sweep['sweep']}-L{sweep['level']}/{label}"
        if name not in samples:
            samples[name] = hashlib.sha256()
        selected = rows[(-first) % stride::stride].detach().contiguous()
        samples[name].update(selected.view(torch.uint8).cpu().numpy().tobytes())

    def trace_add(moments, rows):
        fingerprint("rows-before-moments", rows, moments.rows)
        return add(moments, rows)

    def trace_stats(moments, norm):
        mean, inv_std = stats(moments, norm)
        # stats() is called before the next sweep starts, so these belong to the input's sweep.
        fingerprint("mean-inv-std", torch.cat((mean, inv_std), dim=1), 0, stride=1)
        return mean, inv_std

    def trace_children(source, fetched):
        current = get(source, fetched)
        sweep = decoder.sweeps[-1]
        if (not projection and sweep["sweep"] == "resnet1" and sweep["slabs"] > 1
                and sweep.get("large_calls", 0) == 1 and sweep["level"] == decoder.decoder.num_stages - 1):
            projection.update(projection_probe(source, fetched, current, get))
        return current

    def record(conv, feats, coords, resolution, large):
        if not large:
            return original(conv, feats, coords, resolution, large)
        large_windows.append([resolution, conv.in_channels, conv.out_channels, len(coords)])
        sweep = decoder.sweeps[-1]
        sweep["large_calls"] = sweep.get("large_calls", 0) + 1
        _, (first, end), at = streamed.piece_rows(active_level(), next(pieces))
        own = slice(at, at + end - first)
        fingerprint("conv-input", feats[own], first)
        result = original(conv, feats, coords, resolution, large)
        fingerprint("conv-output", result[own], first)
        return result

    out.mkdir()
    started = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(patch.object(decoder, "_pieces", trace_pieces))
        stack.enter_context(patch.object(streamed.Moments, "add", trace_add))
        stack.enter_context(patch.object(streamed.Moments, "stats", trace_stats))
        stack.enter_context(patch.object(streamed.ChildSource, "get", trace_children))
        stack.enter_context(patch.object(streamed, "sparse_conv", record))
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
                    large_windows=large_windows, sweeps=decoder.sweeps, old_vs_fixed_projection=projection,
                    fingerprints={key: h.hexdigest() for key, h in samples.items()})
        (out / "decode.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{field.n:,} rows at {budget} MiB in {seconds:.1f} s, {len(large_windows)} large conv windows")
    finally:
        field.free()


def compare(a, b, output, same_budget_control=False, timing_baseline=None):
    left, right = (json.loads((p / "decode.json").read_text()) for p in (a, b))
    result = dict(same_latent=left["latent_sha256"] == right["latent_sha256"],
                  budgets_mib=[left["budget_mib"], right["budget_mib"]],
                  large_calls=[len(d["large_windows"]) for d in (left, right)],
                  different_large_windows=left["large_windows"] != right["large_windows"])
    hashes = [d.get("fingerprints", {}) for d in (left, right)]
    keys = dict.fromkeys([*hashes[0], *hashes[1]])
    result["different_fingerprints"] = [k for k in keys if hashes[0].get(k) != hashes[1].get(k)]
    result["old_vs_fixed_projection"] = [d.get("old_vs_fixed_projection") for d in (left, right)]
    if timing_baseline is not None:
        times = []
        for current in (left, right):
            budget = current["budget_mib"]
            old = json.loads((timing_baseline / str(budget) / "decode.json").read_text())
            same_input = old["latent_sha256"] == current["latent_sha256"]
            durations = [sum(s["seconds"] for s in d["sweeps"] if s.get("large_calls")) for d in (old, current)]
            times.append(dict(budget_mib=budget, same_latent=same_input,
                              same_windows=old["large_windows"] == current["large_windows"],
                              previous_large_s=durations[0], current_large_s=durations[1],
                              previous_decode_s=old["seconds"], current_decode_s=current["seconds"]))
        result["timings"] = times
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
    same_budget = left["budget_mib"] == right["budget_mib"]
    result["same_budget_control"] = same_budget_control
    if same_budget_control:
        expected_windows = same_budget and not result["different_large_windows"]
    else:
        expected_windows = not same_budget and result["different_large_windows"]
    result["pass"] = equal and result["same_latent"] and min(result["large_calls"]) > 0 and expected_windows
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
    check.add_argument("--same-budget-control", action="store_true")
    check.add_argument("--timing-baseline", type=Path)
    args = parser.parse_args()
    if args.command == "decode":
        decode(args.latent, args.budget_mib, args.out)
    else:
        compare(args.a, args.b, args.output, args.same_budget_control, args.timing_baseline)
