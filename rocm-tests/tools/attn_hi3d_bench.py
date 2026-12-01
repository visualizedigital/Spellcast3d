"""Benchmark Hi3D attention at two captured pass-3 shapes. See attn_hi3d_job.sh for the locked runs."""
import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import sys
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/hi3d"))
from sparc3d.nn.sparse.attention import int8_attention
from sparc3d.nn.sparse.attention.backend import sdpa_spans

HEADS, DIM = 22, 96
SCALE = DIM ** -0.5
# M, N, warps, stages. Include the original CUDA tile as a control.
TILES = [(128, 64, 4, 3)] + [
    (m, n, w, stages)
    for m, n, w in [(32, 32, 2), (32, 32, 4), (32, 64, 4), (64, 32, 4), (64, 64, 4), (64, 64, 8), (128, 64, 4)]
    for stages in (1, 2)
]


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)


def pass3(path):
    pattern = r"\[HI3D\] attention pass 3: queries=(\d+) keys=(\d+) heads=(\d+) dim=(\d+)"
    shapes = set(re.findall(pattern, path.read_text()))
    if len(shapes) != 1:
        raise ValueError(f"{path}: expected one distinct pass-3 attention shape, found {shapes}")
    n, keys, heads, dim = map(int, shapes.pop())
    if (heads, dim) != (HEADS, DIM) or min(n, keys) < 1:
        raise ValueError(f"{path}: unexpected shape {(n, keys, heads, dim)}")
    return n, keys


def packed(n, keys, cross, device="cuda"):
    options = dict(dtype=torch.float16, device=device)
    if cross:
        q = torch.randn((n, HEADS, DIM), **options)
        k, v = torch.randn((keys, 2, HEADS, DIM), **options).unbind(1)
        return q, k, v
    return torch.randn((n, 3, HEADS, DIM), **options).unbind(1)


def views(qkv, layout):
    args = tuple(x.transpose(0, 1).unsqueeze(0) for x in qkv)
    if layout == "contiguous":
        return tuple(x.contiguous() for x in args)
    if layout == "pad128":
        return tuple(F.pad(x, (0, 32)) for x in args)
    return args


def direct(args):
    out = F.scaled_dot_product_attention(*args, scale=SCALE)
    return out[0].transpose(0, 1)[:, :, :DIM]


def current(qkv):
    q, k, v = qkv
    return sdpa_spans(q, k, v, [0, len(q)], [0, len(k)])


def copy_baseline(qkv):
    """The original single-span SDPA implementation, kept as a stable control after optimizing sdpa_spans."""
    q, k, v = qkv
    qs, ks = slice(0, len(q)), slice(0, len(k))
    out = torch.empty_like(q)
    out[qs] = F.scaled_dot_product_attention(
        q[qs].transpose(0, 1)[None], k[ks].transpose(0, 1)[None], v[ks].transpose(0, 1)[None]
    )[0].transpose(0, 1)
    return out


def errors(out, ref):
    # Bound temporary fp32 storage even for the barn. Ratios use all elements.
    sums = ref.new_zeros(3, dtype=torch.float64)
    high = ref.new_zeros((), dtype=torch.float32)
    for a, b in zip(out.split(512), ref.split(512)):
        diff = a.float() - b.float()
        sums += torch.stack((diff.square().sum(), b.float().square().sum(), diff.count_nonzero()))
        high = torch.maximum(high, diff.abs().amax())
    sse, energy, unequal = sums.tolist()
    absolute = high.item()
    finite = math.isfinite(sse) and math.isfinite(absolute) and math.isfinite(energy)
    return dict(finite=finite, max_abs=absolute if finite else None, different=int(unequal),
                rel_l2=math.sqrt(sse / max(energy, 1e-30)) if finite else None)


def safe_backend(args):
    selected = SDPBackend(torch._fused_sdp_choice(*args, scale=SCALE))
    scores = HEADS * args[0].shape[-2] * args[1].shape[-2]
    if selected == SDPBackend.MATH and scores * 4 > 512 * 2**20:
        raise RuntimeError("default selected math SDPA with >512 MiB of dense fp32 scores per buffer")
    return selected.name


def measure(cases, ref, data, reps):
    """Warm each variant twice, then interleave synchronized single calls. Include the caller's flatten."""
    working = {}
    for name, (call, ctx) in cases.items():
        try:
            with ctx():
                with record_assembly(name, data):
                    out = call()
                info = errors(out, ref)
                info["out_stride"] = out.stride()
                del out
                call().reshape(len(ref), -1)
                torch.cuda.synchronize()
                if info["finite"]:
                    working[name] = (call, ctx, info, [])
                else:
                    emit("invalid", variant=name, **data, **info)
        except (RuntimeError, triton.TritonError) as exc:
            if int8_attention._card_failure(exc):
                raise
            emit("unavailable", variant=name, error=str(exc), **data)

    rng = random.Random(42)
    for _ in range(reps):
        order = list(working)
        rng.shuffle(order)
        for name in order:
            call, ctx, _, times = working[name]
            with ctx():
                start = time.perf_counter()
                call().reshape(len(ref), -1)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - start))

    for name, (_, _, info, times) in working.items():
        ms = median(times)
        emit("timing", variant=name, ms=round(ms, 4), samples_ms=[round(t, 4) for t in times],
             tflops=round(4 * HEADS * DIM * len(ref) * data["nk"] / (ms * 1e9), 2), **data, **info)
    return working.keys()


def sdpa_cases(qkv, data):
    cases = {}
    # Prepacked is a kernel/layout diagnostic. In the contiguous and padded end-to-end rows, copies are timed.
    prepacked = views(qkv, "contiguous")
    for backend, ctx in [("default", nullcontext), ("flash", lambda: sdpa_kernel(SDPBackend.FLASH_ATTENTION))]:
        for layout in ("current-copy", "strided-direct", "contiguous", "prepacked", "pad128"):
            name = f"{backend}/{layout}"
            try:
                with ctx():
                    args = prepacked if layout == "prepacked" else views(qkv, layout)
                    selected = safe_backend(args)
                    emit("dispatch", variant=name, selected=selected, sdpa_stride=[x.stride() for x in args], **data)
                    del args
            except RuntimeError as exc:
                if int8_attention._card_failure(exc):
                    raise
                emit("unavailable", variant=name, error=str(exc), **data)
                continue
            if layout == "current-copy":
                call = partial(copy_baseline, qkv)
            elif layout == "strided-direct":
                call = partial(current, qkv)
            elif layout == "prepacked":
                call = partial(direct, prepacked)
            else:
                call = lambda layout=layout: direct(views(qkv, layout))
            cases[name] = call, ctx
    return cases


def assembly(path):
    asm = path.read_text()

    def metadata(key):
        match = re.search(r"^\s*\." + key + r":\s*(\d+)", asm, re.MULTILINE)
        return int(match[1]) if match else None

    return dict(path=str(path), int8_wmma=len(re.findall(r"^\s*v_wmma_i32_16x16x16_iu8", asm, re.MULTILINE)),
                vgprs=metadata("vgpr_count"), vgpr_spills=metadata("vgpr_spill_count"),
                sgpr_spills=metadata("sgpr_spill_count"), scratch_bytes=metadata("private_segment_fixed_size"))


@contextmanager
def record_assembly(name, data):
    """Capture the binary actually launched on the untimed first call, including in-memory cache hits."""
    if not name.startswith("int8/"):
        yield
        return
    jit = int8_attention._build()["attn"]
    run = jit.run

    def capture(*args, **kwargs):
        compiled = run(*args, **kwargs)
        path = Path(compiled.metadata_group["attn_kernel.amdgcn"])
        emit("assembly", variant=name, **data, **assembly(path))
        return compiled

    with patch.object(jit, "run", capture):
        yield


def sweep(shapes, reps, suite):
    checked = {}
    for prop, (n, keys) in shapes:
        for cross in (False, True):
            nk = keys if cross else n
            data = dict(prop=prop, attention="cross" if cross else "self", nq=n, nk=nk)
            torch.manual_seed(42)
            qkv = packed(n, keys, cross)
            safe_backend(views(qkv, "strided"))
            ref = copy_baseline(qkv)
            if suite == "sdpa":
                done = measure(sdpa_cases(qkv, data), ref, data, reps)
                if "default/current-copy" not in done:
                    raise RuntimeError("current path did not finish")
            else:
                # The launcher never sees these process-local tile overrides.
                for tile in TILES:
                    (int8_attention.BLOCK_M, int8_attention.BLOCK_N,
                     int8_attention.WARPS, int8_attention.STAGES) = tile
                    if tile not in checked:
                        ok, why = int8_attention.self_check(torch.device("cuda"))
                        checked[tile] = ok
                        emit("self_check", tile=tile, passed=ok, why=why)
                    if checked[tile]:
                        cases = {"sdpa-control": (partial(copy_baseline, qkv), nullcontext)}
                        for mode in (True, False):
                            cases[f"int8/pv_{'fp16' if mode else 'fp32'}"] = (
                                partial(int8_attention.attention, *qkv, pv_f16=mode), nullcontext)
                        measure(cases, ref, dict(tile=tile, **data), reps)
            del ref, qkv
    if suite == "int8" and not any(checked.values()):
        raise RuntimeError("all tile configurations failed the production self-check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("drone", "barn"):
        parser.add_argument(f"--{name}-log", required=True, type=Path)
    parser.add_argument("--suite", choices=("sdpa", "int8"), required=True)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("warm medians require at least three timed samples")
    shapes = [(name, pass3(getattr(args, name + "_log"))) for name in ("drone", "barn")]
    props = torch.cuda.get_device_properties(0)
    emit("run", suite=args.suite, reps=args.reps, shapes=shapes, torch=torch.__version__,
         hip=torch.version.hip, triton=triton.__version__, device=props.name, arch=props.gcnArchName)
    with torch.inference_mode():
        sweep(shapes, args.reps, args.suite)


if __name__ == "__main__":
    main()
