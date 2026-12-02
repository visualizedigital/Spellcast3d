"""Find the first differing row in the bunker's first large convolution and trace its actual ATen operations."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from hi3d_field_replay import ROOT, load_decoder, save_array

BLOCK = 16_384
TARGET = "15-resnet1-L3"


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text())


def cpu(rows):
    return rows.detach().cpu().contiguous().numpy()


def bits(rows):
    return rows.view(np.dtype(f"u{rows.dtype.itemsize}"))


def record_hash(digests, key, tensor):
    h = digests.setdefault(key, hashlib.sha256())
    for block in tensor.split(BLOCK):
        h.update(block.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def store_slab(path, coords, feats):
    path.mkdir()
    save_array(path / "coords.npy", coords)
    save_array(path / "input.npy", feats)


def array(path, name):
    return np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def compare_rows(actual, start, owners, folder, name, witnesses=None):
    """Compare every row to its high-budget owner. Row numbers are absolute, including halo rows."""
    end = start + len(actual)
    count = covered = 0
    first = None
    for slab in owners:
        lo, hi = max(start, slab["core"][0]), min(end, slab["core"][1])
        if lo >= hi:
            continue
        ref = array(folder / str(slab["id"]), name)
        base = slab["core"][0] if name == "output" else slab["window"][0]
        for i in range(lo, hi, BLOCK):
            j = min(hi, i + BLOCK)
            a, b = ref[i - base:j - base], actual[i - start:j - start]
            if isinstance(b, torch.Tensor):
                b = cpu(b)
            assert a.shape == b.shape and a.dtype == b.dtype
            diff = bits(a) != bits(b)
            count += int(np.count_nonzero(diff))
            covered += j - i
            if diff.any():
                row, col = np.unravel_index(diff.argmax(), diff.shape)
                at = dict(row=int(i + row), channel=int(col), high_slab=slab["id"],
                          high_bits=int(bits(a)[row, col]), low_bits=int(bits(b)[row, col]))
                if first is None:
                    first = at
                if witnesses is not None and len(witnesses) < 6 and slab["id"] == first["high_slab"]:
                    witnesses.append(at)
    assert covered == len(actual), (start, end, covered)
    return dict(different_elements=count, first=first)


class SweepComplete(Exception):
    pass


def prefix(run, latent, budget, baseline):
    decoder, frozen, digest, arch = load_decoder(latent, budget)
    from sparc3d.models.autoencoders import streamed

    high = budget == 12288
    folder = run / str(budget)
    folder.mkdir()
    reference = run / "12288"
    owners = None if high else read(reference / "prefix.json")["slabs"]
    old = read(baseline / str(budget) / "decode.json")
    assert old["latent_sha256"] == digest
    slabs, planned, digests, selected = [], [], {}, []
    layer = {}
    samples = {}
    original = streamed.sparse_conv
    pieces = decoder._pieces
    add, stats = streamed.Moments.add, streamed.Moments.stats
    children, latent_level = streamed.sorted_children, decoder._latent_level
    checked_high_halos = []
    if not high:
        for slab in owners:
            for name in ("coords", "input"):
                full = array(reference / str(slab["id"]), name)
                a, b = slab["core"]
                lo, hi = slab["window"]
                for start, rows in [(lo, full[:a-lo]), (b, full[b-lo:hi-lo])]:
                    if len(rows):
                        checked_high_halos.append(dict(slab=slab["id"], kind=name, start=start,
                            **compare_rows(rows, start, owners, reference, name)))

    def stage():
        sweep = decoder.sweeps[-1]
        return f"{len(decoder.sweeps)-1:02d}-{sweep['sweep']}-L{sweep['level']}"

    def trace_latent(*args):
        level, feat, matrix = latent_level(*args)
        record_hash(digests, stage() + "/coords", level.coords)
        record_hash(digests, stage() + "/matrix", matrix)
        return level, feat, matrix

    def trace_children(*args):
        coords, src = children(*args)
        record_hash(digests, stage() + "/coords", coords)
        record_hash(digests, stage() + "/src", src)
        return coords, src

    def trace_add(moments, feat):
        if stage() != TARGET:
            record_hash(digests, stage() + "/features", feat)
        return add(moments, feat)

    def trace_stats(moments, norm):
        mean, inv = stats(moments, norm)
        for key, tensor in [("mean", mean), ("inv_std", inv)]:
            record_hash(digests, stage() + "/" + key, tensor)
        return mean, inv

    def trace_pieces(kind, index, level, *args, **kw):
        result = pieces(kind, index, level, *args, **kw)
        if stage() == TARGET:
            for p in result:
                ranges, core, at = streamed.piece_rows(level, p)
                (window,) = ranges  # the frozen bunker's cuts span whole x layers
                planned.append(dict(id=len(planned), core=core, window=window, at=at))
        return result

    def trace_conv(conv, feats, coords, res, large):
        if stage() != TARGET:
            return original(conv, feats, coords, res, large)
        assert large and len(planned) > len(slabs)
        slab = planned[len(slabs)]
        result = original(conv, feats, coords, res, large)
        lo, hi = slab["core"]
        core = result[slab["at"]:slab["at"] + hi-lo]
        assert slab["window"][1] - slab["window"][0] == len(coords) == len(feats)
        record_hash(samples, "output", core[(-lo) % 1024::1024])
        path = folder / str(slab["id"])
        if not slabs:
            weights = dict(weight=cpu(conv.weight), bias=cpu(conv.bias))
            layer.update(resolution=res, weight_stride=list(conv.weight.stride()),
                         matmul_precision=torch.get_float32_matmul_precision())
            if high:
                np.savez(folder / "weights.npz", **weights)
            else:
                with np.load(reference / "weights.npz") as saved:
                    assert all(np.array_equal(bits(saved[k]), bits(v)) for k, v in weights.items())
        if high:
            store_slab(path, coords, feats)
            save_array(path / "output.npy", core)
        else:
            checks = slab["checks"] = {}
            for name, vals in [("coords", coords), ("input", feats)]:
                checks[name] = compare_rows(vals, slab["window"][0], owners, reference, name)
            probes = [] if not selected else None
            checks["output"] = compare_rows(core, lo, owners, reference, "output", probes)
            if probes:
                store_slab(path, coords, feats)
                selected.extend(dict(low_slab=slab["id"], **p) for p in probes)
        slabs.append(slab)
        if len(slabs) == len(planned):
            raise SweepComplete
        return result

    with ExitStack() as stack:
        for obj, name, fn in [(decoder, "_latent_level", trace_latent), (streamed, "sorted_children", trace_children),
                              (streamed.Moments, "add", trace_add), (streamed.Moments, "stats", trace_stats),
                              (decoder, "_pieces", trace_pieces), (streamed, "sparse_conv", trace_conv)]:
            stack.enter_context(patch.object(obj, name, fn))
        try:
            decoder(frozen["coords"].to(decoder.device), frozen["feats"].to(decoder.device), frozen["structure"])
        except SweepComplete:
            pass
        else:
            raise RuntimeError(f"{TARGET} was not reached")
    assert slabs[0]["core"][0] == 0 and all(a["core"][1] == b["core"][0] for a, b in zip(slabs, slabs[1:]))
    hashes = {k: h.hexdigest() for k, h in digests.items()}
    report = dict(budget=budget, arch=arch, latent_sha256=digest, slabs=slabs, prefix=hashes, witnesses=selected,
                  high_halo_checks=checked_high_halos, **layer)
    report["matches_archived_output_sample"] = samples["output"].hexdigest() == old["fingerprints"][TARGET + "/conv-output"]
    report["matches_archived_windows"] = ([s["window"][1]-s["window"][0] for s in slabs]
                                          == [w[-1] for w in old["large_windows"][:len(slabs)]]
                                          and len(slabs) == old["sweeps"][15]["slabs"])
    write(folder / "prefix.json", report)
    if not high:
        before = read(reference / "prefix.json")["prefix"]
        report["different_prefix_hashes"] = [k for k in dict.fromkeys([*before, *hashes]) if before.get(k) != hashes.get(k)]
        write(run / "bisection.json", report)


class WatchProducts(TorchDispatchMode):
    """Observe the real _chunked gather, mm and index_add_ for a few selected (row, channel) pairs."""
    def __init__(self, coords, probes, window_start, weight):
        super().__init__()
        self.coords, self.weight = coords, weight
        self.probes = [(p["row"] - window_start, p["channel"]) for p in probes]
        self.records = [{} for _ in probes]
        self.center = int(np.prod(weight.shape[1:4])) // 2
        self.center_start = 0
        self.gather = self.last = None

    def save(self, probe_id, offset, slot, source, operand, product, accum):
        row, col = self.probes[probe_id]
        inputs = cpu(operand[slot])
        product_bits = int(bits(cpu(product[slot, col])))
        self.records[probe_id].setdefault(offset, []).append(dict(
            source=self.coords[source].tolist(), input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
            product_bits=product_bits, sum_bits=int(bits(cpu(accum[row, col]))) if accum is not None else product_bits,
            gemm_slot=int(slot), gemm_shape=list(operand.shape), dtype=str(operand.dtype)))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.index.Tensor:
            src, indices = args
            if src.shape == (len(self.coords), self.weight.shape[-1]) and len(indices) == 1:
                self.gather = indices[0]
        elif func in (torch.ops.aten.mm.default, torch.ops.aten.matmul.default):
            operand, rhs = args
            offset = (rhs.data_ptr() - self.weight.data_ptr()) // (self.weight.element_size() * self.weight.shape[-1])
            assert 0 <= offset <= 2 * self.center, (offset, rhs.stride())
            if offset == self.center:
                for k, (row, _) in enumerate(self.probes):
                    slot = row - self.center_start
                    if 0 <= slot < len(operand):
                        self.save(k, offset, slot, row, operand, result, None)
                self.center_start += len(operand)
            else:
                assert self.gather is not None
                self.last = offset, self.gather, operand
                self.gather = None
        elif func == torch.ops.aten.index_add_.default:
            out, dim, target, product = args[:4]
            offset, src, operand = self.last
            assert dim == 0 and len(src) == len(target) == len(product)
            targets = cpu(target)
            for k, (row, _) in enumerate(self.probes):
                for slot in np.flatnonzero(targets == row):
                    self.save(k, offset, int(slot), int(src[int(slot)]), operand, product, out)
            self.last = None
        return result


def layer_trace(run, high, probes, conv, device):
    from sparc3d.ops.sparse_backend import FlexSparseTensor

    budget, side = ("12288", "high") if high else ("8192", "low")
    prefix = read(run / budget / "prefix.json")
    slab_id, = {p[side + "_slab"] for p in probes}
    slab = prefix["slabs"][slab_id]
    folder = run / budget / str(slab_id)
    coords, feats = array(folder, "coords"), array(folder, "input")
    # CPU copies own writable memory. Only the two operands and normal kernel workspace reach the card.
    grid = torch.from_numpy(coords.copy()).to(device)
    x = torch.from_numpy(feats.copy()).to(device)
    idx = torch.cat([grid.new_zeros((len(grid), 1)), grid], dim=1)
    tensor = FlexSparseTensor(x, idx, [prefix["resolution"]] * 3, 1)
    trace = WatchProducts(coords, probes, slab["window"][0], conv.weight)
    with trace:
        out = conv(tensor, large=True).features
    result = []
    for p, (row, col), offsets in zip(probes, trace.probes, trace.records):
        actual = int(bits(cpu(out[row, col])))
        result.append(dict(row=p["row"], channel=col, coord=coords[row].tolist(), offsets=offsets,
                           expected_bits=p[side + "_bits"], replay_bits=actual, matches=actual == p[side + "_bits"]))
    return result


def ordered_offsets(center):
    return [center] + [j for i in range(center) for j in (i, 2 * center - i)]


def first_change(a, b, center):
    for offset in ordered_offsets(center):
        u, v = [r["offsets"].get(offset, []) for r in (a, b)]
        if len(u) != len(v):
            return dict(offset=offset, operation="neighbor-count", high=len(u), low=len(v))
        for left, right in zip(u, v):
            for key in ("source", "input_sha256", "product_bits", "sum_bits"):
                if left[key] != right[key]:
                    return dict(offset=offset, operation=key, high=left, low=right)
    return dict(operation="bias-or-output-cast" if a["replay_bits"] != b["replay_bits"] else "equal")


def slot_control(folder, prefix, probe, change, conv, device, product=None):
    """Place one identical feature row at both observed slots of ONE GEMM, with the actual strided weight."""
    left, right = change["high"], change["low"]
    if left["gemm_shape"] != right["gemm_shape"]:
        return dict(different_shapes=True)
    slab = prefix["slabs"][probe["high_slab"]]
    coords = array(folder / str(slab["id"]), "coords")
    c = left["source"]
    # Production windows are sorted. Search x first to avoid a full-grid coordinate comparison.
    start, end = np.searchsorted(coords[:, 0], [c[0], c[0] + 1])
    i, = np.nonzero(np.all(coords[start:end] == c, axis=1))[0]
    feat = array(folder / str(slab["id"]), "input")[start + i]
    rows = conv.weight.new_zeros(left["gemm_shape"])
    src = torch.from_numpy(feat.copy()).to(device=device, dtype=rows.dtype)
    assert hashlib.sha256(cpu(src).tobytes()).hexdigest() == left["input_sha256"]
    slots = [left["gemm_slot"], right["gemm_slot"]]
    for slot in slots:
        rows[slot] = src
    weight = conv.weight.reshape(conv.out_channels, -1, conv.in_channels)[:, change["offset"], :]
    prod = rows @ weight.T if product is None else product(rows, weight)
    actual = cpu(prod[slots])
    values = bits(actual)[:, probe["channel"]].tolist()
    w64, x64 = cpu(weight).astype(np.float64), cpu(src).astype(np.float64)
    error = np.abs(actual - (w64 @ x64))
    bound = len(x64) * np.finfo(actual.dtype).eps * (np.abs(w64) @ np.abs(x64))
    return dict(slots=slots, product_bits=values, different=values[0] != values[1],
                reproduces_both=values == [left["product_bits"], right["product_bits"]],
                different_channels=int(np.count_nonzero(bits(actual[0]) != bits(actual[1]))),
                max_abs_vs_fp64=float(error.max()), within_roundoff_bound=bool(np.all(error <= bound)))


def time_products(rows, weight, fixed):
    """Interleaved warm GPU-event times on exactly the same feature and weight views."""
    methods = [("blas", lambda: rows @ weight.T), ("fixed", lambda: fixed(rows, weight))]
    samples = {name: [] for name, _ in methods}
    for _, fn in methods:
        fn()
    torch.cuda.synchronize(rows.device)
    for i in range(7):
        for name, fn in (methods if i % 2 == 0 else reversed(methods)):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(5):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / 5)
    medians = {k: float(np.median(v)) for k, v in samples.items()}
    return dict(samples_ms=samples, median_ms=medians, fixed_over_blas=medians["fixed"] / medians["blas"])


@torch.inference_mode()
def check_fixed_products(run, output):
    sys.path.insert(0, str(ROOT / "code/hi3d"))
    from sparc3d.ops.sparse_backend import FlexSubMConv3d
    from sparc3d.ops.triton.row_product import RowProduct

    folder = run / "12288"
    prefix = read(folder / "prefix.json")
    probes, ops = read(run / "bisection.json")["witnesses"], read(run / "operations.json")
    assert ops["reproduces_production"] and ops["reproduces_archive"] and probes
    device = torch.device("cuda:0")
    assert torch.version.hip and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == prefix["arch"]
    torch.set_float32_matmul_precision(prefix["matmul_precision"])
    with np.load(folder / "weights.npz") as weights:
        w = torch.from_numpy(weights["weight"])
        conv = FlexSubMConv3d(w.shape[-1], w.shape[0], tuple(w.shape[1:4])).to(device=device, dtype=w.dtype)
        conv.weight.copy_(w)
    controls = []
    for probe, change in zip(probes, ops["first_changes"], strict=True):
        assert change["operation"] == "product_bits" and change["same_gemm_control"]["reproduces_both"]
        args = (folder, prefix, probe, change, conv, device)
        blas = slot_control(*args)
        fixed = slot_control(*args, product=RowProduct.apply)
        controls.append(dict(row=probe["row"], channel=probe["channel"], offset=change["offset"], blas=blas, fixed=fixed))
    rows = torch.from_numpy(array(folder / "0", "input")[:65536].copy()).to(device=device, dtype=conv.weight.dtype)
    center = conv.weight[:, 1, 1, 1, :]
    timings = {str(n): time_products(rows, center[:n], RowProduct.apply) for n in (128, 40)}
    passed = all(c["blas"]["reproduces_both"] and c["fixed"]["different_channels"] == 0
                 and c["fixed"]["within_roundoff_bound"] for c in controls)
    write(output, dict(passed=passed, controls=controls, timings=timings, timed_rows=len(rows)))
    if not passed:
        raise RuntimeError(f"Slot control or FP64 accuracy check failed; see {output}")


def diagnose(run):
    sys.path.insert(0, str(ROOT / "code/hi3d"))
    from sparc3d.ops.sparse_backend import FlexSubMConv3d

    lo = read(run / "bisection.json")
    probes = lo["witnesses"]
    if not probes:
        raise RuntimeError("No differing output at the archived first layer; inspect bisection.json")
    device = torch.device("cuda:0")
    assert torch.version.hip and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == lo["arch"]
    high = read(run / "12288/prefix.json")
    torch.set_float32_matmul_precision(high["matmul_precision"])
    with np.load(run / "12288/weights.npz") as weights, torch.inference_mode():
        w = torch.from_numpy(weights["weight"])
        conv = FlexSubMConv3d(w.shape[-1], w.shape[0], tuple(w.shape[1:4])).to(device=device, dtype=w.dtype)
        conv.weight.copy_(w)
        conv.bias.copy_(torch.from_numpy(weights["bias"]))
        assert list(conv.weight.stride()) == high["weight_stride"]
        center = int(np.prod(w.shape[1:4])) // 2
        a = layer_trace(run, True, probes, conv, device)
        b = layer_trace(run, False, probes, conv, device)
        changes = [first_change(left, right, center) for left, right in zip(a, b)]
        exact = all(r["matches"] for r in a + b)
        archived = all(p["matches_archived_output_sample"] and p["matches_archived_windows"] for p in (lo, high))
        report = dict(reproduces_production=exact, reproduces_archive=archived, first_changes=changes, high=a, low=b)
        write(run / "operations.json", report)
        for p, why in zip(probes, changes):
            if why["operation"] == "product_bits":
                why["same_gemm_control"] = slot_control(run / "12288", high, p, why, conv, device)
        write(run / "operations.json", report)
    print("First affected output", probes[0], "first operation", changes[0], "production match", exact, flush=True)
    if not (exact and archived):
        raise RuntimeError("An archived-window, sample, or production-output check failed; inspect operations.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefix", "diagnose", "products"))
    parser.add_argument("run", type=Path)
    parser.add_argument("budget", type=int, choices=(8192, 12288), nargs="?")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "prefix":
        if args.budget is None:
            parser.error("prefix requires a budget")
        jobs = args.run.parent
        prefix(args.run, jobs / "frozen/bunker-p3.pt", args.budget, jobs / "replay.dMpHLo")
    elif args.mode == "products":
        if not args.output:
            parser.error("products requires --output")
        check_fixed_products(args.run, args.output)
    else:
        diagnose(args.run)
