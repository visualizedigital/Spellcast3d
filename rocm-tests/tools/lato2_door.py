"""Paired LATO.2 geometry experiment. Run lato2_door.sh under the shared GPU lock."""
import argparse
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "projects/gpu-jobs/retopo"
OLD = JOB / "host.jN3D9anv/lato2.json"
PROPS = ROOT / "projects/rocm-test"
SOURCE = {p: PROPS / f"{p}-1536/mesh/mesh.glb" for p in ("bunker", "barn")}
BUNKER_INPUT = JOB / "spellcast/projects/Retopo-lato2-ce584113/props/p_d44ebd/mesh/imported_001.glb"
LAUNCHERS = ROOT / "code/spellcast/launchers"
sys.path.insert(0, str(LAUNCHERS))

# Native repeat is independent, including preprocessing, random draws and the sparse spatial caches.
# The FP32 worker reloads all checkpoints with the launcher's FP32 T-VAE constructor.
CASES = {
    "bf16": [("bunker", 42, "native"), ("bunker", 42, "oracle"), ("bunker", 42, "repeat"),
             ("barn", 42, "native"), ("barn", 42, "oracle"),
             ("bunker", 0, "native"), ("bunker", 0, "oracle"), ("bunker", 42, "unprepared"),
             ("bunker", 42, "math")],
    "fp32": [("bunker", 42, "oracle"), ("bunker", 42, "math"), ("bunker", 42, "native")],
}


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(value):
    if hasattr(value, "detach"):
        import torch
        value = value.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def input_file(prop):
    return BUNKER_INPUT if prop == "bunker" else SOURCE[prop]


@contextmanager
def block_native_conv():
    module = "flex_gemm.ops.spconv"
    absent = object()
    previous = sys.modules.get(module, absent)
    sys.modules[module] = None
    try:
        yield
    finally:
        if previous is absent:
            del sys.modules[module]
        else:
            sys.modules[module] = previous


def run_case(engine, run, prop, seed, mode):
    import torch
    import torch.nn.functional as F
    import attn_shim
    import lato2_server as server
    import lato2_faces
    import lato2_prepare
    from modules.sparse.conv.conv_flex_gemm import SparseConv3d
    from utils import inference
    from models import VertFlowEulerCfgSampler
    from lato2_oracle import MathAttention, exact_conv
    from PIL import Image

    case = run / f"{prop}-{seed}-{engine.precision}-{mode}"
    case.mkdir()
    print("Starting", case.name, flush=True)
    started = time.monotonic()
    src = input_file(prop)
    result = dict(prop=prop, seed=seed, precision=engine.precision, mode=mode, source=str(src), layers=[])
    is_reference = mode in ("oracle", "math")
    shadow = mode == "native" and prop == "bunker" and seed == 42
    # Register every actual inference layer. The vertex VAE's training-only encoder was removed on load.
    names = {id(layer): f"{name}.{key}" for name in
             ("vvae", "vflow", "tvae", "tflow", "voxel_encoder", "offset_head", "dino")
             for key, layer in getattr(engine, name).named_modules() if isinstance(layer, SparseConv3d)}
    assert names
    normal_conv, prepare, decode = SparseConv3d.forward, lato2_prepare.prepare, inference.decode_vertices
    build_faces = lato2_faces.build_faces
    sample = VertFlowEulerCfgSampler.sample
    math_attn = MathAttention()
    prep_mode = "off" if mode == "unprepared" else "auto"
    inputs_key = f"{prop}-{seed}-{prep_mode}"
    prepared = run / (inputs_key + "-prepared.npz")
    latent_path = run / (inputs_key + "-" + engine.precision + "-latent.pt")
    center = extent = None

    def measured_conv(layer, x):
        row = dict(name=names[id(layer)], rows=len(x.coords), dtype=str(x.dtype),
                   channels=list(layer.conv.weight.shape), coords_hash=digest(x.coords),
                   input_hash=digest(x.feats))
        if is_reference:
            y = exact_conv(layer, x)
        else:
            y = normal_conv(layer, x)
            if shadow:
                ref = exact_conv(layer, x)
                d = y.feats.float() - ref.feats.float()
                if not torch.isfinite(d).all():
                    raise FloatingPointError(f"Nonfinite native/reference difference in {row['name']}")
                index = int(d.abs().argmax())
                i, channel = divmod(index, d.shape[1])
                row.update(rel_l2=float(d.norm() / ref.feats.float().norm().clamp_min(1e-20)),
                           max_abs=float(d[i, channel].abs()), fraction_changed=float((d != 0).float().mean()),
                           worst_site=x.coords[i].tolist(), channel=channel,
                           native_value=float(y.feats[i, channel]), reference_value=float(ref.feats[i, channel]))
        row["output_hash"] = digest(y.feats)
        result["layers"].append(row)
        return y

    def prep(*args, **kwargs):
        nonlocal center, extent
        v, f, description, crowd = prepare(*args, **kwargs)
        hashes = [digest(v), digest(f)]
        result.update(prepared_hash=hashes, used_prepared_hash=hashes)
        if not prepared.exists():
            np.savez(prepared, vertices=v, faces=f)
        elif is_reference or (engine.precision == "fp32" and mode == "native"):
            # The precision and convolution comparisons must see identical geometry.
            with np.load(prepared) as cached:
                v, f = cached["vertices"], cached["faces"]
            result["used_prepared_hash"] = [digest(v), digest(f)]
        elif mode == "repeat":
            np.savez(case / "prepared.npz", vertices=v, faces=f)
        result["prepared_path"] = str(case / "prepared.npz" if (case / "prepared.npz").exists() else prepared)
        center, extent = server.frame_of(v)
        return v, f, description, crowd

    def traced_decode(vae, offsets, z, threshold):
        hashes = [digest(z.coords), digest(z.feats)]
        rng = torch.cuda.get_rng_state()
        result.update(latent_hash=hashes, used_latent_hash=hashes, predecode_rng=digest(rng))
        result["used_predecode_rng"] = result["predecode_rng"]
        # Replay the paired decoder input only for the normal-attention native/oracle pair.
        # Repeat, prepare-off and independent attention controls use their freshly generated input.
        if mode in ("native", "oracle"):
            if not latent_path.exists():
                torch.save(dict(coords=z.coords.cpu(), feats=z.feats.cpu(), rng=rng), latent_path)
            else:
                snap = torch.load(latent_path, map_location="cpu", weights_only=True)
                expected = [digest(snap["coords"]), digest(snap["feats"])]
                if hashes != expected:
                    from modules.sparse import SparseTensor
                    z = SparseTensor(snap["feats"].to(z.device), snap["coords"].to(z.device), scale=z._scale)
                torch.cuda.set_rng_state(snap["rng"])
                result["used_latent_hash"] = expected
                result["used_predecode_rng"] = digest(snap["rng"])
        pred, off = decode(vae, offsets, z, threshold)
        result["decoded_hash"] = [digest(pred), digest(off)]
        return pred, off

    def traced_sample(sampler, **kwargs):
        noise = kwargs["noise"]
        result["vflow_inputs"] = [digest(noise.coords), digest(noise.feats), digest(kwargs["cond"])]
        if prop == "bunker":
            xyz = noise.coords[:, 1:].cpu().numpy()
            centers = ((xyz + .5) / engine.min_res - .5) * extent + center
            np.save(case / "active-centers.npy", centers)
        return sample(sampler, **kwargs)

    def traced_faces(points, logits, normals, *args, **kwargs):
        result["edge_hash"] = [digest(logits._key), digest(logits._val)]
        faces = build_faces(points, logits, normals, *args, **kwargs)
        result["raw_faces_hash"] = digest(faces)
        np.savez(case / "before-cleanup.npz", vertices=points * extent + center, faces=faces)
        return faces

    progress = server.Progress()
    progress.start()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(SparseConv3d, "forward", measured_conv))
            stack.enter_context(patch.object(lato2_prepare, "prepare", prep))
            stack.enter_context(patch.object(inference, "decode_vertices", traced_decode))
            stack.enter_context(patch.object(lato2_faces, "build_faces", traced_faces))
            stack.enter_context(patch.object(VertFlowEulerCfgSampler, "sample", traced_sample))
            if is_reference:
                # The port imports the native kernel here inside its forward method.
                stack.enter_context(block_native_conv())
            if mode == "math":
                stack.enter_context(patch.object(F, "scaled_dot_product_attention", math_attn.sdpa))
                stack.enter_context(patch.object(attn_shim, "_attend", math_attn.attend))
                stack.enter_context(patch.object(attn_shim, "_varlen", math_attn.varlen))
            req = server.RetopoRequest(mesh_path=str(src), out_path=str(case / "result.obj"),
                                       vertices=1000, seed=seed, prepare=prep_mode)
            result["solver"] = engine.retopo(req, seed, progress)
            result["loaded_layers"] = sorted(names.values())
            assert result["layers"], "No inference convolution intercepted"
            if mode == "math":
                assert math_attn.sdpa_calls and math_attn.packed_calls, "Attention control did not run"
            result["math_calls"] = [math_attn.sdpa_calls, math_attn.packed_calls]
            result["conditioning_hash"] = digest(engine.last_image)
            result["resolution"] = engine.res
            Image.fromarray(engine.last_image).save(case / "conditioning.png")
            result["obj_sha256"] = hashlib.sha256((case / "result.obj").read_bytes()).hexdigest()
    except Exception as exc:
        result["error"] = repr(exc)
        traceback.print_exc()
    finally:
        progress.stop()
        result["seconds"] = round(time.monotonic() - started, 2)
        save_json(case / "case.json", result)
    print("Finished", case.name, result.get("solver", {}).get("missing"), result.get("error", ""), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return "error" not in result


def worker(precision, run):
    import os
    import torch
    import lato2_server as server
    import attn_shim
    props = torch.cuda.get_device_properties(0)
    assert torch.version.hip and props.gcnArchName.split(":")[0] == "gfx1201"
    assert hashlib.sha256(BUNKER_INPUT.read_bytes()).hexdigest() == (
        "5c5739b051f72b5176e53538176b393adae0caf0d76a81df5694fb993a00b3c3")
    server.configure_env()
    os.environ["SPARSE_BACKEND"] = "flex_gemm"
    sys.path.insert(0, str(ROOT / "code/lato2"))
    attn_shim.install_flash_attn_shim()
    server.install_stubs()
    engine = server.Lato2(ROOT / "code/lato2", ROOT / "models/lato2", "sdpa", precision, False)
    engine.load()
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    save_json(run / (precision + "-settings.json"), dict(
        torch=str(torch.__version__), hip=torch.version.hip, gpu=props.name, arch=props.gcnArchName,
        precision=precision, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, low_vram=engine.low_vram))
    ok = True
    for prop, seed, mode in CASES[precision]:
        ok = run_case(engine, run, prop, seed, mode) and ok
    return ok


def selfcheck():
    import os
    import torch
    import torch.nn.functional as F
    import lato2_server
    from lato2_oracle import MathAttention, exact_conv
    from retopo_layers import check

    torch.set_num_threads(2)
    lato2_server.configure_env()
    os.environ["SPARSE_BACKEND"] = "flex_gemm"
    sys.path.insert(0, str(ROOT / "code/lato2"))
    from modules.sparse.conv.conv_flex_gemm import SparseConv3d
    rows = []
    with patch.object(SparseConv3d, "forward", exact_conv):
        check("lato2", "cpu", rows.append)
    assert len(rows) == 54 and all(r["passed"] for r in rows), rows
    print("Checkpoint layers vs literal dense CPU conv3d:", len(rows),
          "max relative L2", max(r["rel_l2"] for r in rows))
    oracle = MathAttention()
    gen = torch.Generator().manual_seed(194)
    q, k, v = [torch.randn((2, 3, n, 8), generator=gen) for n in (5, 7, 7)]
    mask = torch.rand(2, 1, 5, 7, generator=gen) > .3
    mask[:, :, 2] = False
    for m in (None, mask, torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, -torch.inf)):
        torch.testing.assert_close(oracle.sdpa(q, k, v, m), F.scaled_dot_product_attention(q, k, v, m))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        native = F.scaled_dot_product_attention(q, k, v, mask)
        actual = oracle.sdpa(q, k, v, mask)
        assert native.dtype == actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, native, atol=.01, rtol=.01)
    q, k, v = [t.transpose(1, 2).reshape(-1, 3, 8) for t in (q, k, v)]
    qs, ks = [0, 3, 3, 9, 10], [0, 4, 6, 6, 14]
    out = oracle.varlen(q, k, v, torch.tensor(qs), torch.tensor(ks), 0., .25, False, (-1, -1))
    ref = torch.zeros_like(out)
    for a, b, c, d in zip(qs, qs[1:], ks, ks[1:]):
        if a < b and c < d:
            tensors = [t.transpose(0, 1)[None] for t in (q[a:b], k[c:d], v[c:d])]
            ref[a:b] = F.scaled_dot_product_attention(*tensors, scale=.25)[0].transpose(0, 1)
    torch.testing.assert_close(out, ref)
    print("Attention vs CPU SDPA: unmasked, boolean, additive, fully masked and ragged checks passed")


def front_door_points(vertices, faces, frame, box):
    """Intersect a fixed grid of orthographic rays with the source's frontmost triangles."""
    center, diagonal = frame
    forward = np.array([1., .65, 1.27])
    forward /= np.linalg.norm(forward)
    side = np.cross([0, 1., 0], forward)
    side /= np.linalg.norm(side)
    view = (vertices - center) @ np.stack([side, np.cross(forward, side), forward]).T
    view[:, :2] = view[:, :2] * [740 / diagonal, -740 / diagonal] + 400
    lo, hi = np.array(box[:2]), np.array(box[2:])
    xy = view[faces, :2]
    candidates = faces[((xy.max(axis=1) >= lo) & (xy.min(axis=1) < hi)).all(axis=1)]
    a, b, c = view[candidates].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    det[np.abs(det) < 1e-12] = np.nan
    points = []
    for x in range(lo[0] + 1, hi[0], 4):
        for y in range(lo[1] + 1, hi[1], 4):
            dx, dy = x - a[:, 0], y - a[:, 1]
            s = (dx * v[:, 1] - dy * v[:, 0]) / det
            t = (u[:, 0] * dy - u[:, 1] * dx) / det
            inside = (s >= 0) & (t >= 0) & (s + t <= 1)
            if inside.any():
                depth = a[:, 2] + s * u[:, 2] + t * v[:, 2]
                i = int(np.argmax(np.where(inside, depth, -np.inf)))
                weights = np.array([1 - s[i] - t[i], s[i], t[i]])
                points.append(weights @ vertices[candidates[i]])
    if not points:
        raise ValueError("No door-region rays hit the source")
    return np.stack(points)


def report(run):
    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree
    import trimesh
    from retopo_mesh import read_mesh, render

    # Fixed BEFORE the experiment, in the archived source camera. Shade 246 occurs only in the background.
    region = np.s_[480:551, 420:467]
    summary = {"cases": {}, "pairs": {}, "sources": {}, "door_box_xyxy": [420, 480, 467, 551]}
    contexts = {}
    prep_results = {}
    ok = True
    old = json.loads(OLD.read_text())
    old_path = Path(old["direct_obj"])
    historical_sha = hashlib.sha256(old_path.read_bytes()).hexdigest()

    def triangles(path):
        if path.suffix == ".npz":
            with np.load(path) as data:
                return data["vertices"], data["faces"]
        v, widths, corners = read_mesh(path)
        if not np.all(widths == 3):
            raise ValueError(f"Expected triangles in {path}")
        return v, corners.reshape(-1, 3)

    def draw(v, f, dest, frame):
        widths = np.full(len(f), 3)
        render(v, widths, f.ravel(), np.cumsum(widths), dest, frame)
        with Image.open(dest) as img:
            return np.asarray(img)[region] != 246

    def describe(path, png, prop):
        frame, src_pixels, samples, spacing, probes = contexts[prop]
        v, f = triangles(path)
        pixels = draw(v, f, png, frame)
        mesh = trimesh.Trimesh(v, f, process=False)
        approx, _ = trimesh.sample.sample_surface(mesh, 100_000, seed=148)
        tree = cKDTree(approx)
        distances, _ = tree.query(samples)
        metrics = dict(uncovered_fixed_pct=round(100 * float(np.mean(distances > spacing)), 3))
        if probes is not None:
            metrics["door_gap_pct"] = round(100 * float((~pixels & src_pixels).sum() / src_pixels.sum()), 3)
            for label, index in (("surface", tree), ("vertices", cKDTree(v))):
                dist = index.query(probes)[0]
                metrics["door_far_from_" + label + "_pct"] = round(100 * float(np.mean(dist > spacing)), 3)
        return metrics

    for prop in ("bunker", "barn"):
        # Use the original camera in which the pixel region was selected.
        v, f = triangles(SOURCE[prop])
        lo, hi = v.min(0), v.max(0)
        frame = ((lo + hi) / 2, float(np.linalg.norm(hi - lo)))
        if input_file(prop) != SOURCE[prop]:
            v, f = triangles(input_file(prop))
        src_pixels = draw(v, f, run / f"{prop}-source.png", frame)
        src = trimesh.Trimesh(v, f, process=False)
        samples, _ = trimesh.sample.sample_surface(src, 60_000, seed=923)
        spacing = float(np.sqrt(src.area / 1000))
        probes = front_door_points(v, f, frame, summary["door_box_xyxy"]) if prop == "bunker" else None
        contexts[prop] = frame, src_pixels, samples, spacing, probes
        summary["sources"][prop] = dict(path=str(input_file(prop)), sha256=hashlib.sha256(
            input_file(prop).read_bytes()).hexdigest(), spacing=spacing, source_door_pixels=(
            int(src_pixels.sum()) if prop == "bunker" else None), door_rays=len(probes) if probes is not None else None)
    summary["historical"] = dict(sha256=historical_sha, missing=old["direct"]["missing"],
                                 **describe(old_path, run / "bunker-archived.png", "bunker"))
    for precision, cases in CASES.items():
        for prop, seed, mode in cases:
            case = run / f"{prop}-{seed}-{precision}-{mode}"
            row = summary["cases"][case.name] = {}
            try:
                data = json.loads((case / "case.json").read_text())
                if "error" in data:
                    raise RuntimeError(data["error"])
                prepared = Path(data["prepared_path"])
                if prepared not in prep_results:
                    png = prepared.with_suffix(".png")
                    prep_results[prepared] = describe(prepared, png, prop)
                row["prepared"] = prep_results[prepared]
                row["before_cleanup"] = describe(case / "before-cleanup.npz", case / "before-cleanup.png", prop)
                row.update(describe(case / "result.obj", case / "result.png", prop))
                if prop == "bunker":
                    _, _, _, spacing, probes = contexts[prop]
                    dist = cKDTree(np.load(case / "active-centers.npy")).query(probes)[0]
                    row["door_far_from_active_voxels_pct"] = round(100 * float(np.mean(dist > spacing)), 3)
                solver = data["solver"]
                row.update(seconds=data["seconds"], faces=solver["faces"], vertices=solver["vertices"],
                           launcher_uncovered_pct=round(100 * solver["missing"], 3),
                           archive_byte_match=(historical_sha == data["obj_sha256"] if prop == "bunker" else None),
                           max_shadow_rel_l2=max((r["rel_l2"] for r in data["layers"] if "rel_l2" in r), default=None))
                print(case.name, json.dumps(row), flush=True)
            except Exception as exc:
                row["error"] = repr(exc)
                print(case.name, row["error"], flush=True)
                ok = False
    def compare(left, right, require_replay=False):
        nonlocal ok
        if any("error" in summary["cases"][name] for name in (left, right)):
            return
        a, b = [json.loads((run / name / "case.json").read_text()) for name in (left, right)]
        fields = ("prepared_hash", "used_prepared_hash", "conditioning_hash", "vflow_inputs", "latent_hash",
                  "used_latent_hash", "predecode_rng", "used_predecode_rng", "decoded_hash", "edge_hash",
                  "raw_faces_hash", "obj_sha256")
        result = {key: a[key] == b[key] for key in fields}
        result["executed_layers"] = [r["name"] for r in a["layers"]] == [r["name"] for r in b["layers"]]
        result["first_conv_difference"] = None
        for index, (lr, rr) in enumerate(zip(a["layers"], b["layers"])):
            changed = [k for k in ("name", "coords_hash", "input_hash", "output_hash") if lr[k] != rr[k]]
            if changed:
                result["first_conv_difference"] = dict(call=index, left=lr["name"], right=rr["name"], fields=changed)
                break
        if require_replay and not all(result[key] for key in (
                "used_prepared_hash", "used_latent_hash", "used_predecode_rng", "executed_layers")):
            result["invalid_pair"] = True
            ok = False
        summary["pairs"][f"{left} / {right}"] = result

    for precision, cases in CASES.items():
        for prop, seed, mode in cases:
            if mode == "oracle":
                stem = f"{prop}-{seed}-{precision}-"
                compare(stem + "native", stem + "oracle", require_replay=True)
    name = "bunker-42-"
    compare(name + "bf16-native", name + "bf16-repeat")
    compare(name + "bf16-oracle", name + "bf16-math")
    compare(name + "bf16-oracle", name + "fp32-oracle")
    compare(name + "fp32-oracle", name + "fp32-math")
    compare(name + "bf16-native", name + "bf16-unprepared")
    save_json(run / "comparison.json", summary)

    # One row per case. All columns use the source camera and the same physical scale.
    cols = ["source", "prepared", "before cleanup", "result"]
    tile = 175
    rows = [(name, info) for name, info in summary["cases"].items() if "error" not in info]
    sheet = Image.new("RGB", (4 * tile, 26 + len(rows) * (tile + 22)), "white")
    pen = ImageDraw.Draw(sheet)
    for i, title in enumerate(cols):
        pen.text((tile * i + 5, 5), title, fill="black")
    for i, (name, _) in enumerate(rows):
        case = run / name
        data = json.loads((case / "case.json").read_text())
        inputs = [run / (data["prop"] + "-source.png"), Path(data["prepared_path"]).with_suffix(".png"),
                  case / "before-cleanup.png", case / "result.png"]
        y = 23 + i * (tile + 22)
        pen.text((5, y), name, fill="black")
        for j, path in enumerate(inputs):
            with Image.open(path) as img:
                sheet.paste(img.resize((tile, tile), Image.Resampling.LANCZOS), (j * tile, y + 18))
    sheet.save(run / "comparison.png")
    # Check the image fed to DINO against the CUDA launcher's same renderer running on CPU.
    case = run / "bunker-42-bf16-native"
    if "error" not in summary["cases"][case.name]:
        import lato2_server
        import lato2_render
        sys.path.insert(0, str(ROOT / "code/lato2"))
        data = json.loads((case / "case.json").read_text())
        v, f = triangles(Path(data["prepared_path"]))
        res = data["resolution"]
        v_int, _, qfaces = lato2_server.quantize(v, f, res)
        pic = lato2_render.render_condition(v_int.astype(np.float64) / res - .5, qfaces, "cpu")
        Image.fromarray(pic).save(run / "bunker-conditioning-cpu.png")
        with Image.open(case / "conditioning.png") as img:
            gpu = np.asarray(img)
        delta = np.abs(pic.astype(np.int16) - gpu.astype(np.int16))
        summary["cpu_conditioning"] = dict(mean_abs_uint8=float(delta.mean()), max_abs_uint8=int(delta.max()),
                                           fraction_pixels_changed=float((delta > 0).any(axis=-1).mean()),
                                           fraction_pixels_over_5=float((delta > 5).any(axis=-1).mean()))
        save_json(run / "comparison.json", summary)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("selfcheck")
    w = sub.add_parser("worker")
    w.add_argument("precision", choices=CASES)
    w.add_argument("run", type=Path)
    rep = sub.add_parser("report")
    rep.add_argument("run", type=Path)
    args = p.parse_args()
    if args.action == "selfcheck":
        selfcheck()
    elif args.action == "worker":
        sys.exit(0 if worker(args.precision, args.run.resolve()) else 1)
    else:
        sys.exit(0 if report(args.run.resolve()) else 1)


if __name__ == "__main__":
    main()
