"""GPU tests for the two detail networks and the HIP texture wheels on a real GLB."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageChops, ImageOps

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "rocm-tests/refs/bunker.png"


def run_worker(out, kind, commands, env):
    with (out / f"{kind}.log").open("w") as log:
        proc = subprocess.run([sys.executable, ROOT / "code/spellcast/launchers/detail_worker.py"],
                              input="".join(json.dumps(c) + "\n" for c in commands + [{"cmd": "quit"}]),
                              stdout=subprocess.PIPE, stderr=log, text=True, env=env, timeout=900)
    (out / f"{kind}.jsonl").write_text(proc.stdout)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert proc.returncode == 0 and len(replies) == len(commands) and all(r.get("ok") for r in replies), replies
    return replies


def detail(out, kind, *, repeat=False, env=None):
    # One visible figure small enough for real SeedVR2 inference, with a known empty border.
    im = Image.new("RGB", (320, 320))
    im.paste(ImageOps.fit(Image.open(REFERENCE).convert("RGB"), (256, 256)), (32, 32))
    im.save(out / "input.png")
    mask = Image.new("L", im.size)
    mask.paste(255, (32, 32, 288, 288))
    mask.save(out / "depth.png")
    target = out / f"{kind}.png"
    base = {"kind": kind, "models": str(ROOT / "models/qwen-image/detail")}
    enlarge = {"cmd": "enlarge", "picture": str(out / "input.png"), "depth": str(out / "depth.png"),
               "out": str(target)}
    commands = [{**base, "cmd": "prepare"}, {**base, "cmd": "load"}, enlarge]
    if repeat:
        commands.append({**enlarge, "out": str(out / "repeat.png")})
    replies = run_worker(out, kind, commands, env)
    assert replies[-1]["size"] == [640, 640], replies
    image = np.asarray(Image.open(target).convert("RGB")).astype(np.float32)
    assert image.shape == (640, 640, 3) and image.std() > 2
    delta = np.abs(image - np.asarray(im.resize((640, 640), Image.Resampling.BICUBIC))).mean()
    assert delta > 0.01, "worker only returned a bicubic resize"
    return {"replies": replies, "mean_abs_change_8bit": float(delta)}


def seedvr2_timing(out):
    """Keep the shared caches intact and compare one first figure and its immediate repeat per worker."""
    results = {}
    for trial in ("existing", "cold-dynamic-hybrid", "cold-fast"):
        folder = out / trial
        folder.mkdir()
        env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1",
                   MIOPEN_FIND_MODE="DYNAMIC_HYBRID")
        if trial != "existing":
            for name, subdir in (("MIOPEN_USER_DB_PATH", "find-db"), ("MIOPEN_CUSTOM_CACHE_DIR", "kernels")):
                cache = folder / subdir
                cache.mkdir()
                env[name] = str(cache)
        if trial == "cold-fast":
            env["MIOPEN_FIND_MODE"] = "FAST"
        print(f"{trial} in {folder}", flush=True)
        data = detail(folder, "detailed", repeat=True, env=env)
        reference = np.array(Image.open(out / "existing/detailed.png").convert("RGB"), dtype=np.float32)
        diffs = {}
        for name in ("detailed.png", "repeat.png"):
            image = np.array(Image.open(folder / name).convert("RGB"), dtype=np.float32)
            error = np.abs(image - reference)
            diffs[name] = {"mean": float(error.mean()), "p99": float(np.percentile(error, 99))}
        data["difference_from_existing_8bit"] = diffs
        data["ck_load_warning"] = "CK grouped conv library not found" in (folder / "detailed.log").read_text()
        data["enlarge_seconds"] = [reply["seconds"] for reply in data["replies"][2:]]
        if trial != "existing":
            data["cache_files"] = {k: [p.name for p in (folder / k).rglob("*") if p.is_file()]
                                   for k in ("find-db", "kernels")}
        (folder / "result.json").write_text(json.dumps(data, indent=2) + "\n")
        results[trial] = data
        print(trial, data["enlarge_seconds"], diffs, flush=True)
    return results


def pixel_error(actual, expected, depth):
    """RGB channel errors on the figure only. Empty sheet space would dilute the comparison."""
    with Image.open(actual) as made, Image.open(expected) as baseline, Image.open(depth) as silhouette:
        assert made.size == baseline.size == tuple(2 * n for n in silhouette.size)
        mask = silhouette.convert("L").point(lambda x: 255 if x else 0).resize(made.size, Image.Resampling.NEAREST)
        diff = ImageChops.difference(made.convert("RGB"), baseline.convert("RGB"))
        hist = np.array(diff.histogram(mask)).reshape(3, 256).sum(axis=0)
    count = int(hist.sum())
    assert count > 0
    return {"foreground_pixels": count // 3, "mean": float(hist @ np.arange(256) / count),
            "p99": int(np.searchsorted(np.cumsum(hist), count * 0.99)), "max": int(np.flatnonzero(hist)[-1])}


def replay_sheets(out, hub_run, mosr_baseline):
    """Run the two saved hub sheets with fresh then reused kernel caches in independent worker processes."""
    previous = json.loads((hub_run / "result.json").read_text())
    project_dir = hub_run / "projects" / previous["project"]
    prop = next(p for p in json.loads((project_dir / "project.json").read_text())["props"]
                if p["id"] == previous["prop"])
    omni = prop["omnitexture"]
    sheets = [project_dir / "props" / prop["id"] / s["folder"] for s in omni["sheets"]]
    assert previous["ok"] and len(sheets) == 2 and sum(len(s["views"]) for s in omni["sheets"]) == 8
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    env.pop("MIOPEN_FIND_MODE", None)  # Exercise the installed worker's default.
    for name, subdir in (("MIOPEN_USER_DB_PATH", "find-db"), ("MIOPEN_CUSTOM_CACHE_DIR", "kernels")):
        cache = out / subdir
        cache.mkdir()
        env[name] = str(cache)
    results = {}
    errors = []
    for run in ("cold", "warm"):
        folder = out / run
        folder.mkdir()
        commands = [{"cmd": cmd, "kind": "detailed", "models": str(ROOT / "models/qwen-image/detail")}
                    for cmd in ("prepare", "load")]
        for sheet in sheets:
            commands.append({"cmd": "enlarge", "picture": str(sheet / "projected.png"),
                             "depth": str(sheet / "1-render.png"), "out": str(folder / f"{sheet.name}.png"),
                             "boldness": omni["settings"]["detail_boldness"]})
        replies = run_worker(folder, "detailed", commands, env)
        assert (folder / "detailed.log").read_text().count("Starting upscaling generation") == 8
        metrics = [pixel_error(folder / f"{s.name}.png", s / "detailed.png", s / "1-render.png") for s in sheets]
        results[run] = {"sheet_seconds": [r["seconds"] for r in replies[2:]], "error_8bit": metrics}
        errors += metrics
        print(run, results[run], flush=True)
    # MoSR shares the worker and its process-wide MIOpen setting.
    folder = out / "upscaled"
    folder.mkdir()
    results["upscaled"] = detail(folder, "upscaled", env=env)
    assert (folder / "input.png").read_bytes() == (mosr_baseline / "input.png").read_bytes()
    metrics = pixel_error(folder / "upscaled.png", mosr_baseline / "upscaled.png", folder / "depth.png")
    results["upscaled"]["error_8bit"] = metrics
    errors.append(metrics)
    results["quality_ok"] = all(d["mean"] <= 1 and d["p99"] <= 5 for d in errors)
    (out / "comparisons.json").write_text(json.dumps(results, indent=2) + "\n")
    assert results["quality_ok"], f"Compare saved images in {out}: {errors}"
    return results


def render(path, out):
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from nvdiffrec_render.renderutils import xfm_points

    scene = trimesh.load(path, force="scene", process=False)
    mesh = scene.to_geometry()
    uv = torch.tensor(np.array(mesh.visual.uv), device="cuda", dtype=torch.float32)
    uv[:, 1] = 1 - uv[:, 1]   # trimesh uses bottom-left UVs, pixels are top-down
    tri = torch.tensor(np.array(mesh.faces), device="cuda", dtype=torch.int32)
    tex = torch.tensor(np.array(mesh.visual.material.baseColorTexture.convert("RGB")), device="cuda")[None].float()/255
    ctx = dr.RasterizeCudaContext()

    def sample(clip, height, width):
        rast, _ = dr.rasterize(ctx, clip, tri, (height, width))
        st, _ = dr.interpolate(uv[None], rast, tri)
        return dr.texture(tex, st, filter_mode="linear"), rast[..., 3:] > 0

    def save(image, name):
        Image.fromarray((image.clamp(0, 1)*255).round().byte().cpu().numpy()).save(out / name)

    # Bake the exported colour back to its UVs. Comparing covered texels separately detects
    # a transposed or vertically flipped atlas, as well as broken HIP interpolation or sampling.
    height, width = tex.shape[1:3]
    uv_points = torch.nn.functional.pad(uv * 2 - 1, (0, 1))[None].contiguous()
    ident = torch.eye(4, device="cuda")[None]
    atlas, inside = sample(xfm_points(uv_points, ident), height, width)
    assert inside.any()
    mean_error = float((atlas - tex).abs()[inside.expand_as(tex)].mean() * 255)
    assert mean_error < 1.0, mean_error
    save(torch.where(inside, atlas, 0)[0], "uv-rebake.png")

    points = torch.tensor(np.array(mesh.vertices), dtype=torch.float32, device="cuda")
    points -= (points.amax(0) + points.amin(0)) / 2
    points *= 0.87 / points.norm(dim=1).max()
    views = []
    for yaw in (0, 45, 135, 225):
        y, p = np.radians([yaw, -15])
        cy, sy, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
        rotation = [[cy, 0, sy, 0], [sp*sy, cp, -sp*cy, 0], [-cp*sy, sp, cp*cy, 0], [0, 0, 0, 1]]
        matrix = torch.tensor(rotation, device="cuda", dtype=torch.float32)[None]
        clip = xfm_points(points[None], matrix)
        torch.testing.assert_close(clip, xfm_points(points[None], matrix, use_python=True), atol=2e-6, rtol=2e-6)
        color, covered = sample(clip, 640, 640)
        assert int(covered.sum()) > 1000 and color[covered.expand_as(color)].std() > 0.01
        views.append(torch.where(covered, color, 1)[0].flip(0))
    save(torch.cat(views, dim=1), "views.png")
    return {"glb": str(path), "covered_texels": int(inside.sum()), "mean_error_8bit": mean_error,
            "atlas": [width, height], "triangles": len(tri)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=["upscaled", "detailed", "render", "seedvr2-timing", "detail-sheets"])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--glb", type=Path)
    parser.add_argument("--hub-run", type=Path, help="successful texture run with its saved painted sheets")
    parser.add_argument("--mosr-baseline", type=Path, help="engines run's upscaled output folder")
    args = parser.parse_args()
    if args.out is None:
        if args.test not in ("seedvr2-timing", "detail-sheets"):
            parser.error("output directory required")
        args.out = Path(tempfile.mkdtemp(prefix=args.test + "-", dir=ROOT / "projects/gpu-jobs/texturing"))
    print("Output", args.out, flush=True)
    import torch
    assert torch.version.hip and "gfx1201" in torch.cuda.get_device_properties(0).gcnArchName
    began = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.test == "render":
        result = render(args.glb, args.out)
    elif args.test == "seedvr2-timing":
        result = seedvr2_timing(args.out)
    elif args.test == "detail-sheets":
        if not args.hub_run or not args.mosr_baseline:
            parser.error("--hub-run and --mosr-baseline required for detail-sheets")
        result = replay_sheets(args.out, args.hub_run, args.mosr_baseline)
    else:
        result = detail(args.out, args.test)
    result.update(seconds=round(time.monotonic()-began, 2), gpu=torch.cuda.get_device_name(),
                  packages={p: importlib.metadata.version(p) for p in ("torch", "nvdiffrast", "nvdiffrec_render")})
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
