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
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "rocm-tests/refs/bunker.png"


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
    commands.append({"cmd": "quit"})
    with (out / f"{kind}.log").open("w") as log:
        proc = subprocess.run([sys.executable, ROOT / "code/spellcast/launchers/detail_worker.py"],
                              input="".join(json.dumps(c) + "\n" for c in commands),
                              stdout=subprocess.PIPE, stderr=log, text=True, env=env, timeout=900)
    (out / f"{kind}.jsonl").write_text(proc.stdout)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert proc.returncode == 0 and len(replies) == len(commands)-1 and all(r.get("ok") for r in replies), replies
    assert replies[-1]["size"] == [640, 640], replies
    image = np.asarray(Image.open(target).convert("RGB")).astype(np.float32)
    assert image.shape == (640, 640, 3) and image.std() > 2
    delta = np.abs(image - np.asarray(im.resize((640, 640), Image.Resampling.BICUBIC))).mean()
    assert delta > 0.01, "worker only returned a bicubic resize"
    return {"replies": replies, "mean_abs_change_8bit": float(delta)}


def seedvr2_timing(out):
    """Keep the shared caches intact and compare one first figure and its immediate repeat per worker."""
    results = {}
    for trial in ("existing", "cold-default", "cold-fast"):
        folder = out / trial
        folder.mkdir()
        env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
        if trial != "existing":
            for name, subdir in (("MIOPEN_USER_DB_PATH", "find-db"), ("MIOPEN_CUSTOM_CACHE_DIR", "kernels")):
                cache = folder / subdir
                cache.mkdir()
                env[name] = str(cache)
            env.pop("MIOPEN_FIND_MODE", None)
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
    parser.add_argument("test", choices=["upscaled", "detailed", "render", "seedvr2-timing"])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--glb", type=Path)
    args = parser.parse_args()
    if args.out is None:
        if args.test != "seedvr2-timing":
            parser.error("output directory required")
        args.out = Path(tempfile.mkdtemp(prefix="seedvr2-timing-", dir=ROOT / "projects/gpu-jobs/texturing"))
    print("Output", args.out, flush=True)
    import torch
    assert torch.version.hip and "gfx1201" in torch.cuda.get_device_properties(0).gcnArchName
    began = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.test == "render":
        result = render(args.glb, args.out)
    elif args.test == "seedvr2-timing":
        result = seedvr2_timing(args.out)
    else:
        result = detail(args.out, args.test)
    result.update(seconds=round(time.monotonic()-began, 2), gpu=torch.cuda.get_device_name(),
                  packages={p: importlib.metadata.version(p) for p in ("torch", "nvdiffrast", "nvdiffrec_render")})
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
