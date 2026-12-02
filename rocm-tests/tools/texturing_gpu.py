"""GPU tests for the two detail networks and the HIP texture wheels on a real GLB."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "rocm-tests/refs/bunker.png"


def detail(out, kind):
    # One visible figure small enough for real SeedVR2 inference, with a known empty border.
    im = Image.new("RGB", (320, 320))
    im.paste(ImageOps.fit(Image.open(REFERENCE).convert("RGB"), (256, 256)), (32, 32))
    im.save(out / "input.png")
    mask = Image.new("L", im.size)
    mask.paste(255, (32, 32, 288, 288))
    mask.save(out / "depth.png")
    target = out / f"{kind}.png"
    base = {"kind": kind, "models": str(ROOT / "models/qwen-image/detail")}
    commands = [{**base, "cmd": "prepare"}, {**base, "cmd": "load"},
                {"cmd": "enlarge", "picture": str(out / "input.png"), "depth": str(out / "depth.png"),
                 "out": str(target)}, {"cmd": "quit"}]
    with (out / f"{kind}.log").open("w") as log:
        proc = subprocess.run([sys.executable, ROOT / "code/spellcast/launchers/detail_worker.py"],
                              input="".join(json.dumps(c) + "\n" for c in commands),
                              stdout=subprocess.PIPE, stderr=log, text=True, timeout=900)
    (out / f"{kind}.jsonl").write_text(proc.stdout)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert proc.returncode == 0 and len(replies) == 3 and all(r.get("ok") for r in replies), replies
    assert replies[-1]["size"] == [640, 640], replies
    image = np.asarray(Image.open(target).convert("RGB")).astype(np.float32)
    assert image.shape == (640, 640, 3) and image.std() > 2
    delta = np.abs(image - np.asarray(im.resize((640, 640), Image.Resampling.BICUBIC))).mean()
    assert delta > 0.01, "worker only returned a bicubic resize"
    return {"replies": replies, "mean_abs_change_8bit": float(delta)}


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
    parser.add_argument("test", choices=["upscaled", "detailed", "render"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--glb", type=Path)
    args = parser.parse_args()
    import torch
    assert torch.version.hip and "gfx1201" in torch.cuda.get_device_properties(0).gcnArchName
    began = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    result = render(args.glb, args.out) if args.test == "render" else detail(args.out, args.test)
    result.update(seconds=round(time.monotonic()-began, 2), gpu=torch.cuda.get_device_name(),
                  packages={p: importlib.metadata.version(p) for p in ("torch", "nvdiffrast", "nvdiffrec_render")})
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
