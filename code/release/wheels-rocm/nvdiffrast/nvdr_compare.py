"""Render a fixed set of nvdiffrast cases and save every output to an .npz, so that two builds can be compared.

    python nvdr_compare.py <mesh.npz> <out.npz>      (nvdiffrast is whatever this python imports)

Cases: a triangle; a real mesh (two views, 512 px, batch 2) through rasterize(+db) -> interpolate(uv, diff_attrs) ->
texture(linear-mipmap-linear, uv_da) -> antialias, backward to pos / uv / tex; the mesh renderers' depth and face
normal passes; DepthPeeler (2 layers); UV-space rasterize at 2048 + interpolate (the GLB bake); texture in cube mode;
RasterizeGLContext (an alias of the CUDA context in 0.4.0).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import nvdiffrast
import nvdiffrast.torch as dr

mesh_npz, out_npz = sys.argv[1], sys.argv[2]
dev = "cuda"
out = {}
t0 = time.time()


def put(name, t):
    torch.cuda.synchronize()
    print(f"[t] {name} {time.time() - t0:.2f}s", file=sys.stderr, flush=True)
    out[name] = t.detach().float().cpu().numpy()


def mvp(angle_y, angle_x=0.35, dist=2.2):
    cy, sy, cx, sx = np.cos(angle_y), np.sin(angle_y), np.cos(angle_x), np.sin(angle_x)
    ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]], np.float32)
    rx = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]], np.float32)
    tr = np.eye(4, dtype=np.float32); tr[2, 3] = -dist
    n, f, s = 0.1, 10.0, 1.0 / np.tan(np.radians(25))
    proj = np.array([[s, 0, 0, 0], [0, s, 0, 0], [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]],
                    np.float32)
    return proj @ tr @ rx @ ry


for ctx_name, ctx in (("cuda", dr.RasterizeCudaContext(device=dev)), ("gl", dr.RasterizeGLContext(device=dev))):
    # --- triangle (the smoke test's)
    pos = torch.tensor([[[-0.8, -0.8, 0.0, 1.0], [0.8, -0.8, 0.0, 1.0], [0.0, 0.8, 0.0, 1.0]]], device=dev)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=dev)
    rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64, 64])
    col, _ = dr.interpolate(torch.eye(3, device=dev)[None], rast, tri)
    put(f"{ctx_name}/tri_rast", rast); put(f"{ctx_name}/tri_col", col)
    if ctx_name == "gl":
        break  # the GL context is an alias: the triangle is enough

    # --- real mesh
    m = np.load(mesh_npz)
    v = torch.tensor(m["v"], device=dev); f = torch.tensor(m["f"], dtype=torch.int32, device=dev)
    uv = torch.tensor(m["uv"], device=dev)
    v = (v - v.mean(0)) / (v - v.mean(0)).abs().max()
    vh = torch.cat([v, torch.ones_like(v[:, :1])], -1)
    mats = torch.tensor(np.stack([mvp(0.6), mvp(2.4)]), device=dev)
    pos = (vh[None] @ mats.transpose(1, 2)).contiguous().requires_grad_(True)
    uv_attr = uv[None].contiguous().requires_grad_(True)
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
    tex = torch.stack([((xx // 16 + yy // 16) % 2).float(), xx / 255.0, yy / 255.0], -1)[None]
    tex = (tex * 0.8 + 0.1 * torch.rand(tex.shape, generator=g)).to(dev).requires_grad_(True)
    w = torch.rand(2, 512, 512, 3, generator=g).to(dev)

    rast, rast_db = dr.rasterize(ctx, pos, f, resolution=[512, 512], grad_db=True)
    texc, texd = dr.interpolate(uv_attr, rast, f, rast_db=rast_db, diff_attrs="all")
    col = dr.texture(tex, texc, texd, filter_mode="linear-mipmap-linear", max_mip_level=6)
    col = torch.where(rast[..., 3:4] > 0, col, torch.zeros_like(col))
    aa = dr.antialias(col, rast, pos, f)
    put("mesh/aa_fwd", aa)
    (col * w).sum().backward()          # rasterize(db) / interpolate / texture backward
    for k, t in (("rast", rast), ("rast_db", rast_db), ("texc", texc), ("texd", texd), ("tex_out", col), ("aa", aa),
                 ("g_pos", pos.grad), ("g_uv", uv_attr.grad), ("g_tex", tex.grad)):
        put(f"mesh/{k}", t)
    if not os.environ.get("SKIP_AA_GRAD"):  # antialias backward hangs at >= 512 px in the Cardboard build
        pos2 = pos.detach().clone().requires_grad_(True)
        col2 = col.detach().clone().requires_grad_(True)
        (dr.antialias(col2, rast.detach(), pos2, f) * w).sum().backward()
        put("aa/g_pos", pos2.grad); put("aa/g_col", col2.grad)

    with torch.no_grad():
        depth, _ = dr.interpolate((vh[None] @ mats.transpose(1, 2))[..., 2:3].contiguous(), rast, f)
        put("mesh/depth_aa", dr.antialias(depth, rast, pos.detach(), f))
        e0, e1 = v[f[:, 1].long()] - v[f[:, 0].long()], v[f[:, 2].long()] - v[f[:, 0].long()]
        fn = torch.nn.functional.normalize(torch.cross(e0, e1, dim=-1), dim=-1)
        fi = torch.arange(f.shape[0], dtype=torch.int32, device=dev)[:, None].repeat(1, 3).contiguous()
        put("mesh/face_normal", dr.interpolate(fn[None], rast, fi)[0])
        mip = dr.texture_construct_mip(tex.detach(), max_mip_level=6)
        put("mesh/tex_mipobj", dr.texture(tex.detach(), texc, texd, mip=mip, filter_mode="linear-mipmap-linear"))
        put("mesh/tex_nearest", dr.texture(tex.detach(), texc, filter_mode="nearest", boundary_mode="wrap"))

        # DepthPeeler, two layers
        with dr.DepthPeeler(ctx, pos.detach(), f, (512, 512)) as peeler:
            for i in range(2):
                r, _ = peeler.rasterize_next_layer()
                put(f"mesh/peel{i}", r)

        # UV-space rasterize (the GLB bake), in two chunks as pixal3d_glb does
        uvr = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], -1)[None].contiguous()
        bake = torch.zeros((1, 2048, 2048, 4), device=dev)
        chunk = (f.shape[0] + 1) // 2
        for i in range(0, f.shape[0], chunk):
            rc, _ = dr.rasterize(ctx, uvr, f[i:i + chunk].contiguous(), resolution=[2048, 2048])
            msk = rc[..., 3:4] > 0
            rc[..., 3:4] += i
            bake = torch.where(msk, rc, bake)
        put("bake/rast", bake)
        put("bake/pos", dr.interpolate(v[None].contiguous(), bake, f)[0])

        # cube-map texture lookup (EnvMap.sample)
        cube = torch.rand(1, 6, 64, 64, 3, generator=g).to(dev)
        dirs = torch.nn.functional.normalize(torch.randn(1, 128, 128, 3, generator=g), dim=-1).to(dev)
        put("cube/linear", dr.texture(cube, dirs.contiguous(), filter_mode="linear", boundary_mode="cube"))

torch.cuda.synchronize()
np.savez_compressed(out_npz, **out)
print(json.dumps({"nvdiffrast": nvdiffrast.__version__, "file": dr.__file__, "torch": torch.__version__,
                  "seconds": round(time.time() - t0, 2), "peak_mib": torch.cuda.max_memory_allocated() >> 20}))
