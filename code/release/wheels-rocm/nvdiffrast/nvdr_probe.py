"""Which backward hangs? python nvdr_probe.py <mesh.npz> <case>: case in rast, interp, interp_da, tex, tex_mip, aa."""
import sys
import time

import numpy as np
import torch
import nvdiffrast.torch as dr

mesh_npz, case = sys.argv[1], sys.argv[2]
res = int(sys.argv[3]) if len(sys.argv) > 3 else 512
dev = "cuda"
m = np.load(mesh_npz)
v = torch.tensor(m["v"], device=dev); f = torch.tensor(m["f"], dtype=torch.int32, device=dev)
uv = torch.tensor(m["uv"], device=dev)
v = (v - v.mean(0)) / (v - v.mean(0)).abs().max()
pos = torch.cat([v * 0.8, torch.ones_like(v[:, :1])], -1)[None].contiguous()
pos[..., 2] = pos[..., 2] * 0.5
pos = pos.requires_grad_(True)
ctx = dr.RasterizeCudaContext(device=dev)
t0 = time.time()
rast, db = dr.rasterize(ctx, pos, f, resolution=[res, res], grad_db=True)
attr = uv[None].contiguous().requires_grad_(True)
tex = torch.rand(1, 256, 256, 3, device=dev, requires_grad=True)
if case == "rast":
    y = rast[..., :3].sum() + db.sum()
elif case == "interp":
    y = dr.interpolate(attr, rast.detach(), f)[0].sum()
elif case == "interp_da":
    a, d = dr.interpolate(attr, rast, f, rast_db=db, diff_attrs="all")
    y = a.sum() + d.sum()
elif case == "tex":
    y = dr.texture(tex, dr.interpolate(attr, rast.detach(), f)[0], filter_mode="linear").sum()
elif case == "tex_mip":
    a, d = dr.interpolate(attr.detach(), rast.detach(), f, rast_db=db.detach(), diff_attrs="all")
    y = dr.texture(tex, a, d, filter_mode="linear-mipmap-linear", max_mip_level=6).sum()
elif case == "aa":
    col = dr.interpolate(attr.detach(), rast.detach(), f)[0]
    col = torch.cat([col, col[..., :1]], -1).requires_grad_(True)
    y = (dr.antialias(col, rast.detach(), pos, f) * torch.rand(1, res, res, 3, device=dev)).sum()
torch.cuda.synchronize()
t1 = time.time()
y.backward()
torch.cuda.synchronize()
print(f"{case} res={res}: fwd {t1 - t0:.2f}s bwd {time.time() - t1:.2f}s", flush=True)
