"""Supersampled, lit renders of a GLB (nvdiffrast, ROCm): two full views + two close-ups.
usage: render_closeups.py <mesh.glb> <out.png>"""
import sys, numpy as np, torch, trimesh, nvdiffrast.torch as dr
import torch.nn.functional as F
from PIL import Image
glb, out = sys.argv[1:3]
g = next(iter(trimesh.load(glb).geometry.values()))
dev = "cuda"
v = torch.tensor(g.vertices, dtype=torch.float32, device=dev); v = v - v.mean(0); v = v / v.abs().max()
tri = torch.tensor(g.faces, dtype=torch.int32, device=dev)
uv = torch.tensor(g.visual.uv, dtype=torch.float32, device=dev); uv[:, 1] = 1 - uv[:, 1]
tex = torch.tensor(np.asarray(g.visual.material.baseColorTexture.convert("RGB")), dtype=torch.float32, device=dev)[None] / 255
# face normals per corner (flat): shows real faceting, nothing smoothed away
fn = torch.nn.functional.normalize(torch.cross(v[tri[:, 1].long()] - v[tri[:, 0].long()], v[tri[:, 2].long()] - v[tri[:, 0].long()], dim=1), dim=1)
ctx = dr.RasterizeCudaContext(); OUT = 900; SS = 4; R = OUT * SS
def shot(yaw, pitch, zoom, cx, cy):
    a, b = np.radians(yaw), np.radians(pitch)
    ry = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32, device=dev)
    rx = torch.tensor([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]], dtype=torch.float32, device=dev)
    m = rx @ ry; p = v @ m.T
    clip = torch.cat([(p[:, :1] - cx) * zoom, (p[:, 1:2] - cy) * zoom, p[:, 2:3] * 0.5, torch.ones_like(p[:, :1])], 1)[None]
    rast, _ = dr.rasterize(ctx, clip, tri, (R, R))
    t, _ = dr.interpolate(uv[None], rast, tri)
    alb = dr.texture(tex, t, filter_mode="linear")
    fid = rast[..., 3].long() - 1
    n = (fn @ m.T)[fid.clamp(min=0)]
    light = torch.nn.functional.normalize(torch.tensor([0.4, 0.6, -0.7], device=dev), dim=0)
    shade = 0.35 + 0.65 * (n @ light).abs().unsqueeze(-1)
    col = torch.where(rast[..., 3:] > 0, (alb * 0.6 + 0.4) * shade, torch.ones_like(alb))
    col = F.avg_pool2d(col[0].permute(2, 0, 1)[None], SS)[0].permute(1, 2, 0)   # 4x4 supersampling
    return (col.flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
row = [shot(0, -10, 0.9, 0, 0), shot(35, -25, 0.9, 0, 0), shot(0, -10, 3.0, -0.55, 0.05), shot(35, -25, 3.0, 0.0, -0.05)]
Image.fromarray(np.concatenate(row, 1)).save(out); print("saved", out)
