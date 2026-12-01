"""Welded component count + 4 textured views of a GLB, rendered with nvdiffrast (ROCm build), beside a reference image.
usage: inspect_glb.py <mesh.glb> <reference.png> <out.png>"""
import sys, numpy as np, torch, trimesh, nvdiffrast.torch as dr
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
glb, ref, out = sys.argv[1:4]
g = next(iter(trimesh.load(glb).geometry.values()))
# components with vertices welded by position (GLB splits them at UV seams)
_, weld = np.unique(np.round(g.vertices, 6), axis=0, return_inverse=True)
f = weld.reshape(-1)[g.faces]
e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
n = weld.max() + 1
ncomp, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
fl = lab[f[:, 0]]; sizes = np.bincount(fl, minlength=ncomp)
print(f"faces {len(g.faces)}  welded components {ncomp}  largest {sizes.max()/len(g.faces):.3f}  "
      f"components >1% of faces {(sizes > 0.01*len(g.faces)).sum()}")
dev = "cuda"
v = torch.tensor(g.vertices, dtype=torch.float32, device=dev); v = v - v.mean(0); v = v / v.abs().max()
tri = torch.tensor(g.faces, dtype=torch.int32, device=dev)
uv = torch.tensor(g.visual.uv, dtype=torch.float32, device=dev); uv[:, 1] = 1 - uv[:, 1]
tex = torch.tensor(np.asarray(g.visual.material.baseColorTexture.convert("RGB")), dtype=torch.float32, device=dev)[None] / 255
ctx = dr.RasterizeCudaContext(); R = 768; views = []
for yaw in (0, 90, 180, 270):
    a = np.radians(yaw); rot = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32, device=dev)
    p = v @ rot.T; clip = torch.cat([p[:, :1] * 0.9, p[:, 1:2] * 0.9, p[:, 2:3] * 0.5, torch.ones_like(p[:, :1])], 1)[None]
    rast, _ = dr.rasterize(ctx, clip, tri, (R, R))
    t, _ = dr.interpolate(uv[None], rast, tri)
    col = dr.texture(tex, t, filter_mode="linear")
    col = torch.where(rast[..., 3:] > 0, col, torch.ones_like(col))
    views.append((col[0].flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
r = Image.open(ref).convert("RGB"); r.thumbnail((R, R)); pad = Image.new("RGB", (R, R), "white"); pad.paste(r, ((R - r.width) // 2, (R - r.height) // 2))
Image.fromarray(np.concatenate([np.asarray(pad)] + views, 1)).save(out); print("saved", out)
