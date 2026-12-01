"""AMD vs NVIDIA parity: for each prop, the two GLBs' stats, symmetric surface distance (points sampled on each,
nearest point on the other, in units of the bounding-box diagonal), and a lit two-row render (AMD top, NVIDIA below).
usage: parity_compare.py <amd projects dir> <nvidia dir> <out dir> <name>..."""
import json, sys, numpy as np, torch, trimesh, nvdiffrast.torch as dr
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
amd_dir, nv_dir, out_dir, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
dev = "cuda"; ctx = dr.RasterizeCudaContext(); OUT, SS = 640, 3
def load(p):
    g = next(iter(trimesh.load(p).geometry.values()))
    _, w = np.unique(np.round(g.vertices, 6), axis=0, return_inverse=True); f = w.reshape(-1)[g.faces]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = w.max() + 1
    nc, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    share = np.bincount(lab[f[:, 0]]).max() / len(f)
    return g, {"faces": len(g.faces), "pieces": int(nc), "main_share": round(float(share), 3)}
def shot(g, yaw, pitch):
    v = torch.tensor(g.vertices, dtype=torch.float32, device=dev); v = v - (v.max(0).values + v.min(0).values) / 2; v = v / v.abs().max()
    tri = torch.tensor(g.faces, dtype=torch.int32, device=dev)
    uv = torch.tensor(g.visual.uv, dtype=torch.float32, device=dev); uv[:, 1] = 1 - uv[:, 1]
    tex = torch.tensor(np.asarray(g.visual.material.baseColorTexture.convert("RGB")), dtype=torch.float32, device=dev)[None] / 255
    a, b = np.radians(yaw), np.radians(pitch)
    ry = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32, device=dev)
    rx = torch.tensor([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]], dtype=torch.float32, device=dev)
    m = rx @ ry; p = v @ m.T; R = OUT * SS
    clip = torch.cat([p[:, :1] * .9, p[:, 1:2] * .9, p[:, 2:3] * .5, torch.ones_like(p[:, :1])], 1)[None]
    rast, _ = dr.rasterize(ctx, clip, tri, (R, R)); t, _ = dr.interpolate(uv[None], rast, tri)
    alb = dr.texture(tex, t, filter_mode="linear")
    fn = F.normalize(torch.cross(v[tri[:, 1].long()] - v[tri[:, 0].long()], v[tri[:, 2].long()] - v[tri[:, 0].long()], dim=1), dim=1)
    n = (fn @ m.T)[(rast[..., 3].long() - 1).clamp(min=0)]
    shade = 0.45 + 0.55 * (n @ F.normalize(torch.tensor([.4, .6, -.7], device=dev), dim=0)).abs().unsqueeze(-1)
    col = torch.where(rast[..., 3:] > 0, alb * shade * 1.15, torch.ones_like(alb))
    col = F.avg_pool2d(col[0].permute(2, 0, 1)[None], SS)[0].permute(1, 2, 0)
    return (col.flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
def distance(ga, gb, n=200_000):
    pa, pb = ga.sample(n), gb.sample(n); diag = np.linalg.norm(ga.bounds[1] - ga.bounds[0])
    da, _ = cKDTree(pb).query(pa); db, _ = cKDTree(pa).query(pb); d = np.concatenate([da, db]) / diag
    return {"mean": round(float(d.mean()), 5), "p95": round(float(np.percentile(d, 95)), 5)}
report = {}
for name in names:
    ga, sa = load(f"{amd_dir}/{name}/mesh/mesh.glb"); gb, sb = load(f"{nv_dir}/{name}/mesh.glb")
    report[name] = {"amd": sa, "nvidia": sb, "surface_distance": distance(ga, gb)}
    rows = [np.concatenate([shot(g, y, p) for y, p in ((20, -15), (200, -15))], 1) for g in (ga, gb)]
    img = Image.fromarray(np.concatenate(rows, 0)); d = ImageDraw.Draw(img)
    d.text((10, 8), "AMD RX 9070 XT", fill=(0, 0, 0)); d.text((10, OUT + 8), "NVIDIA RTX 4090", fill=(0, 0, 0))
    img.save(f"{out_dir}/{name}.jpg", quality=88); print(name, json.dumps(report[name]), flush=True)
json.dump(report, open(f"{out_dir}/parity.json", "w"), indent=1)
