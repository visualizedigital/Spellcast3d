"""cumesh as o_voxel.postprocess.to_glb's remesh branch uses it, on one TRELLIS draft mesh.

    python test_to_glb.py <mesh.ply> <out.json> [target_faces=60000] [resolution=512]

Stages: init + fill_holes(3e-2) -> cuBVH -> remesh_narrow_band_dc (unit box, band 1, project_back 0.9) -> simplify
-> uv_unwrap (to_glb's chart kwargs) -> compute_vertex_normals. Peak VRAM: the device-wide used memory (mem_get_info,
sampled every 2 ms on a thread) above the baseline at start, since cumesh allocates with cudaMalloc outside torch's
allocator; torch's own max_memory_allocated is reported too.
"""
import json, sys, threading, time
import numpy as np
import torch
import trimesh
import cumesh

ply, out_json = sys.argv[1], sys.argv[2]
target = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
resolution = int(sys.argv[4]) if len(sys.argv) > 4 else 512

dev = torch.device("cuda")
torch.cuda.init()
torch.zeros(1, device=dev)
free0, total = torch.cuda.mem_get_info()
base_used = total - free0
peak = [0]
stop = [False]

def sampler():
    while not stop[0]:
        f, t = torch.cuda.mem_get_info()
        peak[0] = max(peak[0], (t - f) - base_used)
        time.sleep(0.002)

th = threading.Thread(target=sampler, daemon=True)

def stats(v, f, tag):
    v = v.float(); f = f.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(dim=1).values
    _, cnt = torch.unique(e, dim=0, return_counts=True)
    a = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]).norm(dim=1) / 2
    return {
        "stage": tag, "verts": int(v.shape[0]), "faces": int(f.shape[0]),
        "bbox_min": [round(x, 5) for x in v.min(0).values.tolist()],
        "bbox_max": [round(x, 5) for x in v.max(0).values.tolist()],
        "area": round(float(a.sum()), 5), "nan": bool(torch.isnan(v).any()),
        "bad_index": bool((f.min() < 0) or (f.max() >= v.shape[0])),
        "degenerate_faces": int((a < 1e-12).sum()),
        "boundary_edges": int((cnt == 1).sum()), "nonmanifold_edges": int((cnt > 2).sum()),
    }

m = trimesh.load(ply, process=False)
V = torch.tensor(np.asarray(m.vertices), dtype=torch.float32, device=dev)
F = torch.tensor(np.asarray(m.faces), dtype=torch.int32, device=dev)
report = {"cumesh": cumesh.__file__, "torch": torch.__version__, "input": stats(V, F, "input"),
          "target_faces": target, "resolution": resolution, "stages": [], "time_s": {}}

# warm-up on a small slice (code-object load, first-call costs) so the timings are steady-state
_w = cumesh.CuMesh(); _w.init(V, F[:20000]); _w.fill_holes(max_hole_perimeter=3e-2); _w.simplify(5000); del _w
torch.cuda.synchronize(); torch.cuda.empty_cache()
free0, total = torch.cuda.mem_get_info(); base_used = total - free0
th.start()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize(); t_all = time.perf_counter()

def timed(name, fn):
    torch.cuda.synchronize(); t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize(); report["time_s"][name] = round(time.perf_counter() - t, 3)
    return r

mesh = cumesh.CuMesh()
def fill():
    mesh.init(V, F)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    return mesh.read()
vertices, faces = timed("fill_holes", fill)
report["stages"].append(stats(vertices, faces, "fill_holes"))

bvh = timed("bvh", lambda: cumesh.cuBVH(vertices, faces))

aabb = torch.tensor([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], dtype=torch.float32, device=dev)
center = aabb.mean(dim=0)
scale = (aabb[1] - aabb[0]).max().item()
band = 1
def remesh():
    mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
        vertices, faces, center=center, scale=(resolution + 3 * band) / resolution * scale,
        resolution=resolution, band=band, project_back=0.9, verbose=False, bvh=bvh))
    return mesh.read()
rv, rf = timed("remesh", remesh)
report["stages"].append(stats(rv, rf, "remesh"))

def simp():
    mesh.simplify(target, verbose=False)
    return mesh.read()
sv, sf = timed("simplify", simp)
report["stages"].append(stats(sv, sf, "simplify"))

def unwrap():
    return mesh.uv_unwrap(
        compute_charts_kwargs={"threshold_cone_half_angle_rad": np.radians(90.0), "refine_iterations": 0,
                               "global_iterations": 1, "smooth_strength": 1},
        return_vmaps=True, verbose=False)
ov, of, ouv, ovm = timed("uv_unwrap", unwrap)
ov, of, ouv, ovm = ov.cuda(), of.cuda(), ouv.cuda(), ovm.cuda()
mesh.compute_vertex_normals()
normals = mesh.read_vertex_normals()[ovm]
torch.cuda.synchronize()
report["time_s"]["total"] = round(time.perf_counter() - t_all, 3)
stop[0] = True; th.join()

s = stats(ov, of, "uv_unwrap")
s["uv_min"] = [round(x, 4) for x in ouv.min(0).values.tolist()]
s["uv_max"] = [round(x, 4) for x in ouv.max(0).values.tolist()]
s["uv_nan"] = bool(torch.isnan(ouv).any())
s["normals_unit_frac"] = round(float(((normals.norm(dim=1) - 1).abs() < 1e-3).float().mean()), 4)
# UV area per face: how many charts collapsed to nothing
uva = (ouv[of[:, 1].long()] - ouv[of[:, 0].long()])
uvb = (ouv[of[:, 2].long()] - ouv[of[:, 0].long()])
s["uv_zero_area_faces"] = int(((uva[:, 0] * uvb[:, 1] - uva[:, 1] * uvb[:, 0]).abs() < 1e-12).sum())
s["vmap_max_ok"] = bool(ovm.max().item() < sv.shape[0])
report["stages"].append(s)

# Distance from the final surface to the input surface (sampled points, BVH of the filled input)
tm = trimesh.Trimesh(ov.cpu().numpy(), of.cpu().numpy(), process=False)
pts, _ = trimesh.sample.sample_surface(tm, 200000, seed=0)
d = bvh.unsigned_distance(torch.tensor(pts, dtype=torch.float32, device=dev))[0]
report["dist_to_input"] = {"mean": float(d.mean()), "p99": float(d.quantile(0.99)), "max": float(d.max())}
report["peak_vram_mb_device"] = round(peak[0] / 2**20, 1)
report["peak_vram_mb_torch"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
json.dump(report, open(out_json, "w"), indent=1)
tm.export(out_json.replace(".json", ".ply"))
print(json.dumps({k: report[k] for k in ("time_s", "peak_vram_mb_device", "peak_vram_mb_torch", "dist_to_input")}))
for st in report["stages"]:
    print(st)
