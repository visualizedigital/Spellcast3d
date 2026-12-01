"""Run o_voxel's compiled ops on one mesh and save the results, to compare two builds.
usage: python test_ops.py <mesh.ply> <out.npz> [grid res, default 256]
Needs o_voxel importable: o_voxel/__init__ imports postprocess, so flex_gemm, nvdiffrast and cumesh (a stub will do) must import too.
Compare two runs with compare.py <a.npz> <b.npz>."""
import sys, time, tempfile, os
import numpy as np, torch, trimesh
import o_voxel
from o_voxel import _C

mesh_path, out_path = sys.argv[1], sys.argv[2]
res = int(sys.argv[3]) if len(sys.argv) > 3 else 256
print("o_voxel", o_voxel.__file__, "torch", torch.__version__, torch.cuda.get_device_name(0))
out = {}

m = trimesh.load(mesh_path, process=False, force='mesh')
v = torch.tensor(np.asarray(m.vertices), dtype=torch.float32)
lo, hi = v.min(0).values, v.max(0).values
v = (v - (lo + hi) / 2) / (hi - lo).max()            # into [-0.5, 0.5]^3, as Pixal3D's hi3d.dual_grid
v = v.clamp(-0.5 + 1e-6, 0.5 - 1e-6).contiguous()
f = torch.tensor(np.asarray(m.faces), dtype=torch.int32).contiguous()
print(f"mesh: {v.shape[0]} verts {f.shape[0]} faces")

# 1. mesh -> flexible dual grid (CPU, Eigen QEF): Pixal3D hi3d.dual_grid / trellis2_texturing
t = time.time()
idx, dual, inter = o_voxel.convert.mesh_to_flexible_dual_grid(
    v, f, grid_size=res, aabb=[[-0.5] * 3, [0.5] * 3],
    face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)
print(f"dual grid {res}: {idx.shape[0]} voxels, {int(inter.sum())} intersected edges, {time.time() - t:.1f} s")
order = np.lexsort(idx.numpy().T[::-1])
out.update(fdg_idx=idx.numpy()[order], fdg_dual=dual.numpy()[order], fdg_inter=inter.numpy()[order])

# 2. dual grid -> mesh (GPU hashmap insert/lookup): fdg_vae.flexible_dual_grid_to_mesh / dual_grid_faces
torch.cuda.synchronize(); t = time.time()
coords = idx.cuda().int()
dual_c = dual.cuda().float()
inter_c = inter.cuda().bool()
sw = torch.ones(coords.shape[0], 1, device='cuda')
vm, fm = o_voxel.convert.flexible_dual_grid_to_mesh(coords, dual_c, inter_c, sw,
                                                     aabb=[[-0.5] * 3, [0.5] * 3], grid_size=res, train=False)
torch.cuda.synchronize()
print(f"mesh back: {vm.shape[0]} verts {fm.shape[0]} faces, {time.time() - t:.2f} s")
out.update(m_verts=vm.cpu().numpy(), m_faces=fm.cpu().numpy())

# 2b. hashmap directly: lookups of present and absent keys
from o_voxel.convert.flexible_dual_grid import _init_hashmap
grid = torch.tensor([res] * 3, dtype=torch.int32, device='cuda')
hm = _init_hashmap(grid, 2 * coords.shape[0], device='cuda')
keys = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)
_C.hashmap_insert_3d_idx_as_val_cuda(*hm, keys, *grid.tolist())
got = _C.hashmap_lookup_3d_cuda(*hm, keys, *grid.tolist()).long()
miss = keys.clone(); miss[:, 1:] = (miss[:, 1:] + res // 2) % res
gotm = _C.hashmap_lookup_3d_cuda(*hm, miss, *grid.tolist()).long()
ok = bool((got == torch.arange(coords.shape[0], device='cuda')).all())
print(f"hashmap: all {coords.shape[0]} keys found at their index = {ok}")
out.update(hm_ok=np.array(ok))

# 3. serialize: z-order / hilbert, CPU vs GPU, round trip
c = idx[:200000].int()
for mode in ('z_order', 'hilbert'):
    cpu = o_voxel.serialize.encode_seq(c, mode=mode)
    gpu = o_voxel.serialize.encode_seq(c.cuda(), mode=mode).cpu()
    back = o_voxel.serialize.decode_seq(gpu.cuda(), mode=mode).cpu()
    print(f"{mode}: cpu==gpu {bool((cpu == gpu).all())}, gpu round trip {bool((back == c).all())}")
    out[f"ser_{mode}"] = gpu.numpy()

# 4. sparse voxel octree io (CPU): write / read .vxz
with tempfile.TemporaryDirectory() as d:
    attr = {'base_color': (torch.rand(idx.shape[0], 3, generator=torch.Generator().manual_seed(0)) * 255).to(torch.uint8)}
    p = os.path.join(d, 'x.vxz')
    o_voxel.io.write(p, idx.int(), attr)
    c2, a2 = o_voxel.io.read(p)
    o2 = np.lexsort(c2.numpy().T[::-1])
    o1 = np.lexsort(idx.numpy().T[::-1])
    rt = bool((c2.numpy()[o2] == idx.numpy()[o1]).all() and (a2['base_color'].numpy()[o2] == attr['base_color'].numpy()[o1]).all())
    print(f"vxz: {os.path.getsize(p)} bytes, round trip {rt}")
    out.update(vxz_ok=np.array(rt))

# 5. voxel rasterizer (GPU): pixal3d VoxelRenderer
pos = ((coords.float() + 0.5) / res - 0.5).contiguous()
col = (pos + 0.5).contiguous()
ext = torch.eye(4, device='cuda'); ext[2, 3] = 2.0                    # camera 2 units back, looking down +z
intr = torch.tensor([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1]], device='cuda')
r = o_voxel.rasterize.VoxelRenderer({'resolution': 256}).render(pos, col, 1.0 / res, ext, intr)
torch.cuda.synchronize()
print(f"render: alpha cover {float((r.alpha > 0.5).float().mean()):.4f}, depth {float(r.depth[r.alpha > 0.5].mean()):.4f}")
out.update(r_attr=r.attr.cpu().numpy(), r_depth=r.depth.cpu().numpy(), r_alpha=r.alpha.cpu().numpy())

np.savez_compressed(out_path, **out)
print("saved", out_path, "peak VRAM", torch.cuda.max_memory_allocated() >> 20, "MB")
