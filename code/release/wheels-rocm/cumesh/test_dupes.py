"""remove_duplicate_faces (the int3 decomposer sort) and the padded-type readback against a numpy reference.

    python test_dupes.py <mesh.ply>
"""
import sys
import numpy as np
import torch
import trimesh
import cumesh

m = trimesh.load(sys.argv[1], process=False)
V = np.asarray(m.vertices, dtype=np.float32)
F = np.asarray(m.faces, dtype=np.int32)
rng = np.random.default_rng(0)
# duplicate 10 % of the faces, with their corners rotated / reflected, and shuffle
pick = rng.choice(len(F), len(F) // 10, replace=False)
dup = F[pick][:, rng.permutation(3)]
F2 = np.concatenate([F, dup])[rng.permutation(len(F) + len(dup))]
expect = len(np.unique(np.sort(F2, axis=1), axis=0))

mesh = cumesh.CuMesh()
mesh.init(torch.tensor(V, device="cuda"), torch.tensor(F2, device="cuda"))
mesh.remove_duplicate_faces()
v, f = mesh.read()
f = f.cpu().numpy()
got_unique = len(np.unique(np.sort(f, axis=1), axis=0))
print(f"faces in {len(F2)}  expect {expect}  got {len(f)}  unique-in-output {got_unique}  "
      f"verts {len(V)} -> {v.shape[0]}")
ok = len(f) == expect == got_unique

# padded readback: vertex normals (Vec3f, 16 bytes) -> (N, 3) tensor
mesh.compute_vertex_normals()
n = mesh.read_vertex_normals().cpu().numpy()
V = v.cpu().numpy()
fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
ref = np.zeros_like(V); np.add.at(ref, f[:, 0], fn); np.add.at(ref, f[:, 1], fn); np.add.at(ref, f[:, 2], fn)
ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-20)
cos = (n * ref).sum(1)
used = np.zeros(len(V), bool); used[f.ravel()] = True
print(f"normals shape {n.shape}  median cos to numpy {np.median(cos[used]):.6f}  frac cos>0.99 {(cos[used] > 0.99).mean():.4f}")
print("PASS" if ok else "FAIL")
