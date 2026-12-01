"""Run with the unzipped wheel on PYTHONPATH (never pip install into the shared venv). flex_gemm ROCm wheel check: submanifold 3x3x3 conv vs dense conv3d (fp32 reference), forward and backward,
every algorithm, fp16 / bf16 / fp32; plus grid_sample_3d. Small sizes: other jobs share the card."""
import json, os, sys, time
import torch
import torch.nn.functional as F

t0 = time.time()
import flex_gemm
from flex_gemm.ops.spconv import sparse_submanifold_conv3d, set_algorithm
print("flex_gemm from", os.path.dirname(flex_gemm.__file__), f"import {time.time() - t0:.1f}s", flush=True)

dev = "cuda"
torch.manual_seed(0)
G, NV, CI, CO = int(os.environ.get("G", 40)), int(os.environ.get("NV", 20000)), 64, 64
ijk = torch.randint(0, G, (NV, 3), device=dev, dtype=torch.int32)
coords = torch.cat([torch.zeros(NV, 1, device=dev, dtype=torch.int32), ijk], 1).unique(dim=0).contiguous()
N = coords.shape[0]
feats32 = torch.randn(N, CI, device=dev)
w32 = torch.randn(CO, CI, 3, 3, 3, device=dev) / (CI * 27) ** 0.5     # dense layout (Co, Ci, Kd, Kh, Kw)
b32 = torch.randn(CO, device=dev) * 0.1
shape = torch.Size([1, CI, G, G, G])
x_i, y_i, z_i = coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()


def dense_ref(feats, w, b):
    dense = torch.zeros(1, CI, G, G, G, device=dev)
    dense[0, :, x_i, y_i, z_i] = feats.t()
    out = F.conv3d(dense, w, b, padding=1)
    return out[0, :, x_i, y_i, z_i].t()


ref = dense_ref(feats32, w32, b32)
w_flex32 = w32.permute(0, 2, 3, 4, 1).contiguous()       # Pixal3D's layout (Co, Kd, Kh, Kw, Ci)
results = {"voxels": N, "Ci": CI, "Co": CO, "grid": G}

algos = ["explicit_gemm", "implicit_gemm", "implicit_gemm_splitk", "masked_implicit_gemm", "masked_implicit_gemm_splitk"]
only = os.environ.get("ALGOS")
if only:
    algos = only.split(",")
for algo in (algos if os.environ.get('FWD', '1') == '1' else []):
    set_algorithm(algo)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        name = f"{algo}/{str(dt).split('.')[-1]}"
        f, w, b = feats32.to(dt), w_flex32.to(dt), b32.to(dt)
        try:
            torch.cuda.synchronize()
            t = time.time()
            out, cache = sparse_submanifold_conv3d(f, coords, shape, w, b, None, (1, 1, 1))
            torch.cuda.synchronize()
            first = time.time() - t
            times = []
            for _ in range(5):
                t = time.time()
                out2, _ = sparse_submanifold_conv3d(f, coords, shape, w, b, cache, (1, 1, 1))
                torch.cuda.synchronize()
                times.append(time.time() - t)
            err = (out.float() - ref).abs()
            rel = float((out.float() - ref).norm() / ref.norm())
            r = {"first_call_s": round(first, 2), "ms": round(1000 * sorted(times)[2], 3),
                 "max_err": float(err.max()), "mean_err": float(err.mean()), "rel_l2": rel,
                 "finite": bool(torch.isfinite(out).all()), "repeat_equal": bool(torch.equal(out, out2))}
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        results[name] = r
        print(name, json.dumps(r), flush=True)

# backward (fp16 and fp32) against autograd through dense conv3d
if os.environ.get("BWD", "1") == "1":
    go32 = torch.randn(N, CO, device=dev)
    fr = feats32.clone().requires_grad_(True); wr = w32.clone().requires_grad_(True); br = b32.clone().requires_grad_(True)
    dense_ref(fr, wr, br).backward(go32)
    for algo in ["implicit_gemm", "implicit_gemm_splitk", "masked_implicit_gemm", "masked_implicit_gemm_splitk"]:
        set_algorithm(algo)
        for dt in (torch.float16, torch.float32):
            name = f"bwd/{algo}/{str(dt).split('.')[-1]}"
            try:
                f = feats32.detach().clone().to(dt).requires_grad_(True)
                w = w_flex32.detach().clone().to(dt).requires_grad_(True)
                b = b32.detach().clone().to(dt).requires_grad_(True)
                t = time.time()
                out, _ = sparse_submanifold_conv3d(f, coords, shape, w, b, None, (1, 1, 1))
                out.backward(go32.to(dt))
                torch.cuda.synchronize()
                gw = w.grad.float().permute(0, 4, 1, 2, 3)
                r = {"first_call_s": round(time.time() - t, 2)}
                for k, got, want in (("dfeat", f.grad.float(), fr.grad), ("dweight", gw, wr.grad), ("dbias", b.grad.float(), br.grad)):
                    r[k + "_rel_l2"] = float((got - want).norm() / want.norm())
                    r[k + "_max_err"] = float((got - want).abs().max())
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            results[name] = r
            print(name, json.dumps(r), flush=True)

# grid_sample_3d (used by Pixal3D's texturing and mesh renderer)
try:
    from flex_gemm.ops.grid_sample import grid_sample_3d
    import inspect
    print("grid_sample_3d", inspect.signature(grid_sample_3d), flush=True)
except Exception as e:
    print("grid_sample import failed", e)

results["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
print("peak MiB", results["peak_mib"])
json.dump(results, open(os.environ.get("OUT", "results.json"), "w"), indent=1)
