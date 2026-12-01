"""flex_gemm submanifold conv's working memory per row (peak allocated beyond its input and output), fresh
neighbour map as in each streamed slab; fp16 as Hi3D's decoder runs (sphere-shell points)."""
import sys, torch
from sparc3d.ops import sparse_backend as sb
dev = "cuda"; torch.manual_seed(0)
def shell(N, R):
    d = torch.randn(N * 2, 3, device=dev); d = d / d.norm(dim=1, keepdim=True)
    xyz = torch.unique(((d * 0.45 + 0.5) * R).long().clamp(0, R - 1), dim=0)
    return torch.cat([torch.zeros_like(xyz[:, :1]), xyz], 1).int()
for C in (128, 256, 512):
    conv = sb.Conv3d(C, C, 3).to(dev).half()
    for N, R in ((300_000, 512), (1_000_000, 1024)):
        coords = shell(N, R); n = len(coords); feats = torch.randn(n, C, device=dev, dtype=torch.float16)
        with torch.no_grad():
            conv(sb.sparse_tensor(feats, coords, (R,) * 3))          # tune / compile first
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            out = conv(sb.sparse_tensor(feats, coords, (R,) * 3)); torch.cuda.synchronize()
            extra = torch.cuda.max_memory_allocated() - base - out.features.numel() * 2
        print(f"C={C:4d} rows={n:>9,}  working bytes/row {extra / n:,.0f}", flush=True); del out
