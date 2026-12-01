"""Where a Hi3D decode convolution's time goes on flex_gemm: neighbour map + conv (fresh tensor, as each streamed
slab is), conv alone (map reused), the chunked torch path. A sphere shell of ~N points at grid R, C channels."""
import sys, time, torch
from sparc3d.ops import sparse_backend as sb
N, R, C = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
dev = "cuda"; torch.manual_seed(0)
d = torch.randn(N * 2, 3, device=dev); d = d / d.norm(dim=1, keepdim=True)
xyz = torch.unique(((d * 0.45 + 0.5) * R).long().clamp(0, R - 1), dim=0)
xyz = xyz[torch.argsort((xyz[:, 0] * R + xyz[:, 1]) * R + xyz[:, 2])]
coords = torch.cat([torch.zeros_like(xyz[:, :1]), xyz], 1).int(); n = len(coords)
feats = torch.randn(n, C, device=dev, dtype=torch.float16)
conv = sb.Conv3d(C, C, 3).to(dev).half()
def t(fn, reps=3):
    fn(); torch.cuda.synchronize(); s = time.time()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.time() - s) / reps
with torch.no_grad():
    fresh = t(lambda: conv(sb.sparse_tensor(feats, coords, (R,) * 3)))
    x = sb.sparse_tensor(feats, coords, (R,) * 3); conv(x)
    reused = t(lambda: conv(x))
    chunk = t(lambda: conv._chunked(x, sb._NeighbourData()), reps=1)
print(f"{n:,} points, {C} ch: fresh {fresh*1e3:.1f} ms | map reused {reused*1e3:.1f} ms | "
      f"neighbour map ~{(fresh-reused)*1e3:.1f} ms | chunked torch path {chunk*1e3:.0f} ms")
