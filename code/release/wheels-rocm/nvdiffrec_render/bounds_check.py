# Emulates SpecularBoundsKernel (tile culling included) in float32 torch and compares with _C.specular_bounds.
import torch, numpy as np
from nvdiffrec_render.renderutils import _C
def c2d(x, y, s, n):
    fx = 2.0 * ((x.float() + 0.5) / n) - 1.0; fy = 2.0 * ((y.float() + 0.5) / n) - 1.0; one = torch.ones_like(fx)
    v = [torch.stack(t, -1) for t in [(one, -fy, -fx), (-one, -fy, fx), (fx, one, fy), (fx, -one, -fy), (fx, -fy, one), (-fx, -fy, -one)]][s]
    return v / v.norm(dim=-1, keepdim=True)
def bounds_ref(n, cut, T=16):
    i = torch.arange(n); Y, X = torch.meshgrid(i, i, indexing='ij')
    out = torch.zeros(6, n, n, 24)
    for pz in range(6):
        V = c2d(X, Y, pz, n)                                 # [n,n,3] (py, px)
        for s in range(6):
            mnx = torch.full((n, n), n - 1); mxx = torch.zeros(n, n, dtype=torch.long); mny = mnx.clone(); mxy = mxx.clone()
            for tx in range((n + T - 1) // T):
                for ty in range((n + T - 1) // T):
                    tsx, tsy = tx * T, ty * T; tex, tey = min((tx + 1) * T, n), min((ty + 1) * T, n)
                    L = torch.stack([c2d(torch.tensor(a), torch.tensor(b), s, n) for a, b in [(tsx, tsy), (tex, tsy), (tsx, tey), (tex, tey)]])
                    lo, hi = L.min(0).values, L.max(0).values
                    maxdp = torch.maximum(lo * V, hi * V).sum(-1)
                    ty_, tx_ = torch.meshgrid(torch.arange(tsy, tey), torch.arange(tsx, tex), indexing='ij')
                    Lt = c2d(tx_, ty_, s, n).reshape(-1, 3)
                    hit = ((V.reshape(-1, 1, 3) * Lt[None]).sum(-1) >= cut) & (maxdp.reshape(-1, 1) >= cut)
                    big = torch.tensor(10**6)
                    xs, ys = tx_.reshape(1, -1), ty_.reshape(1, -1)
                    mnx = torch.minimum(mnx, torch.where(hit, xs, big).min(1).values.reshape(n, n))
                    mxx = torch.maximum(mxx, torch.where(hit, xs, -big).max(1).values.reshape(n, n))
                    mny = torch.minimum(mny, torch.where(hit, ys, big).min(1).values.reshape(n, n))
                    mxy = torch.maximum(mxy, torch.where(hit, ys, -big).max(1).values.reshape(n, n))
            out[pz, :, :, s*4:s*4+4] = torch.stack([mnx, mxx, mny, mxy], -1).float()
    return out
for n, cut in [(16, 0.9994305172875223), (16, 0.9476708972093811), (32, 0.99), (64, 0.9906644237526224)]:
    k = _C.specular_bounds(n, cut).cpu(); r = bounds_ref(n, np.float32(cut))
    empty_own = 0
    print(n, round(cut, 5), 'shape', tuple(k.shape), 'mismatched entries', (k != r).sum().item(), 'of', k.numel())
