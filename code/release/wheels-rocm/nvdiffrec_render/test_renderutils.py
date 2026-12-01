# HIP kernels of nvdiffrec_render.renderutils vs the pure-torch references (use_python=True), forward and backward.
# Cubemap ops have no python path in the package: a dense torch reference of the same kernel math stands in.
import sys, types, time, json
import numpy as np
import torch

# light.py imports nvdiffrast at module level; build_mips() never calls it, so a stub is enough here.
sys.modules.setdefault('nvdiffrast', types.ModuleType('nvdiffrast'))
sys.modules.setdefault('nvdiffrast.torch', types.ModuleType('nvdiffrast.torch'))

import nvdiffrec_render.renderutils as ru
from nvdiffrec_render.renderutils import _C

dev = 'cuda'
torch.manual_seed(0)
res = {}

def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-12)).item()

def check(name, fn, inputs, rtol=None):
    """fn(*inputs, use_python) -> tensor; compares forward and grads of every float input."""
    a = [x.clone().requires_grad_(x.is_floating_point()) for x in inputs]
    b = [x.clone().requires_grad_(x.is_floating_point()) for x in inputs]
    ya, yb = fn(*a, False), fn(*b, True)
    g = torch.rand_like(yb)
    ga = torch.autograd.grad(ya, [x for x in a if x.requires_grad], g, allow_unused=True)
    gb = torch.autograd.grad(yb, [x for x in b if x.requires_grad], g, allow_unused=True)
    fwd = (ya - yb).abs().max().item()
    bwd = max(((p - q).abs().max().item() if p is not None and q is not None else 0.0) for p, q in zip(ga, gb))
    bwd_rel = max((rel(p, q) if p is not None and q is not None else 0.0) for p, q in zip(ga, gb))
    res[name] = dict(fwd_abs=fwd, fwd_rel=rel(ya, yb), bwd_abs=bwd, bwd_rel=bwd_rel)

def unit(*s):
    return torch.nn.functional.normalize(torch.randn(*s, device=dev), dim=-1)

B, H, W = 1, 64, 64
N3 = lambda: unit(B, H, W, 3)
pos = torch.randn(B, H, W, 3, device=dev)
view = torch.randn(B, 1, 1, 3, device=dev) * 4
light = torch.randn(B, 1, 1, 3, device=dev) * 4
cosT = torch.rand(B, H, W, 1, device=dev) * 0.98 + 0.01
alphaSqr = torch.rand(B, H, W, 1, device=dev) * 0.9 + 0.05

check('xfm_points', lambda p, m, u: ru.xfm_points(p, m, use_python=u),
      [torch.randn(2, 1000, 3, device=dev), torch.randn(2, 4, 4, device=dev)])
check('xfm_vectors', lambda p, m, u: ru.xfm_vectors(p, m, use_python=u),
      [torch.randn(2, 1000, 3, device=dev), torch.randn(2, 4, 4, device=dev)])
check('prepare_shading_normal', lambda *x: ru.prepare_shading_normal(*x[:-1], two_sided_shading=True, opengl=True, use_python=x[-1]),
      [pos, view, N3(), N3(), N3(), N3()])
check('lambert', lambda n, w, u: ru.lambert(n, w, use_python=u), [N3(), N3()])
check('frostbite_diffuse', lambda n, wi, wo, r, u: ru.frostbite_diffuse(n, wi, wo, r, use_python=u),
      [N3(), N3(), N3(), torch.rand(B, H, W, 1, device=dev)])
check('fresnel_shlick', lambda a, b, c, u: ru._fresnel_shlick(a, b, c, use_python=u),
      [torch.rand(B, H, W, 3, device=dev), torch.rand(B, H, W, 3, device=dev), cosT])
check('ndf_ggx', lambda a, c, u: ru._ndf_ggx(a, c, use_python=u), [alphaSqr, cosT])
check('lambda_ggx', lambda a, c, u: ru._lambda_ggx(a, c, use_python=u), [alphaSqr, cosT])
check('masking_smith', lambda a, ci, co, u: ru._masking_smith(a, ci, co, use_python=u), [alphaSqr, cosT, cosT.flip(1)])
check('pbr_specular', lambda c, n, wo, wi, a, u: ru.pbr_specular(c, n, wo, wi, a, use_python=u),
      [torch.rand(B, H, W, 3, device=dev), N3(), N3(), N3(), torch.rand(B, H, W, 1, device=dev)])
for bsdf in ('lambert', 'frostbite'):
    check(f'pbr_bsdf[{bsdf}]', lambda kd, arm, p, n, v, l, u: ru.pbr_bsdf(kd, arm, p, n, v, l, bsdf=bsdf, use_python=u),
          [torch.rand(B, H, W, 3, device=dev), torch.rand(B, H, W, 3, device=dev), pos, N3(), view, light])
for loss in ('l1', 'mse', 'smape', 'relmse'):
    for tm in ('none', 'log_srgb'):
        check(f'image_loss[{loss},{tm}]', lambda i, t, u: ru.image_loss(i, t, loss=loss, tonemapper=tm, use_python=u),
              [torch.rand(2, 96, 80, 3, device=dev) * 2, torch.rand(2, 96, 80, 3, device=dev) * 2])

# --- cubemaps: dense reference of the kernels' math
def cube_dirs(n):
    f = 2.0 * ((torch.arange(n, device=dev, dtype=torch.float64) + 0.5) / n) - 1.0
    fy, fx = torch.meshgrid(f, f, indexing='ij')
    one = torch.ones_like(fx)
    sides = [(one, -fy, -fx), (-one, -fy, fx), (fx, one, fy), (fx, -one, -fy), (fx, -fy, one), (-fx, -fy, -one)]
    d = torch.stack([torch.stack(s, -1) for s in sides])  # 6, n(y), n(x), 3
    return torch.nn.functional.normalize(d, dim=-1).reshape(-1, 3)

def pixel_area(n):
    h = n // 2
    i = torch.arange(n, device=dev, dtype=torch.float64)
    a = (i - h).abs()
    d = torch.atan((a + 1) / h) - torch.atan(a / h)
    return (d[:, None] * d[None, :]).expand(6, n, n).reshape(-1)

def diffuse_ref(cm):
    n = cm.shape[1]; D = cube_dirs(n); A = pixel_area(n)
    Wm = (D @ D.T).clamp(0.0, 0.999) * A[None, :] / 3.141592
    return (Wm @ cm.double().reshape(-1, 3)).reshape(6, n, n, 3).float()

def specular_ref(cm, rough, cutoff, capture=None):
    n = cm.shape[1]; D = cube_dirs(n); A = pixel_area(n)
    dp = D @ D.T                                                       # [out, in]
    Hh = torch.nn.functional.normalize(D[None, :, :] + D[:, None, :], dim=-1)
    vdh = (D[:, None, :] * Hh).sum(-1).clamp_min(0).clamp(0, 1)
    a2 = (rough * rough) ** 2
    d = (vdh * a2 - vdh) * vdh + 1.0
    ndf = a2 / (d * d * np.pi)
    # The kernel only visits texels inside the per-side rectangles of _C.specular_bounds (checked separately by
    # bounds_check.py against an emulation of its tile culling): restrict the reference the same way.
    bnd = _C.specular_bounds(n, cutoff).double().reshape(-1, 6, 4)  # [out, side, (xmin,xmax,ymin,ymax)]
    i = torch.arange(n, device=dev, dtype=torch.float64)
    sx = i[None, None, :].expand(6, n, n).reshape(-1); sy = i[None, :, None].expand(6, n, n).reshape(-1)
    side = torch.arange(6, device=dev)[:, None, None].expand(6, n, n).reshape(-1)
    b = bnd[:, side, :]                                                # [out, in, 4]
    inside = (sx >= b[..., 0]) & (sx <= b[..., 1]) & (sy >= b[..., 2]) & (sy <= b[..., 3])
    D32 = D.float()
    Wm = torch.where(((D32 @ D32.T) >= np.float32(cutoff)) & inside, dp.clamp_min(0) * ndf * A[None, :] / 4.0, torch.zeros_like(dp))
    if capture is not None:
        capture['W'] = Wm
    out = (Wm @ cm.double().reshape(-1, 3)) / Wm.sum(1, keepdim=True)
    return out.reshape(6, n, n, 3).float()

def ndf_cutoff(rough, cutoff=0.99):  # same as ops.__ndfBounds
    costheta = np.cos(np.linspace(0, np.pi / 2.0, 1000000))
    c = np.clip(costheta, 0, 1); a2 = rough ** 4
    D = np.cumsum(a2 / (((c * a2 - c) * c + 1.0) ** 2 * np.pi))
    return costheta[np.argmax(D >= D[-1] * cutoff)]

def check_cube(name, fn, ref, cm):
    a = cm.clone().requires_grad_(); b = cm.clone().requires_grad_()
    ya, yb = fn(a), ref(b)
    g = torch.rand_like(yb)
    (ga,), (gb,) = torch.autograd.grad(ya, [a], g), torch.autograd.grad(yb, [b], g)
    nan_a, nan_b = torch.isnan(ya), torch.isnan(yb)
    ya, yb, ga, gb = [t.nan_to_num() for t in (ya, yb, ga, gb)]
    res[name] = dict(fwd_abs=(ya - yb).abs().max().item(), fwd_rel=rel(ya, yb),
                     bwd_abs=(ga - gb).abs().max().item(), bwd_rel=rel(ga, gb),
                     nan_texels=int(nan_a.sum().item()) // 3, nan_mismatch=int((nan_a != nan_b).sum().item()))

cm = torch.rand(6, 16, 16, 3, device=dev)
check_cube('diffuse_cubemap', ru.diffuse_cubemap, diffuse_ref, cm)

# raw specular kernels (col + weight sum, and the bwd scatter), no division: valid where the lobe finds no texel too
for r in (0.08, 0.1, 0.3, 0.5, 1.0):
    c = float(ndf_cutoff(r)); n = 16
    bounds = _C.specular_bounds(n, c)
    fwd = _C.specular_cubemap_fwd(cm, bounds, r, c)                   # [6,n,n,4]
    _cap = {}
    specular_ref(cm, r, c, _cap)
    Wm = _cap['W']
    ref_col = (Wm @ cm.double().reshape(-1, 3)).reshape(6, n, n, 3)
    ref_ws = Wm.sum(1).reshape(6, n, n)
    g = torch.rand(6, n, n, 3, device=dev)
    bwd = _C.specular_cubemap_bwd(cm, bounds, g, r, c)
    ref_bwd = (Wm.T @ g.double().reshape(-1, 3)).reshape(6, n, n, 3)
    res[f'specular_cubemap_raw[r={r}]'] = dict(
        col_rel=rel(fwd[..., :3].double(), ref_col), wsum_rel=rel(fwd[..., 3].double(), ref_ws),
        bwd_rel=rel(bwd.double(), ref_bwd), empty_lobe_texels=int((ref_ws == 0).sum().item()))
for r in (0.08, 0.1, 0.3, 0.5, 1.0):
    c = ndf_cutoff(r)
    check_cube(f'specular_cubemap[r={r}]', lambda x: ru.specular_cubemap(x, r, 0.99),
               lambda x: specular_ref(x, r, float(c)), cm)

# --- what Pixal3D does: EnvironmentLight(latlong_to_cubemap(.., [512, 512])).build_mips()
from nvdiffrec_render.light import EnvironmentLight
env = torch.rand(6, 512, 512, 3, device=dev)
torch.cuda.synchronize(); t = time.time()
el = EnvironmentLight(env); el.build_mips()
torch.cuda.synchronize()
const = EnvironmentLight(torch.full((6, 512, 512, 3), 0.5, device=dev)); const.build_mips()
res['build_mips_512'] = dict(nan_per_level=[int(torch.isnan(s).sum().item()) for s in el.specular],seconds=round(time.time() - t, 3),
                             finite=all(torch.isfinite(s).all().item() for s in el.specular) and torch.isfinite(el.diffuse).all().item(),
                             spec_shapes=[list(s.shape) for s in el.specular],
                             const_diffuse_min_max=[const.diffuse.min().item(), const.diffuse.max().item()],
                             const_spec0_min_max=[const.specular[0].min().item(), const.specular[0].max().item()])
res['peak_card_mib'] = torch.cuda.max_memory_allocated() // 2**20
print(json.dumps(res, indent=1))
