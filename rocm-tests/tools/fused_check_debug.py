"""How far Hi3D's fused norm_modulate is from the eager ops on this card, stage by stage."""
import torch, torch.nn.functional as F
from sparc3d.nn import fused
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(0)
x = torch.randn((37, 2112), device=dev, dtype=torch.float16, generator=g)
s1 = (1 + 0.1 * torch.randn((2112,), device=dev, generator=g)).half(); sh = (0.1 * torch.randn((2112,), device=dev, generator=g)).half()
def steps(got, want):
    w = want.float(); step = torch.where(w == 0, torch.full_like(w, 2.0 ** -24), (w.abs().log2().floor() - 10).exp2())
    d = (got.float() - w).abs() / step
    return f"max {d.max().item():.1f} steps, {(d > 2).sum().item()} of {d.numel()} over 2"
ln = F.layer_norm(x.float(), (2112,), eps=1e-6)
print("plain norm   :", steps(fused.norm_modulate(x, 1e-6), ln.half()))
print("modulated    :", steps(fused.norm_modulate(x, 1e-6, scale1=s1, shift=sh), (ln.half() * s1) + sh))
# the eager reference's own rounding: fp16 mul then fp16 add (two roundings) vs fp32 product rounded once
print("eager vs fp32 :", steps(((ln.half().float() * s1.float()).half().float() + sh.float()).half(), (ln.half() * s1) + sh))
