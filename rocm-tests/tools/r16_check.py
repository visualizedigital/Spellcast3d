"""The AMDGCN fp32 -> fp16 -> fp32 round trip used by sparc3d.nn.fused.r16 on ROCm, against torch's
x.half().float(), bit for bit (keep ASM in step with fused.py)."""
import torch, triton, triton.language as tl
ASM = tl.constexpr("v_cvt_f16_f32 $0, $1\n\tv_cvt_f32_f16 $0, $0")
@triton.jit
def k(X, Y, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B); m = o < n
    x = tl.load(X + o, mask=m)
    tl.store(Y + o, tl.inline_asm_elementwise(ASM, "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1), mask=m)
x = torch.cat([torch.randn(1 << 20, device="cuda") * s for s in (1e-6, 1e-3, 1, 1e3, 7e4)])
y = torch.empty_like(x); k[(triton.cdiv(len(x), 1024),)](x, y, len(x), B=1024)
ref = x.half().float()
same = (y.view(torch.int32) == ref.view(torch.int32)) | (y.isinf() & ref.isinf() & (y.sign() == ref.sign()))
print(f"bit-exact {same.float().mean().item()*100:.4f}% of {len(x)} values")
