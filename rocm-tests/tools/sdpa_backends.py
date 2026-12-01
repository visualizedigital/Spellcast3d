"""Which torch SDPA kernels run on this card, and how fast, at a Hi3D-like shape (bf16, 16 heads, head dim 64)."""
import os, time, torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
print("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL =", os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"))
q, k, v = (torch.randn(1, 16, 16384, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("mem-efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH), ("default", None)):
    try:
        ctx = sdpa_kernel([be]) if be is not None else torch.autocast("cuda", enabled=False)
        with ctx:
            F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            s = time.time()
            for _ in range(5): F.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
        print(f"{name:14s} {(time.time()-s)/5*1e3:8.1f} ms  peak {torch.cuda.max_memory_allocated()/2**20:7.0f} MiB")
    except Exception as e:
        print(f"{name:14s} unavailable: {str(e).splitlines()[0][:110]}")
