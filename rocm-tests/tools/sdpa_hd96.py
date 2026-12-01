"""torch SDPA on this card at Hi3D's head size (96) vs 64 and 128, long sequences, fp16: which kernel and how fast."""
import time, torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
for d in (64, 96, 128):
    for n in (16384, 65536):
        q, k, v = (torch.randn(1, 16, n, d, device="cuda", dtype=torch.float16) for _ in range(3))
        res = []
        for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
            try:
                with sdpa_kernel([be]):
                    F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize(); s = time.time()
                    F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize()
                res.append(f"{name} {(time.time()-s)*1e3:7.1f} ms")
            except Exception as e:
                res.append(f"{name} NO ({str(e).splitlines()[0][:50]})")
        F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize(); s = time.time()
        F.scaled_dot_product_attention(q, k, v); torch.cuda.synchronize()
        res.append(f"default {(time.time()-s)*1e3:7.1f} ms")
        print(f"head {d:3d} seq {n:6d}: " + " | ".join(res), flush=True)
        del q, k, v
