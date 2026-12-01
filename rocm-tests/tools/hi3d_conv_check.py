"""Hi3D's flex_gemm submanifold conv (sparc3d.ops.sparse_backend) against torch's dense conv3d: the flex_gemm path,
the chunked path (forced), and the cached neighbour map on a second call; fp32 and fp16."""
import torch, torch.nn.functional as F
from sparc3d.ops import sparse_backend as sb
assert sb.backend() == "flex_gemm"
torch.manual_seed(0); dev = "cuda"; R, Ci, Co = 40, 32, 24
xyz = torch.unique(torch.randint(0, R, (20000, 3), device=dev), dim=0)
coords = torch.cat([torch.zeros_like(xyz[:, :1]), xyz], 1).int()
feats = torch.randn(len(coords), Ci, device=dev)
conv = sb.Conv3d(Ci, Co, 3).to(dev)
with torch.no_grad():
    conv.weight.normal_(); conv.bias.normal_()
    dense = torch.zeros(1, Ci, R, R, R, device=dev); dense[0, :, xyz[:, 0], xyz[:, 1], xyz[:, 2]] = feats.T
    ref = F.conv3d(dense, conv.weight.permute(0, 4, 1, 2, 3), conv.bias, padding=1)[0][:, xyz[:, 0], xyz[:, 1], xyz[:, 2]].T
    scale = ref.abs().max().item()
    for dtype in (torch.float32, torch.float16):
        c = conv.to(dtype)
        t = sb.sparse_tensor(feats.to(dtype), coords, (R, R, R))
        a = c(t); b = c(sb.sparse_tensor_from(feats.to(dtype), coords, {"spatial_shape": [R]*3, "batch_size": 1, "indice_dict": t.indice_dict}))
        ch = c._chunked(t, sb._NeighbourData()).to(feats.dtype)
        rel = lambda o: ((o.features if hasattr(o, "features") else o).float() - ref).abs().max().item() / scale
        print(f"{str(dtype):14s} flex {rel(a):.2e}  cached {rel(b):.2e}  chunked {rel(ch):.2e}  out dtype {a.features.dtype}")
