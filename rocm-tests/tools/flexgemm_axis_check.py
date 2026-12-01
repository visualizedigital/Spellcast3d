"""Which weight-axis order makes flex_gemm's submanifold conv equal spconv's semantics (= torch conv3d with the spconv
weight (Co, k0, k1, k2, Ci) permuted to (Co, Ci, k0, k1, k2), coords [b, x0, x1, x2] as the D, H, W axes)?"""
import torch, torch.nn.functional as F
from flex_gemm.ops.spconv import sparse_submanifold_conv3d
torch.manual_seed(0); dev = "cuda"; R, Ci, Co, N = 24, 16, 8, 3000
xyz = torch.unique(torch.randint(0, R, (N, 3), device=dev), dim=0)
coords = torch.cat([torch.zeros_like(xyz[:, :1]), xyz], 1).int()
feats = torch.randn(len(coords), Ci, device=dev)
w = torch.randn(Co, 3, 3, 3, Ci, device=dev)          # spconv layout
b = torch.randn(Co, device=dev)
dense = torch.zeros(1, Ci, R, R, R, device=dev); dense[0, :, xyz[:, 0], xyz[:, 1], xyz[:, 2]] = feats.T
ref = F.conv3d(dense, w.permute(0, 4, 1, 2, 3), b, padding=1)[0][:, xyz[:, 0], xyz[:, 1], xyz[:, 2]].T
shape = torch.Size([1, Ci, R, R, R])
for name, perm in [("as is", (0, 1, 2, 3, 4)), ("k0<->k2", (0, 3, 2, 1, 4))]:
    out, _ = sparse_submanifold_conv3d(feats, coords, shape, w.permute(*perm).contiguous(), b, None, (1, 1, 1))
    print(f"{name:8s} max abs err {(out - ref).abs().max().item():.2e}")
