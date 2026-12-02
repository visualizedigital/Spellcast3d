"""Compare the released retopology convolution weights against CPU float64 conv3d.

Run once per tool in its own venv. --device cpu exercises the wheel's explicit
PyTorch implementation. --device cuda exercises the normal HIP kernels.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/spellcast/launchers"))


def explicit_cpu():
    # The wheel chooses autotune configurations when imported. No Triton kernel
    # is used here. Its own torch neighbour builder and explicit GEMM run on CPU.
    os.environ["FLEX_GEMM_USE_AUTOTUNE_CACHE"] = "0"
    with patch.object(torch.cuda, "get_device_name", return_value="CPU reference"), \
            patch.object(torch.cuda, "is_available", return_value=True):
        from flex_gemm.ops import spconv
    spconv.set_algorithm(spconv.Algorithm.EXPLICIT_GEMM)
    fn = spconv.SubMConv3dFunction
    fn._compute_neighbor_cache = staticmethod(fn._compute_neighbor_cache_torch)


def checkpoint_layers(tool):
    import attn_shim
    attn_shim.install_flash_attn_shim()
    if tool == "lato2":
        import lato2_server
        lato2_server.configure_env()
        os.environ["SPARSE_BACKEND"] = "flex_gemm"
        sys.path.insert(0, str(ROOT / "code/lato2"))
        lato2_server.install_stubs()
        from modules import sparse
        from models import VertexVAE
        ckpt = torch.load(ROOT / "models/lato2/vvae.pt", map_location="cpu", weights_only=True, mmap=True)
        model = VertexVAE(**ckpt["config"]["args"])
        model.load_state_dict(ckpt["state_dict"], strict=True)
        yield from layers("vvae", model, sparse, ckpt["state_dict"])
    else:
        import triflow_server
        repo = Path(os.environ.get("SPELLCAST_TRIFLOW_REPO", ROOT / "code/triflow")).resolve()
        triflow_server.configure_env(repo)
        os.environ["ATTN_BACKEND"] = "flash_attn"
        from triflow.models import rocm_sparse
        rocm_sparse.install()
        from direct3d_s2.modules import sparse as vae_sparse
        from trellis.modules import sparse as flow_sparse
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
        from safetensors.torch import load_file
        from triflow.datasets.mesh import MeshDataset  # also checks headless inference imports
        with initialize_config_dir(config_dir=str(repo / "configs"), version_base=None):
            cfg = compose(config_name="trellis_slatflow_latent_512").trainer
        for name, sparse, config in (("flow_model", flow_sparse, cfg.model),
                                     ("sdf_vae", vae_sparse, cfg.sdf_vae),
                                     ("nvv_vae", vae_sparse, cfg.nvv_vae)):
            state = load_file(str(ROOT / f"models/triflow/{name}.safetensors"))
            model = instantiate(config)
            model.load_state_dict(state, strict=True)
            yield from layers(name, model, sparse, state)
            del model, state


def layers(name, model, sparse, state):
    expected = {k.rsplit(".conv.", 1)[0] for k in state if k.endswith((".conv.weight", ".conv.kernel"))}
    seen = set()
    for key, layer in model.named_modules():
        if isinstance(layer, sparse.SparseConv3d):
            seen.add(key)
            native = "kernel" if key + ".conv.kernel" in state else "weight"
            yield name, key, sparse.SparseTensor, layer, state[key + ".conv." + native], native
    assert seen and seen == expected, (name, expected - seen, seen - expected)


def reference_weight(w, layout):
    if layout == "weight":
        return w.permute(0, 4, 1, 2, 3).double()
    if w.ndim == 2:
        return w.T[:, :, None, None, None].double()
    # Independent enumeration from TorchSparse's pinned get_kernel_offsets(3).
    dense = torch.empty(w.shape[2], w.shape[1], 3, 3, 3, dtype=torch.float64)
    for tap, (z, y, x) in enumerate(itertools.product(range(3), repeat=3)):
        dense[:, :, x, y, z] = w[tap].T
    return dense


@torch.no_grad()
def check(tool, device, record):
    generator = torch.Generator().manual_seed(1049)
    # Two batches in unequal extents, random gaps and unsorted spatial rows.
    coords = torch.cartesian_prod(torch.arange(2), torch.arange(3), torch.arange(4), torch.arange(3))
    coords = torch.cat([c[torch.randperm(len(c), generator=generator)[:24]] for c in coords.chunk(2)])
    for name, key, tensor, layer, native_weight, layout in checkpoint_layers(tool):
        weight = reference_weight(native_weight, layout)
        co, ci, kernel = weight.shape[:3]
        # Exercise the normal precision and the LATO launcher's explicit precision overrides.
        if tool == "lato2":
            modes = [(torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16), (torch.float32, None)]
        else:
            modes = [(torch.float32 if name == "flow_model" else torch.float16, torch.float16)]
        layer.to(device)
        for ftype, amp in modes:
            feats = torch.randn(len(coords), ci, generator=generator).to(ftype)
            if tool == "lato2" and amp:
                product_type = amp if kernel == 1 else torch.float16
            else:
                product_type = ftype
            dense = torch.zeros(2, ci, 3, 4, 3, dtype=torch.float64)
            b, x, y, z = coords.T
            dense[b, :, x, y, z] = feats.to(product_type).double()
            ref = F.conv3d(dense, weight.to(product_type).double(), padding=kernel // 2)[b, :, x, y, z]
            if kernel == 1 or layout == "kernel":
                ref = ref.to(product_type).double()
            if layer.conv.bias is not None:
                bias = layer.conv.bias.detach().cpu()
                if tool == "lato2" and kernel != 1:
                    bias = bias.to(product_type)
                ref += bias.double()
            ref = ref.to(product_type).to(ftype).double()
            sparse = tensor(feats.to(device), coords.to(device, torch.int32))
            with torch.autocast(torch.device(device).type, enabled=bool(amp), dtype=amp or torch.float16):
                out = layer(sparse)
            assert out.feats.dtype == ftype and out.coords is sparse.coords
            assert out.layout == sparse.layout and out.shape == (2, co)
            delta = out.feats.cpu().double() - ref
            rel = float(delta.norm() / ref.norm().clamp_min(1e-15))
            limit = 2e-5 if ftype == torch.float32 else (0.004 if ftype == torch.bfloat16 else 0.003)
            record(dict(model=name, layer=key, input=ci, output=co, taps=kernel**3,
                        storage=str(ftype), autocast=str(amp), rel_l2=rel, limit=limit, passed=rel < limit))
        layer.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("lato2", "triflow"))
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    torch.set_num_threads(2)
    if args.device == "cpu":
        explicit_cpu()
        backend = "wheel explicit GEMM with torch neighbour builder on CPU"
    else:
        assert torch.version.hip and "gfx1201" in torch.cuda.get_device_properties(0).gcnArchName
        backend = torch.cuda.get_device_name(0)
    rows = []

    def record(row):
        rows.append(row)
        out.write_text(json.dumps({"backend": backend, "torch": torch.__version__, "layers": rows}, indent=2) + "\n")
        if not row["passed"]:
            print("Above tolerance", row, flush=True)

    check(args.tool, args.device, record)
    print(args.tool, len(rows), "layer/dtype checks, max rel L2", max(r["rel_l2"] for r in rows))
    if not all(r["passed"] for r in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
