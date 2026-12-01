"""Cross-compile Hi3D's quantizer and tile sweep on the CPU; no driver, device tensors, or launches."""
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from attn_hi3d_bench import TILES, assembly, int8_attention


def compile_for_hip(kernel, types, constants, warps, stages):
    signature = dict(zip(kernel.arg_names, types, strict=True))
    aligned = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(types) if ty.startswith("*")}
    src = ASTSource(kernel, signature, constexprs=constants, attrs=aligned)
    return triton.compile(src, target=GPUTarget("hip", "gfx1201", 32),
                          options=dict(num_warps=warps, num_stages=stages))


def main():
    kernels = int8_attention._build()
    for sub_mean in (False, True):
        types = ["*fp16", "*i8", "*fp32", "*fp32", "i32", "i32", "i32", "fp32", "constexpr", "constexpr"]
        compiled = compile_for_hip(kernels["quant"], types, dict(SUB_MEAN=sub_mean, BLOCK_R=64), 4, 2)
        print(json.dumps(dict(quant_sub_mean=sub_mean, path=compiled.metadata_group["quant_kernel.amdgcn"])), flush=True)
    types = ["*i8", "*i8", "*fp32", "*fp32", "*fp16", "*fp16"] + ["i32"] * 6 + ["constexpr"] * 3
    for m, n, warps, stages in TILES:
        for mode in (True, False):
            constants = dict(PV_F16=mode, BLOCK_M=m, BLOCK_N=n)
            compiled = compile_for_hip(kernels["attn"], types, constants, warps, stages)
            metrics = assembly(Path(compiled.metadata_group["attn_kernel.amdgcn"]))
            print(json.dumps(dict(tile=[m, n, warps, stages], pv_f16=mode, **metrics)), flush=True)
            if not metrics["int8_wmma"]:
                raise ValueError("missing int8 WMMA in the attention kernel")


if __name__ == "__main__":
    main()
