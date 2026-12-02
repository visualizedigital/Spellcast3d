#!/usr/bin/env bash
# Invoke under the checkout's shared flock. Host only.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
job="$root/projects/gpu-jobs/texturing"
mode=${1:?choose engines, forge, or texture}
case "$mode" in engines|forge|texture) ;; *) exit 2 ;; esac
mkdir -p "$job"
run=$(mktemp -d "$job/$mode.XXXXXX")
exec > >(tee "$run/host.log") 2>&1
printf 'Artifacts in %s\n' "$run"
pix="$root/code/venvs/pixal3d/bin/python"
hub_test="$root/rocm-tests/tools/texturing_hub.py"
gpu_test="$root/rocm-tests/tools/texturing_gpu.py"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
cd "$root"
render() {
    systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
        "$pix" "$gpu_test" render "$2" --glb "$1"
}
case "$mode" in
    engines)
        code=0
        render "$root/projects/rocm-test/bunker-1536/mesh/mesh.glb" "$run/bunker" || code=1
        for kind in upscaled detailed; do
            systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 \
                "$pix" "$gpu_test" "$kind" "$run/$kind" || code=1
        done
        exit "$code"
        ;;
    forge)
        "$root/code/venvs/forge/bin/python" - <<'PY'
import torch, gradio
from torch.nn.functional import scaled_dot_product_attention
assert torch.version.hip and "gfx1201" in torch.cuda.get_device_properties(0).gcnArchName
assert gradio.__version__ == "4.40.0"
q = torch.randn((1, 8, 128, 64), device="cuda", dtype=torch.float16)
torch.testing.assert_close(scaled_dot_product_attention(q, q, q).float(),
                           ((q.float() @ q.float().transpose(-1, -2) / 8).softmax(-1) @ q.float()),
                           atol=0.01, rtol=0.02)
print(torch.cuda.get_device_name(), torch.__version__, gradio.__version__)
PY
        systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 \
            "$pix" "$hub_test" forge --run "$run"
        grep -iE 'Using PyTorch Cross Attention' "$run/code/logs/forge.log"
        ;;
    texture)
        systemd-run --user --scope -q -p MemoryMax=25G -p MemorySwapMax=0 \
            "$pix" "$hub_test" texture --run "$run"
        grep -E 'Starting Qwen-Image.*\(ROCm[0-9]+' "$run/code/logs/qwen.log"
        for key in omnitexture glb; do
            mesh=$("$pix" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$run/result.json" "$key")
            render "$mesh" "$run/$key-render"
        done
        ;;
esac
