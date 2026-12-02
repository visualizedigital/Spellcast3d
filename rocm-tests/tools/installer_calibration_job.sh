#!/usr/bin/env bash
# Run under the shared GPU lock. All caches and records belong to this attempt.
set -euo pipefail
tools=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -- "$tools/../.." && pwd -P)
jobs="$repo/projects/gpu-jobs/fix-installer"
mkdir -p "$jobs"
attempt=$(mktemp -d "$jobs/round2.XXXXXXXX")
echo "$attempt"
exec > >(tee "$attempt/host.log") 2>&1
frozen="$repo/projects/gpu-jobs/fix-hi3d/frozen"
sha256sum -c "$frozen/latent.sha256"
"$repo/tools/python/bin/python3" -m venv --without-pip "$attempt/venv"
export PYTHONPATH="$repo/code:$repo/code/pixal3d:$repo/code/hi3d:$repo/code/venvs/pixal3d/lib/python3.11/site-packages"
export SPELLCAST_HI3D_CODE="$repo/code/hi3d" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 FLEX_GEMM_AUTOTUNE_CACHE_PATH="$attempt/autotune_cache.json"
export PIXAL3D_CALIBRATION_FILE="$attempt/calibration.json" TRITON_CACHE_DIR="$attempt/venv/triton-cache"
export TORCH_HOME="$attempt/torch" HF_HOME="$attempt/hf" XDG_CACHE_HOME="$attempt/xdg-cache"
export ATTN_BACKEND=sdpa PIXAL3D_SAGE=off PIXAL3D_HI3D_INT8_ATTN=auto PIXAL3D_INT8=on
export PIXAL3D_HI3D_INT8=off PIXAL3D_FUSED=rounded
unset SPARC3D_SPARSE_BACKEND
cd "$attempt"
for phase in cold warm replay; do
    "$attempt/venv/bin/python" -u "$tools/installer_calibration_probe.py" "$phase" "$frozen/bunker-p3.pt" \
        > "$phase.log" 2>&1 || { tail -n 30 "$phase.log"; exit 1; }
    tail -n 1 "$phase.log"
done
