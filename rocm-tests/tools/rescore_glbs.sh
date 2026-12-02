#!/bin/bash
# Execute inside the 8 GiB CPU-only systemd scope documented in fix-ui-evidence.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
job=$PWD/projects/gpu-jobs/fix-ui-evidence
mkdir -p "$job"
out=$(mktemp -d "$job/rescore-XXXXXX")
export PYTHONPATH="$job/cpu-deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
code/venvs/pixal3d/bin/python rocm-tests/tools/parity_compare.py projects/rocm-test rocm-tests/nvidia \
    "$out" --metrics-only barn-frag=barn-1536 silos-frag=silos-1536 \
    barn-1536 bunker-1536 heavy-1536 silos-1536 barn-hi3d bunker-hi3d heavy-hi3d silos-hi3d heavy-hi3d-warm \
    barn-hi3d-int8=barn-hi3d heavy-hi3d-fused=heavy-hi3d heavy-hi3d-int8=heavy-hi3d \
    heavy-hi3d-prof=heavy-hi3d heavy-hi3d-prof2=heavy-hi3d \
    attn-barn-after-KvAtN2=barn-hi3d attn-barn-before-oWGlK3=barn-hi3d \
    attn-drone-after-16P6tY=heavy-hi3d attn-drone-before-HD1xMK=heavy-hi3d > "$out/metrics.log" 2>&1
echo "$out/parity.json"
