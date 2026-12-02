#!/usr/bin/env bash
# Run under the GPU flock and 24 GiB host scope given in retopo.md.
set -eu -o pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
job="$repo/projects/gpu-jobs/retopo"
run=$(mktemp -d "$job/door.XXXXXXXX")
printf '%s\n' "$run" > "$job/door-latest.txt"
echo "Results $run"
penv="$job/spellcast/code/venvs/lato2"
driver="$repo/rocm-tests/tools/lato2_door.py"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$penv/flex_gemm.json" TRITON_CACHE_DIR="$penv/triton-cache"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
cd "$repo"
status=0
step() {
    local name=$1
    shift
    echo "$(date -Iseconds) starting $name"
    if "$@" > "$run/$name.log" 2>&1; then
        echo "PASS $name"
    else
        local rc=$?
        status=1
        echo "FAIL $name ($rc)"
        tail -n 15 "$run/$name.log"
    fi
}
# Reserve time for both the high-precision controls and the CPU evidence on partial runs.
SECONDS=0
step bf16 timeout -k 3s 510s "$penv/bin/python" -u "$driver" worker bf16 "$run"
step fp32 timeout -k 3s "$((1045 - SECONDS))s" "$penv/bin/python" -u "$driver" worker fp32 "$run"
step analysis systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    -p RuntimeMaxSec=140s timeout -k 2s "$((1185 - SECONDS))s" \
    "$penv/bin/python" -u "$driver" report "$run"
echo "Results $run/comparison.json and $run/comparison.png"
exit "$status"
