#!/usr/bin/env bash
# Run one mode per acquisition of the project GPU lock. Keep each attempt's artifacts.
set -euo pipefail
tools=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$tools/../.." && pwd)
jobs="$root/projects/gpu-jobs/fix-hi3d"
gpu="$root/code/venvs/pixal3d/bin/python"
hub="$root/code/venvs/hub/bin/python"
case ${1:-} in capture|replay|drone|verify|bisect|cache-replay|cuda-flex) mode=$1 ;; *) exit 2 ;; esac
mkdir -p "$jobs"
run=$(mktemp -d "$jobs/$mode.XXXXXX")
echo "$run"
exec >"$run/job.log" 2>&1
cd "$root"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 GRADIO_ANALYTICS_ENABLED=False
export PIXAL3D_HI3D_ATTN_TRACE=1 PYTHONUNBUFFERED=1
unset SPARC3D_SPARSE_BACKEND PIXAL3D_HI3D_INT8_ATTN SPELLCAST_HI3D_CODE PYTHONPATH
sha256sum code/hi3d/sparc3d/{models/autoencoders/streamed,ops/sparse_backend,ops/triton/row_product,nn/fused,nn/sparse/attention/backend}.py \
    >"$run/hi3d.sha256"
case "$mode" in
    cuda-flex)
        export SPARC3D_SPARSE_BACKEND=flex_gemm PYTHONPATH="$root/code/hi3d:$root/code/hi3d/tests"
        "$gpu" - <<'PY'
import torch
from unittest.mock import patch
from test_review_regressions import cancellation_fixture, sparse, streamed

assert torch.version.cuda and not torch.version.hip and sparse.backend() == "flex_gemm"
with torch.no_grad(), patch.object(sparse, "_SPCONV_INT32_BYTE_LIMIT", 72):
    coords, feats, conv = cancellation_fixture()
    field = streamed.sparse_conv(conv.cuda(), feats.cuda(), coords.cuda(), 6, large=False).cpu()
    expected = feats.new_tensor([2**26, 1, 1] * 5 + [2**26, 0, 0])
    assert torch.equal(field.flatten(), expected)
    print(torch.cuda.get_device_name(), "18/18 CUDA flex rows match 03695b6")
with torch.no_grad(), patch.object(sparse, "_SPCONV_INT32_BYTE_LIMIT", 18 * 32 * 4):
    small = sparse.Conv3d(32, 32, 3, bias=False).cuda()
    small.weight.zero_()
    small.weight[:, 1, 1, 1, :].copy_(torch.eye(32, device="cuda"))
    rows = torch.arange(12 * 32, device="cuda", dtype=torch.float32).reshape(12, 32)
    with patch.object(small, "_flex", wraps=small._flex) as called:
        out = streamed.sparse_conv(small, rows, coords[:12].cuda(), 6, large=True)
        called.assert_called_once()
    assert torch.equal(out, rows)
    print("The 12-row slab used the CUDA flex kernel and returned the identity field")
PY
        ;;
    cache-replay)
        sha256sum -c "$jobs/frozen/latent.sha256"
        "$gpu" "$tools/hi3d_row_cache.py" "$run" "${@:2}"
        ;;
    verify)
        product_status=0
        replay_status=0
        drone_status=0
        TRITON_CACHE_DIR="$root/code/venvs/pixal3d/triton-cache" \
            "$gpu" "$tools/hi3d_bisect.py" products "$jobs/bisect.dpvvRj" --output "$run/products.json" \
            >"$run/products.log" 2>&1 || product_status=$?
        "$tools/hi3d_fix_job.sh" replay >"$run/replay.path" || replay_status=$?
        "$tools/hi3d_fix_job.sh" drone >"$run/drone.path" || drone_status=$?
        printf '{"products":%d,"replay":%d,"drone":%d}\n' "$product_status" "$replay_status" "$drone_status" >"$run/status.json"
        cat "$run"/{replay.path,drone.path,status.json}
        (( product_status == 0 && replay_status == 0 && drone_status == 0 ))
        ;;
    capture)
        "$hub" "$tools/hi3d_capture_hub.py" "$run"
        export SPELLCAST_HI3D_CODE="$run/spellcast/code/hi3d"
        # Keep the frozen latent available for replay even if a later texture or export stage fails.
        status=0
        "$hub" "$run/hub_flow.py" || status=$?
        test -s "$run/bunker-p3.pt"
        sha256sum "$run/bunker-p3.pt" >"$run/latent.sha256"
        ln -sfnT "$run" "$jobs/frozen"
        logs="$run/spellcast/code/logs"
        grep -rhF --include='*.log' '[hi3d capture] flex_gemm returned' "$logs"
        grep -rhE --include='*.log' '\[hi3d capture\] sdpa_(windows|spans) returned' "$logs"
        exit "$status"
        ;;
    replay|bisect)
        frozen=$(readlink -e "$jobs/frozen")
        sha256sum -c "$frozen/latent.sha256"
        cd "$root/code/pixal3d"
        export TRITON_CACHE_DIR="$root/code/venvs/pixal3d/triton-cache"
        export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$root/code/pixal3d/autotune_cache.json"
        if [[ $mode == bisect ]]; then
            for budget in 12288 8192; do
                "$gpu" "$tools/hi3d_bisect.py" prefix "$run" "$budget"
            done
            "$gpu" "$tools/hi3d_bisect.py" diagnose "$run"
            exit 0
        fi
        for budget in 12288 8192; do
            "$gpu" "$tools/hi3d_field_replay.py" decode "$frozen/bunker-p3.pt" "$budget" "$run/$budget"
        done
        timing_args=()
        if [[ -f "$jobs/replay.dMpHLo/8192/decode.json" && -f "$jobs/replay.dMpHLo/12288/decode.json" ]]; then
            timing_args=(--timing-baseline "$jobs/replay.dMpHLo")
        fi
        if ! "$gpu" "$tools/hi3d_field_replay.py" compare "$run/12288" "$run/8192" "$run/comparison.json" "${timing_args[@]}"; then
            test -s "$run/comparison.json"
            # Separate repeatability at a fixed partition from variation across budgets.
            "$gpu" "$tools/hi3d_field_replay.py" decode "$frozen/bunker-p3.pt" 8192 "$run/8192-repeat"
            "$gpu" "$tools/hi3d_field_replay.py" compare "$run/8192" "$run/8192-repeat" \
                "$run/repeat-comparison.json" --same-budget-control
            exit 1
        fi
        ;;
    drone)
        props="$root/projects/rocm-test"
        name="fix-hi3d-drone"
        port=$("$hub" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
        "$hub" "$tools/run_pixal3d_batch.py" "$props/heavy-hi3d-int8/reference.png" \
            "$name" hi3d 1536 "$port" --attempt-dir "$run" >"$run/batch.log" 2>&1
        grep -F '[SPARC3D] sparse convolutions: flex_gemm' "$run/launcher.log"
        grep -E 'self- and cross-attention run int8' "$run/launcher.log"
        grep -E '\[HI3D\] pass 3: .* points decoded' "$run/launcher.log"
        if grep -E 'the int8 attention failed and is off|the fused kernels are off' "$run/launcher.log"; then exit 1; fi
        test -s "$run/mesh/mesh.glb"
        systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
            "$gpu" "$tools/frag_replay.py" stats "$run/mesh/mesh.glb" --out "$run/components.json"
        "$hub" - "$run" "$jobs/../hi3d-attention/drone-after" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

def timings(folder):
    text = (folder / "batch.log").read_text()
    status = next(json.loads(line) for line in text.splitlines() if line.startswith('{"batch_id"'))
    item, = status["items"].values()
    assert status["state"] == item["state"] == "done" and not item.get("error"), status
    return dict(item_s=item["result"]["seconds"], launcher_s=status["seconds"])

run, baseline = map(Path, sys.argv[1:])
assert (run / "reference.png").read_bytes() == (baseline / "reference.png").read_bytes()
mesh, = json.loads((run / "components.json").read_text()).values()
result = dict(after=timings(run), before=timings(baseline), welded_components=mesh["pieces"], faces=mesh["faces"],
              source_sha256=hashlib.sha256((run / "reference.png").read_bytes()).hexdigest())
(run / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
assert mesh["pieces"] == 1 and mesh["faces"] > 0
PY
        ;;
esac
