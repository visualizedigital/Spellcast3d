#!/usr/bin/env bash
# Run ONE job per flock acquisition. Each attempt has a new output folder; successful attempts get a stable link.
set -euo pipefail
tools=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$tools/../.." && pwd)
cd -- "$root"
jobs="$root/projects/gpu-jobs/hi3d-attention"
assets="$root/projects/rocm-test"
py="$root/code/venvs/pixal3d/bin/python"
hub="$root/code/venvs/hub/bin/python"
mkdir -p -- "$jobs"
case ${1-} in
    drone-before|barn-before|drone-after|barn-after|sdpa|int8|parity) job=$1 ;;
    *) echo 'usage: attn_hi3d_job.sh drone-before|barn-before|sdpa|int8|drone-after|barn-after|parity' >&2; exit 2 ;;
esac
run=$(mktemp -d "$jobs/$job-XXXXXX")
echo "$run"
exec >"$run/job.log" 2>&1

for repo in "$root" "$root/code/hi3d" "$root/code/pixal3d"; do
    git -C "$repo" rev-parse HEAD
done
sha256sum code/spellcast/launchers/pixal3d_{server,glb}.py code/pixal3d/pixal3d/staged/hi3d.py \
    code/hi3d/sparc3d/nn/sparse/attention/{backend,int8_attention}.py "$tools"/attn_hi3d_{job.sh,bench.py} \
    > "$run/sources.sha256"

case $job in
    *-before|*-after)
        prop=${job%-*}
        if [[ $prop == drone ]]; then image="$assets/heavy-hi3d-int8/reference.png"
        else image="$root/rocm-tests/refs/barn.png"; fi
        export PIXAL3D_HI3D_ATTN_TRACE=1
        if [[ $job == *-before ]]; then
            export PIXAL3D_HI3D_INT8_ATTN=off
        else
            unset PIXAL3D_HI3D_INT8_ATTN
        fi
        echo "PIXAL3D_HI3D_INT8_ATTN=${PIXAL3D_HI3D_INT8_ATTN-<default>}"
        # The launcher accepts an output inside projects and requires its own three-level temporary work path.
        name="attn-${run##*/}"
        port=$("$hub" - <<'PY'
import socket
with socket.socket() as s:
    try:
        s.bind(("127.0.0.1", 7941))
    except OSError:
        s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)
        "$hub" "$tools/run_pixal3d_batch.py" "$image" "$name" hi3d 1536 "$port" --attempt-dir "$run" >"$run/batch.log" 2>&1
        # Record this attempt's result before running the attention checks.
        "$hub" - "$run" "$name" <<'PY'
import json, sys
from pathlib import Path
run, name = Path(sys.argv[1]), sys.argv[2]
status = next(json.loads(l) for l in run.joinpath("batch.log").read_text().splitlines() if l.startswith('{"batch_id"'))
item = status["items"][name]
if item["state"] != "done" or not run.joinpath("mesh/mesh.glb").stat().st_size:
    raise RuntimeError(item)
PY
        grep -E '^\[HI3D\] (attention pass|sampling pass|pass [123]:)' "$run/launcher.log"
        grep -E '^\[HI3D\] sampling pass 3: ' "$run/launcher.log" > /dev/null
        if [[ $job == *-after ]]; then
            grep -E '^\[HI3D\] .*self- and cross-attention run int8 .*PIXAL3D_HI3D_INT8_ATTN' "$run/launcher.log"
            if grep -F 'the int8 attention failed and is off' "$run/launcher.log"; then exit 1; fi
        fi
        ;;
    sdpa|int8)
        "$py" -u "$tools/attn_hi3d_bench.py" --suite "$job" --drone-log "$jobs/drone-before/launcher.log" \
            --barn-log "$jobs/barn-before/launcher.log" >"$run/results.jsonl"
        ;;
    parity)
        # parity_compare expects asymmetric input trees, and its native render labels assume AMD vs NVIDIA.
        mkdir -p "$run/after" "$run/earlier" "$run/fresh"
        for prop in drone barn; do
            archive=$prop
            if [[ $prop == drone ]]; then archive=heavy; fi
            ln -s "$jobs/$prop-after" "$run/after/$prop"
            ln -s "$assets/$archive-hi3d-int8/mesh" "$run/earlier/$prop"
            ln -s "$jobs/$prop-before/mesh" "$run/fresh/$prop"
        done
        for control in earlier fresh; do
            mkdir "$run/against-$control"
            systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
                env PYTHONPATH="$root/projects/gpu-jobs/fix-ui-evidence/cpu-deps${PYTHONPATH:+:$PYTHONPATH}" \
                "$py" "$tools/parity_compare.py" "$run/after" "$run/$control" "$run/against-$control" drone barn
        done
        # Keep the stock metrics and relabel its two AMD rows for the reader.
        "$py" - "$run" <<'PY'
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
run = Path(sys.argv[1])
for control in ("earlier", "fresh"):
    out = run / f"against-{control}"
    path = out / "parity.json"
    stats = json.loads(path.read_text())
    for prop, data in stats.items():
        data["after"] = data.pop("amd")
        data[control] = data.pop("nvidia")
        img_path = out / f"{prop}.jpg"
        with Image.open(img_path) as img:
            draw = ImageDraw.Draw(img)
            for y, label in ((8, "AMD after"), (img.height // 2 + 8, f"AMD {control} baseline")):
                draw.rectangle((4, y - 4, 158, y + 16), fill="white")
                draw.text((10, y), label, fill="black")
            img.save(img_path, quality=94)
    path.write_text(json.dumps(stats, indent=2) + "\n")
PY
        ;;
esac
ln -sfnT -- "$run" "$jobs/$job"
