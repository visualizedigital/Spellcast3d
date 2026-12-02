#!/usr/bin/env bash
# Host entry points. Use the shared flock for GPU jobs. See reports/fragments.md.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
job=$root/projects/gpu-jobs/fragments
py=$root/code/venvs/pixal3d/bin/python
tool=$root/rocm-tests/tools/frag_replay.py
phase=${1:?expected capture, replay, predicate, measure or origin}
prop=${2:-barn}
case "$prop" in barn|silos) ;; *) echo "expected barn or silos" >&2; exit 2 ;; esac
mkdir -p "$job"
limited=(systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0)
if [[ $phase == capture ]]; then
    run=$(mktemp -d "$job/$prop.XXXXXX")
    export PIXAL3D_FRAGMENT_DUMP="$run/launcher"
    made="$run/prop"
    echo "Capture log: $run/batch.log"
    git rev-parse HEAD > "$run/head"
    git -C code/pixal3d rev-parse HEAD > "$run/pixal3d-head"
    code/venvs/hub/bin/python rocm-tests/tools/run_pixal3d_batch.py "rocm-tests/refs/$prop.png" \
        "$prop-frag" pixal3d 1536 7951 --attempt-dir "$made" > "$run/batch.log" 2>&1 || {
        if [[ -f $made/launcher.log ]]; then cp "$made/launcher.log" "$run/"; fi
        exit 1
    }
    cp "$made/launcher.log" "$run/"
    grep -Eq 'Batch .* done: 1 of 1 props made' "$run/launcher.log"
    test -s "$made/mesh/mesh.glb"
    mkdir -p "$run/amd/$prop-1536/mesh"
    cp --reflink=auto "$made/mesh/mesh.glb" "$run/amd/$prop-1536/mesh/"
    if grep -Fq '[spellcast] Fragment dump failed' "$run/launcher.log"; then
        echo "Incomplete capture, see $run/launcher.log" >&2
        exit 1
    fi
    # A retry may have left an incomplete first dump. Only a completed geometry has 07-pre-uv.
    captures=("$run"/launcher/geometry-*/07-pre-uv.npz)
    if [[ ${#captures[@]} != 1 || ! -f ${captures[0]} ]]; then
        echo "Expected one completed launcher geometry, inspect $run" >&2
        exit 1
    fi
    dirname "${captures[0]}" > "$run/capture.path"
    printf '%s\n' "$run" > "$run/latest.tmp"
    mv "$run/latest.tmp" "$job/$prop.latest"
    echo "$run"
    exit
fi

if [[ $phase == origin ]]; then
    # A single capture covers every stage. Only replay a joined cut that actually ran.
    systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
        "$root/rocm-tests/tools/frag_job.sh" capture "$prop"
fi
run=$(cat "$job/$prop.latest")
dump=$(cat "$run/capture.path")
if [[ $phase == origin ]]; then
    trial="$run/origin"
    mkdir -p "$trial/parity"
    echo "Stage measurements: $trial"
    joined=$("$py" - "$dump/classifier.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    info = json.load(f)
if info.get("joined_error"):
    raise SystemExit(info["joined_error"])
print(info["joined"] if info["plan"] == "both" else 0)
PY
    )
    inputs=("$dump" "$run/amd/$prop-1536/mesh/mesh.glb")
    if ((joined > 0)); then
        "${limited[@]}" "$py" "$tool" replay "$dump" --fixed-remesh --joined-control keep \
            --out "$trial/control" > "$trial/control.log" 2>&1
        if grep -Fq '[spellcast] Fragment dump failed' "$trial/control.log"; then exit 1; fi
        folders=("$trial"/control/geometry-*)
        [[ ${#folders[@]} == 1 && -s ${folders[0]}/classifier.json && -s ${folders[0]}/07-pre-uv.npz ]]
        "$py" - "${folders[0]}/classifier.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    info = json.load(f)
if info.get("joined_error") or info["joined"] or info["removed"] != info["whole"]:
    raise SystemExit("control did not cleanly remove only the separate inward shells")
PY
        inputs+=("${folders[0]}/03-inner-shell.npz" "${folders[0]}/07-pre-uv.npz")
    fi
    "${limited[@]}" env PYTHONPATH="$root/projects/gpu-jobs/fix-ui-evidence/cpu-deps${PYTHONPATH:+:$PYTHONPATH}" \
        "$py" rocm-tests/tools/parity_compare.py "$run/amd" rocm-tests/nvidia \
        "$trial/parity" "$prop-1536" > "$trial/parity.log" 2>&1
    export PYTHONPATH="$job/cpu-deps${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    "${limited[@]}" "$py" "$tool" stats "${inputs[@]}" --out "$trial/pieces.json" > "$trial/pieces.log" 2>&1
    "${limited[@]}" "$py" "$tool" cpu-rays "$dump" --out "$trial/rays.json" > "$trial/rays.log" 2>&1
    exit
fi
if [[ $phase == predicate ]]; then
    # One frozen-remesh replay. The private extension is visible to this Python process only.
    probe="$job/unclamped-v1"
    test -s "$probe/build.json"
    trial=$(mktemp -d "$run/predicate.XXXXXX")
    echo "Predicate replay and measurements: $trial"
    "${limited[@]}" "$py" "$tool" replay "$dump" --out "$trial/replay" --fixed-remesh \
        --predicate-build "$probe" > "$trial/replay.log" 2>&1
    if grep -Fq '[spellcast] Fragment dump failed' "$trial/replay.log"; then exit 1; fi
    folders=("$trial"/replay/geometry-*)
    [[ ${#folders[@]} == 1 && -s ${folders[0]}/07-pre-uv.npz ]]
    folder=${folders[0]}
    export PYTHONPATH="$job/cpu-deps${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    "${limited[@]}" "$py" "$tool" cpu-rays "$dump" --retraced "$trial/replay/source-rays" \
        --out "$trial/original-votes.json" > "$trial/original-votes.log" 2>&1
    "${limited[@]}" "$py" "$tool" cpu-rays "$folder" --out "$trial/new-votes.json" > "$trial/new-votes.log" 2>&1
    "${limited[@]}" "$py" "$tool" stats "$folder/03-inner-shell.npz" "$folder/07-pre-uv.npz" \
        --out "$trial/pieces.json" > "$trial/pieces.log" 2>&1
    printf '%s\n' "$trial" > "$trial/latest.tmp"
    mv "$trial/latest.tmp" "$run/predicate.path"
    exit
fi
if [[ $phase == replay ]]; then
    series=$(mktemp -d "$run/replays.XXXXXX")
    status=0
    echo "Replay and parity logs: $series"
    for mode in decoded-a decoded-b fixed-a fixed-b control; do
        options=()
        case "$mode" in
            fixed-*) options+=(--fixed-remesh) ;;
            control)
                # Change just the cavity vote in a standalone replay. Exercise the opposite of the
                # actual joined-shell decision (the global 80% safety cap still applies).
                if ! vote=$("$py" -c 'import json, sys; d=json.load(open(sys.argv[1])); print("keep" if d["removed"] > d["whole"] else "drop")' "$dump/classifier.json"); then
                    echo "Missing classifier decision for the control" >&2
                    status=1
                    continue
                fi
                options+=(--fixed-remesh --joined-control "$vote") ;;
        esac
        "${limited[@]}" "$py" "$tool" replay "$dump" --out "$series/$mode" "${options[@]}" \
            > "$series/$mode.log" 2>&1 || { echo "$mode failed (see $series/$mode.log)" >&2; status=1; }
        if grep -Fq '[spellcast] Fragment dump failed' "$series/$mode.log"; then
            echo "Incomplete $mode capture, see $series/$mode.log" >&2
            status=1
        fi
    done
    mkdir -p "$series/parity"
    "${limited[@]}" env PYTHONPATH="$root/projects/gpu-jobs/fix-ui-evidence/cpu-deps${PYTHONPATH:+:$PYTHONPATH}" \
        "$py" rocm-tests/tools/parity_compare.py "$run/amd" rocm-tests/nvidia \
        "$series/parity" "$prop-1536" > "$series/parity.log" 2>&1 || { echo "Parity failed" >&2; status=1; }
    printf '%s\n' "$series" > "$series/latest.tmp"
    mv "$series/latest.tmp" "$run/replays.path"
    exit "$status"
fi

if [[ $phase == measure ]]; then
    # CPU only. Keep analyses sequential and cap each child, including the component graph construction.
    series=$(cat "$run/replays.path")
    mkdir -p "$series/measure"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    export PYTHONPATH="$job/cpu-deps${PYTHONPATH:+:$PYTHONPATH}"
    status=0
    for folder in "$dump" "$series"/*/geometry-*; do
        [[ -f $folder/07-pre-uv.npz ]] || continue
        name=$(basename "$(dirname "$folder")")
        "${limited[@]}" "$py" "$tool" stats "$folder" --out "$series/measure/$name.json" \
            > "$series/measure/$name.log" 2>&1 || { echo "$name stats failed" >&2; status=1; }
        if [[ $name != control ]]; then
            "${limited[@]}" "$py" "$tool" cpu-rays "$folder" --out "$series/measure/$name-rays.json" \
                > "$series/measure/$name-rays.log" 2>&1 || { echo "$name rays failed" >&2; status=1; }
        fi
    done
    "${limited[@]}" "$py" "$tool" stats "$run/amd/$prop-1536/mesh/mesh.glb" \
        projects/rocm-test/{barn,silos,bunker}-1536/mesh/mesh.glb rocm-tests/nvidia/{barn,silos,bunker}-1536/mesh.glb \
        --out "$series/measure/glbs.json" > "$series/measure/glbs.log" 2>&1 || status=1
    echo "Component and ray reports: $series/measure"
    exit "$status"
fi

echo "Expected capture, replay, predicate, measure or origin" >&2
exit 2
