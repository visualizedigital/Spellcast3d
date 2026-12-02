#!/bin/bash
# Run under the shared GPU lock. A failed prop stops the sweep immediately.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p projects/rocm-test
run=$(mktemp -d "$PWD/projects/rocm-test/amd-runs-XXXXXX")
echo "Attempt logs and GLBs: $run"
for prop in barn bunker silos; do
    for geometry in pixal3d hi3d; do
        suffix=$geometry
        if [[ $geometry == pixal3d ]]; then suffix=1536; fi
        name=$prop-$suffix
        code/venvs/hub/bin/python rocm-tests/tools/run_pixal3d_batch.py "rocm-tests/refs/$prop.png" \
            "$name" "$geometry" 1536 --attempt-dir "$run/$name" >"$run/$name.log" 2>&1
        tail -1 "$run/$name.log"
    done
done
