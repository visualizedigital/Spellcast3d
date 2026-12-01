#!/bin/bash
# The same buildings on the AMD card, one at a time.
cd /home/ryan/spellcast3d-rocm
for o in barn bunker silos; do for g in pixal3d hi3d; do n=$o-$([ $g = pixal3d ] && echo 1536 || echo hi3d)
  echo "=== $n $(date +%T) free $(free -g | awk 'NR==2{print $7}')G"
  code/venvs/hub/bin/python rocm-tests/tools/run_pixal3d_batch.py rocm-tests/refs/$o.png $n $g 1536 > rocm-tests/amd-$n.out 2>&1; tail -n 1 rocm-tests/amd-$n.out
  grep -E 'HI3D\] pass|the mesh' projects/rocm-test/$n/launcher.log; done; done
echo "AMD RUNS DONE $(date +%T)"
