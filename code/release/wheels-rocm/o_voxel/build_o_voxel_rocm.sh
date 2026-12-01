#!/bin/bash
# o_voxel 0.0.1+rocm as a Linux wheel (cp311, x86_64) for ROCm torch (2.11.0+rocm7.13, TheRock nightlies), HIP code
# for gfx1201 (RX 9070 XT) by default. Same source as ../../wheels/o_voxel/build_o_voxel_linux.sh: the folder o-voxel
# of Igor's TRELLIS.2 fork at the same REV, eigen its submodule, plus o_voxel-rocm.patch beside this script.
#
#   PYTHON=code/venvs/pixal3d/bin/python bash build_o_voxel_rocm.sh <output folder> [work folder, default ./o_voxel-build]
#
# The patch only touches the build: setup.py skips the nvcc-only flags and the -gencode list when torch is a ROCm build
# (torch hipifies the .cu sources and passes --offload-arch for each PYTORCH_ROCM_ARCH entry), and pyproject.toml gets
# the local version tag +rocm. The C++/CUDA sources and all Python code stay as Spellcast ships them: the fork already
# has the one source fix ROCm's clang needs (no `1e-6d` / `0.0d` literals in flexible_dual_grid.cpp), which is the only
# source change in the Cardboard-box-a/o-voxel port (c4c8505) against upstream microsoft/TRELLIS.2 de38fdd.
#
# ROCm comes from the venv's rocm-sdk pip packages (rocm-sdk path --root); no /opt/rocm needed.
# PYTORCH_ROCM_ARCH (default gfx1201) picks the GPU targets; MAX_JOBS (default 3) the compiles at a time.
set -euo pipefail

REPO=https://github.com/IgorAherne/TRELLIS.2-stableprojectorz.git
REV=ac2616fe85d2fe93abf51dfb1e1283a20be92b96
FOLDER=o-voxel
WHEEL=o_voxel-0.0.1+rocm-cp311-cp311-linux_x86_64.whl
PATCH=$(cd "$(dirname "$0")" && pwd)/o_voxel-rocm.patch

OUT=$(mkdir -p "${1:?usage: $0 <output folder> [work folder]}" && cd "$1" && pwd)
PYTHON=${PYTHON:-python}
WORK=${2:-${WORK:-$PWD/o_voxel-build}}
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd)
"$PYTHON" -c "import sys, torch; sys.exit(not torch.version.hip)" || { echo "$PYTHON has no ROCm torch" >&2; exit 1; }

ROCM_ROOT=$("$PYTHON" -m rocm_sdk path --root)
export ROCM_HOME="$ROCM_ROOT" ROCM_PATH="$ROCM_ROOT" HIP_PATH="$ROCM_ROOT" PATH="$ROCM_ROOT/bin:$PATH"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1201}" MAX_JOBS="${MAX_JOBS:-3}"
export CC=gcc CXX=g++
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS TORCH_CUDA_ARCH_LIST

if [ ! -d "$WORK/src/.git" ]; then      # one folder of a big tree: no file contents but that folder's
    git clone -q --filter=blob:none --no-checkout "$REPO" "$WORK/src"
    git -C "$WORK/src" sparse-checkout set "$FOLDER"
fi
git -C "$WORK/src" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$WORK/src" fetch -q --filter=blob:none origin "$REV"
git -C "$WORK/src" checkout -q -f "$REV"
git -C "$WORK/src" clean -q -fdx -- "$FOLDER"     # hipify writes .hip files beside the .cu sources
git -C "$WORK/src" submodule update -q --init --recursive
git -C "$WORK/src" apply "$PATCH"
SRC="$WORK/src/$FOLDER"
rm -rf "$WORK/wheel"

echo "building $WHEEL for $PYTORCH_ROCM_ARCH (log: $WORK/build.log)"
(cd "$SRC" && "$PYTHON" -m pip wheel . --no-deps --no-build-isolation --disable-pip-version-check -v \
    -w "$WORK/wheel") > "$WORK/build.log" 2>&1 || { tail -n 40 "$WORK/build.log"; exit 1; }
[ -f "$WORK/wheel/$WHEEL" ] || { echo "expected $WHEEL, got: $(ls "$WORK/wheel")" >&2; exit 1; }

# what was built: the GPU code objects in the extension
rm -rf "$WORK/check" && "$PYTHON" -m zipfile -e "$WORK/wheel/$WHEEL" "$WORK/check"
find "$WORK/check" -name '*.so' | sort | while read -r so; do
    echo "${so#"$WORK/check/"}: $( (strings "$so" | grep -o 'amdgcn-amd-amdhsa--gfx[0-9a-z]*' || true) | sort -u | tr '\n' ' ')"
done
mv "$WORK/wheel/$WHEEL" "$OUT/"
echo "$OUT/$WHEEL  sha256 $(sha256sum "$OUT/$WHEEL" | cut -d' ' -f1)  built in $SECONDS s"
