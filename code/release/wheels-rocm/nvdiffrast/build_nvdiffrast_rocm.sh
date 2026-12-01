#!/bin/bash
# nvdiffrast 0.4.0+spellcast3d.1.rocm as a ROCm/HIP Linux wheel (cp311, x86_64) for AMD gfx1201 (RX 9070 XT) under
# WSL2, for torch 2.11.0+rocm7.13: Spellcast's pinned source (the same REPO / REV / sparse checkout as
# ../../wheels/nvdiffrast/build_nvdiffrast_linux.sh) plus nvdiffrast-rocm.patch beside this script.
#
#   PYTHON=code/venvs/pixal3d/bin/python bash build_nvdiffrast_rocm.sh <output folder> [work folder]
#
# The patch is the ROCm port of Cardboard-box-a/nvdiffrast-hip @ d298923 (same NVlabs v0.4.0 base) merged onto
# Spellcast's tree, minus that fork's hipify outputs and .prehip backups, its debug prints ("[nvdiffrast] Launching
# ...", "[sortShared] ...") and the hipDeviceSynchronize() after every raster stage, and its unused
# CoarseRasterSimple.inl. It adds csrc/common/hipraster/ (a wave32 copy of cudaraster: PTX asm replaced by plain
# code, __syncwarp -> wave barrier, coarse-raster bin sort skipped), HIP shims in common.h / framework.h /
# torch_common.inl, a ROCm branch in setup.py (-O3, -g0), and the local version. One fix of our own: antialias.cu's
# two persistent-thread loops no longer return / continue per thread back to their __syncthreads() (the Cardboard
# build hangs in antialias backward on gfx1201 from about 128-512 px). The CUDA build is not kept working by it.
#
# Needs the venv's ROCm SDK (rocm[libraries,devel], gives hipcc: `rocm-sdk path --root`), git, gcc/g++, and
# setuptools, wheel and ninja in the venv. MAX_JOBS (default 3) compiles at a time; ARCH (default gfx1201).
set -euo pipefail

REPO=https://github.com/IgorAherne/nvdiffrast.git       # branch updates-1
REV=933724c7d81c58f0231cb5d5e8bc70024ac01b29
EXPORT="/csrc/ /nvdiffrast/ /setup.py /pyproject.toml /LICENSE.txt /README.md /MANIFEST.in"
VERSION=0.4.0+spellcast3d.1.rocm
WHEEL=nvdiffrast-$VERSION-cp311-cp311-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=$HERE/nvdiffrast-rocm.patch

OUT=$(mkdir -p "${1:?usage: $0 <output folder> [work folder]}" && cd "$1" && pwd)
PYTHON=${PYTHON:-python}
WORK=${2:-${WORK:-$PWD/nvdiffrast-rocm-build}}
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd)
"$PYTHON" -c "import sys, torch; sys.exit(not (torch.version.hip and sys.version_info[:2] == (3, 11)))" ||
    { echo "$PYTHON is not a Python 3.11 with a ROCm torch" >&2; exit 1; }

ROCM_ROOT=$("$PYTHON" -m rocm_sdk path --root 2>/dev/null || "$(dirname "$PYTHON")/rocm-sdk" path --root)
[ -x "$ROCM_ROOT/bin/hipcc" ] || { echo "no hipcc under $ROCM_ROOT" >&2; exit 1; }
export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT HIP_PATH=$ROCM_ROOT PATH="$ROCM_ROOT/bin:$PATH"
export PYTORCH_ROCM_ARCH=${ARCH:-gfx1201} MAX_JOBS=${MAX_JOBS:-3} FORCE_CUDA=1
# as the CUDA script: the host compiler and flags named here, no -march (host code for any x86-64 CPU)
export CC=gcc CXX=g++ CFLAGS="-pthread -O3 -DNDEBUG -fwrapv"
export LDSHARED="gcc -pthread -shared" LDCXXSHARED="g++ -pthread -shared"
unset CXXFLAGS CPPFLAGS LDFLAGS

if [ ! -d "$WORK/src/.git" ]; then
    git clone -q --filter=blob:none --no-checkout "$REPO" "$WORK/src"
    # shellcheck disable=SC2086
    git -C "$WORK/src" sparse-checkout set --no-cone $EXPORT
fi
git -C "$WORK/src" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$WORK/src" fetch -q --filter=blob:none origin "$REV"
git -C "$WORK/src" checkout -q -f "$REV"
git -C "$WORK/src" clean -q -fdx                         # hipify outputs and build/ of an earlier run
rm -rf "$WORK/wheel"
git -C "$WORK/src" apply -p1 "$PATCH"
grep -q "^version = \"$VERSION\"\$" "$WORK/src/pyproject.toml" || { echo "pyproject.toml has no $VERSION" >&2; exit 1; }

echo "building $WHEEL for $PYTORCH_ROCM_ARCH (log: $WORK/build.log)"
(cd "$WORK/src" && "$PYTHON" -m pip wheel . --no-deps --no-build-isolation --disable-pip-version-check -v \
    -w "$WORK/wheel") > "$WORK/build.log" 2>&1 || { tail -n 40 "$WORK/build.log"; exit 1; }
[ -f "$WORK/wheel/$WHEEL" ] || { echo "expected $WHEEL, got: $(ls "$WORK/wheel")" >&2; exit 1; }
if grep -E -q -e ' -m(arch|tune|avx|fma|bmi)' "$WORK/build.log"; then
    echo "a compile command names a host CPU flag (see $WORK/build.log)" >&2; exit 1
fi

# what was built: the licence, and the GPU code objects in the extension
rm -rf "$WORK/check" && "$PYTHON" -m zipfile -e "$WORK/wheel/$WHEEL" "$WORK/check"
find "$WORK/check" -path '*.dist-info/*' -name LICENSE.txt | grep -q . || { echo "$WHEEL has no LICENSE.txt" >&2; exit 1; }
find "$WORK/check" -name '*.so' | sort | while read -r so; do
    archs=$(grep -ao 'amdgcn-amd-amdhsa--gfx[0-9a-z]*' "$so" | sed 's/.*--//' | sort -u | tr '\n' ' ')
    [ -n "$archs" ] || { echo "${so#"$WORK/check/"} has no AMD GPU code object" >&2; exit 1; }
    echo "${so#"$WORK/check/"}: $archs($(du -k "$so" | cut -f1) KB)"
done
mv "$WORK/wheel/$WHEEL" "$OUT/"
echo "$OUT/$WHEEL  sha256 $(sha256sum "$OUT/$WHEEL" | cut -d' ' -f1)  built in $SECONDS s"
