#!/bin/bash
# nvdiffrec_render 0.0.0+rocm as a Linux wheel (cp311, x86_64) for torch 2.11.0+rocm7.13 on gfx1201 (RX 9070 XT):
# JeffreyXiang/nvdiffrec (branch renderutils) at the same REV Spellcast ships for CUDA
# (code/release/wheels/nvdiffrec_render/build_nvdiffrec_render_linux.sh), plus nvdiffrec_render-rocm.patch beside
# this script. The patch is the substance of Cardboard-box-a/nvdiffrec a762ded ("Add HIP/ROCm port") minus its
# checked-in hipify output: torch's BuildExtension hipifies the .cu/.cpp sources at build time.
#
#   PYTHON=/home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python \
#       bash build_nvdiffrec_render_rocm.sh <output folder> [work folder, default ./nvdiffrec_render-build]
#
# Needs git and a venv with ROCm torch 2.11 and the `rocm[libraries,devel]` pip SDK (hipcc), setuptools, wheel and
# ninja. MAX_JOBS (default 3) is the number of compiles at a time; PYTORCH_ROCM_ARCH defaults to gfx1201.
set -euo pipefail

REPO=https://github.com/JeffreyXiang/nvdiffrec.git      # branch renderutils
REV=b296927cc7fd01c2ac1087c8065c4d7248f72da4
VERSION=0.0.0+rocm
WHEEL=nvdiffrec_render-$VERSION-cp311-cp311-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=$HERE/nvdiffrec_render-rocm.patch

OUT=$(mkdir -p "${1:?usage: $0 <output folder> [work folder]}" && cd "$1" && pwd)
PYTHON=${PYTHON:-python}
WORK=${2:-${WORK:-$PWD/nvdiffrec_render-build}}
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd)
"$PYTHON" -c "import sys, torch; sys.exit(not (torch.version.hip and torch.__version__.startswith('2.11.0+rocm')))" ||
    { echo "$PYTHON has no ROCm torch 2.11" >&2; exit 1; }

ROCM_ROOT=$("$PYTHON" -m rocm_sdk path --root 2>/dev/null || "$(dirname "$PYTHON")/rocm-sdk" path --root)
[ -x "$ROCM_ROOT/bin/hipcc" ] || { echo "no hipcc under $ROCM_ROOT" >&2; exit 1; }
export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT HIP_PATH=$ROCM_ROOT PATH="$ROCM_ROOT/bin:$PATH"
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx1201} MAX_JOBS=${MAX_JOBS:-3}
export NVDIFFREC_RENDER_VERSION=$VERSION
unset TORCH_CUDA_ARCH_LIST CUDA_HOME
# Host compiler named here, not taken from the Python's own build (the standalone CPython names clang); hipcc
# compiles the device code. No -march: the host code must run on a CPU with AVX but without AVX2.
export CC=gcc CXX=g++ CFLAGS="-pthread -O3 -DNDEBUG -fwrapv"
export LDSHARED="gcc -pthread -shared" LDCXXSHARED="g++ -pthread -shared"
unset CXXFLAGS CPPFLAGS LDFLAGS

[ -d "$WORK/src/.git" ] || git clone -q -b renderutils "$REPO" "$WORK/src"
git -C "$WORK/src" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$WORK/src" fetch -q origin "$REV"
git -C "$WORK/src" checkout -q -f "$REV"
git -C "$WORK/src" clean -q -fdx
git -C "$WORK/src" apply "$PATCH"
rm -rf "$WORK/wheel"

echo "building $WHEEL for $PYTORCH_ROCM_ARCH (log: $WORK/build.log)"
(cd "$WORK/src" && "$PYTHON" -m pip wheel . --no-deps --no-build-isolation --disable-pip-version-check -v \
    -w "$WORK/wheel") > "$WORK/build.log" 2>&1 || { tail -n 40 "$WORK/build.log"; exit 1; }
[ -f "$WORK/wheel/$WHEEL" ] || { echo "expected $WHEEL, got: $(ls "$WORK/wheel")" >&2; exit 1; }

# what was built: the GPU code objects inside the extension
rm -rf "$WORK/check" && "$PYTHON" -m zipfile -e "$WORK/wheel/$WHEEL" "$WORK/check"
find "$WORK/check" -name '*.so' | sort | while read -r so; do
    echo "${so#"$WORK/check/"}: $(grep -aoE 'amdgcn-amd-amdhsa--gfx[0-9a-z]+' "$so" | sort -u | tr '\n' ' ')"
done
mv "$WORK/wheel/$WHEEL" "$OUT/"
echo "$OUT/$WHEEL  sha256 $(sha256sum "$OUT/$WHEEL" | cut -d' ' -f1)  built in $SECONDS s"
