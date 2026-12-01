#!/bin/bash
# flex_gemm 0.0.1+rocm as a Linux wheel (cp311, x86_64) for torch 2.11.0+rocm7.13 on gfx1201 (RX 9070 XT):
# JeffreyXiang/FlexGEMM at the same REV Spellcast ships for CUDA (code/release/wheels/flex_gemm/build_flex_gemm_linux.sh),
# plus flex_gemm-rocm.patch beside this script. The wheel holds flex_gemm/kernels/triton (the Triton kernels Pixal3D's
# sparse convolution calls) and the hipified C++ extension (hash map, neighbour map, grid sample).
#
#   PYTHON=/home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python \
#       bash build_flex_gemm_rocm.sh <output folder> [work folder, default ./flex_gemm-build]
#
# The patch:
# - Triton: every tl.dot of the submanifold conv kernels uses input_precision='ieee' and config.allow_tf32 is False
#   (AMD's Triton has no tf32). This is the substance of Cardboard-box-a/FlexGEMM-rocm 2a92675, whose base is upstream
#   401bb2d; upstream's own later fix (c8939d6) sets only allow_tf32. The pinned REV predates the sparse (non-
#   submanifold) conv kernels and migemm_neighmap_pp.cu, so those parts of the Cardboard port (and upstream's
#   __syncwarp -> wave_barrier fix, 778e1db) have nothing to apply to. Its checked-in kernels/hip/ tree is hipify
#   output; torch's BuildExtension hipifies the .cu sources at build time instead.
# - setup.py: no --offload-arch=native (unusable under WSL2); torch passes one per PYTORCH_ROCM_ARCH entry. -g0 for
#   the host compile of ext.cpp (the Python's build flags carry -g: ~9 MB of debug info otherwise).
# - pyproject.toml: local version tag +rocm.
#
# Needs git and a venv with ROCm torch 2.11 and the `rocm[libraries,devel]` pip SDK (hipcc), setuptools, wheel and
# ninja. MAX_JOBS (default 3) is the number of compiles at a time; PYTORCH_ROCM_ARCH defaults to gfx1201.
set -euo pipefail

REPO=https://github.com/JeffreyXiang/FlexGEMM.git
REV=6f4147d7a22017f491167d2b6b37ce673566e8ee
VERSION=0.0.1+rocm
WHEEL=flex_gemm-$VERSION-cp311-cp311-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=$HERE/flex_gemm-rocm.patch

OUT=$(mkdir -p "${1:?usage: $0 <output folder> [work folder]}" && cd "$1" && pwd)
PYTHON=${PYTHON:-python}
WORK=${2:-${WORK:-$PWD/flex_gemm-build}}
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd)
"$PYTHON" -c "import sys, torch; sys.exit(not (torch.version.hip and torch.__version__.startswith('2.11.0+rocm')))" ||
    { echo "$PYTHON has no ROCm torch 2.11" >&2; exit 1; }

ROCM_ROOT=$("$PYTHON" -m rocm_sdk path --root 2>/dev/null || "$(dirname "$PYTHON")/rocm-sdk" path --root)
[ -x "$ROCM_ROOT/bin/hipcc" ] || { echo "no hipcc under $ROCM_ROOT" >&2; exit 1; }
export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT HIP_PATH=$ROCM_ROOT PATH="$ROCM_ROOT/bin:$PATH"
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx1201} MAX_JOBS=${MAX_JOBS:-3}
export CC=gcc CXX=g++
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS TORCH_CUDA_ARCH_LIST CUDA_HOME GPU_ARCHS

mkdir -p "$WORK/home"
[ -d "$WORK/src/.git" ] || git clone -q "$REPO" "$WORK/src"
git -C "$WORK/src" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$WORK/src" fetch -q origin "$REV"
git -C "$WORK/src" checkout -q -f "$REV"
git -C "$WORK/src" clean -q -fdx       # hipify writes kernels/hip/ beside kernels/cuda/
git -C "$WORK/src" apply "$PATCH"
rm -rf "$WORK/wheel"

echo "building $WHEEL for $PYTORCH_ROCM_ARCH (log: $WORK/build.log)"
# HOME: FlexGEMM's setup.py copies its autotune_cache.json into ~/.flex_gemm whenever it runs
(cd "$WORK/src" && HOME="$WORK/home" "$PYTHON" -m pip wheel . --no-deps --no-build-isolation \
    --disable-pip-version-check -v -w "$WORK/wheel") > "$WORK/build.log" 2>&1 || { tail -n 40 "$WORK/build.log"; exit 1; }
[ -f "$WORK/wheel/$WHEEL" ] || { echo "expected $WHEEL, got: $(ls "$WORK/wheel")" >&2; exit 1; }

# what was built: the Triton kernels, and the GPU code objects inside the extension
rm -rf "$WORK/check" && "$PYTHON" -m zipfile -e "$WORK/wheel/$WHEEL" "$WORK/check"
[ -f "$WORK/check/flex_gemm/kernels/triton/spconv/__init__.py" ] ||
    { echo "$WHEEL has no flex_gemm/kernels/triton" >&2; exit 1; }
find "$WORK/check" -name '*.so' | sort | while read -r so; do
    echo "${so#"$WORK/check/"}: $(grep -aoE 'amdgcn-amd-amdhsa--gfx[0-9a-z]+' "$so" | sort -u | tr '\n' ' ')"
done
mv "$WORK/wheel/$WHEEL" "$OUT/"
echo "$OUT/$WHEEL  sha256 $(sha256sum "$OUT/$WHEEL" | cut -d' ' -f1)  built in $SECONDS s"
