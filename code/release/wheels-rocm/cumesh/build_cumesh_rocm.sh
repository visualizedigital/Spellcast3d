#!/bin/bash
# cumesh 0.0.1.post7+rocm as a Linux wheel (cp311, x86_64) for torch 2.11.0+rocm7.13 on gfx1201 (RX 9070 XT, WSL2):
# Spellcast's pinned source (the same REPO / REV / submodules as ../../wheels/cumesh/build_cumesh_linux.sh) plus
# cumesh-rocm.patch beside this script.
#
#   PYTHON=/home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python \
#       bash build_cumesh_rocm.sh <output folder> [work folder, default ./cumesh-rocm-build]
#
# The patch is the ROCm port of Cardboard-box-a/CuMesh 2ef5f9d (a squashed copy of upstream JeffreyXiang/CuMesh
# cf1a2f0, i.e. before upstream's stream handling, #29) merged onto Spellcast's tree, plus upstream PR #45:
# - atlas.cu: ::std::plus<> as the reduce-by-key op on HIP (no ::cuda::std).
# - clean_up.cu: remove_duplicate_faces' int3 decomposer returns a ::rocprim::tuple on HIP. Cardboard instead packs
#   each face into a 63-bit key (21 bits per index), which is wrong past 2^21 vertices; hipCUB 4.4 takes decomposers.
# - dtypes.cuh: Vec3f's default constructor is __host__ __device__ (hip-clang needs it).
# - io.cu: no hipMemcpy2D (Cardboard: corrupts memory on gfx1201 / ROCm 7.x). The tensor -> mesh copy is a plain
#   memcpy (rows are the same width); the mesh -> tensor copy of padded types is a strided torch copy.
# - setup.py: no --offload-arch=native by default (finds no agent under WSL2; torch adds one per PYTORCH_ROCM_ARCH
#   entry), --hip-path=$ROCM_PATH so /opt/rocm headers never mix in, no --extended-lambda for hipcc.
# - remeshing.py: the parts of upstream PR #45 (free remesh_narrow_band_dc's intermediates) Spellcast's tree did not
#   already have. Its first hunk (del pts, distances, subdiv_mask) is dropped: Spellcast already frees them inside
#   the refinement loop, and deleting them again would raise NameError.
# - pyproject.toml: local version tag +rocm.
# Not taken from Cardboard: its checked-in *.hip / *_hip.h files (hipify output; torch's BuildExtension hipifies at
# build time), its validate_vertices() debug logger and commented-out CPU sort, and the cudaDeviceSynchronize() it
# added in get_edges(). Upstream PR #36 is deliberately not applied (wrong geometry on gfx1201).
#
# Needs git, gcc/g++ and a venv with ROCm torch 2.11 and the `rocm[libraries,devel]` pip SDK (hipcc, hipCUB,
# rocPRIM), setuptools, wheel and ninja. MAX_JOBS (default 3) is the number of compiles at a time; PYTORCH_ROCM_ARCH
# defaults to gfx1201.
set -euo pipefail

REPO=https://github.com/IgorAherne/CuMesh.git           # branch spellcast3d; eigen is its submodule
REV=189950a5f7b8024a1bd7db8870c07c2fb5f2fa2d
VERSION=0.0.1.post7+rocm
WHEEL=cumesh-$VERSION-cp311-cp311-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=$HERE/cumesh-rocm.patch

OUT=$(mkdir -p "${1:?usage: $0 <output folder> [work folder]}" && cd "$1" && pwd)
PYTHON=${PYTHON:-python}
WORK=${2:-${WORK:-$PWD/cumesh-rocm-build}}
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd)
"$PYTHON" -c "import sys, torch; sys.exit(not (torch.version.hip and torch.__version__.startswith('2.11.0+rocm')))" ||
    { echo "$PYTHON has no ROCm torch 2.11" >&2; exit 1; }

ROCM_ROOT=$("$PYTHON" -m rocm_sdk path --root 2>/dev/null || "$(dirname "$PYTHON")/rocm-sdk" path --root)
[ -x "$ROCM_ROOT/bin/hipcc" ] || { echo "no hipcc under $ROCM_ROOT" >&2; exit 1; }
export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT HIP_PATH=$ROCM_ROOT PATH="$ROCM_ROOT/bin:$PATH"
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx1201} MAX_JOBS=${MAX_JOBS:-3} FORCE_CUDA=1
export CC=gcc CXX=g++
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS TORCH_CUDA_ARCH_LIST CUDA_HOME GPU_ARCHS BUILD_TARGET

[ -d "$WORK/src/.git" ] || git clone -q "$REPO" "$WORK/src"
git -C "$WORK/src" cat-file -e "$REV^{commit}" 2>/dev/null || git -C "$WORK/src" fetch -q origin "$REV"
git -C "$WORK/src" checkout -q -f "$REV"
git -C "$WORK/src" submodule update -q --init --recursive
git -C "$WORK/src" clean -q -fdx       # hipify writes *.hip / *_hip.h beside the CUDA sources
git -C "$WORK/src" apply "$PATCH"
rm -rf "$WORK/wheel"

echo "building $WHEEL for $PYTORCH_ROCM_ARCH (log: $WORK/build.log)"
(cd "$WORK/src" && "$PYTHON" -m pip wheel . --no-deps --no-build-isolation --disable-pip-version-check -v \
    -w "$WORK/wheel") > "$WORK/build.log" 2>&1 || { tail -n 40 "$WORK/build.log"; exit 1; }
[ -f "$WORK/wheel/$WHEEL" ] || { echo "expected $WHEEL, got: $(ls "$WORK/wheel")" >&2; exit 1; }

# what was built: the GPU code objects inside each extension
rm -rf "$WORK/check" && "$PYTHON" -m zipfile -e "$WORK/wheel/$WHEEL" "$WORK/check"
find "$WORK/check" -name '*.so' | sort | while read -r so; do
    echo "${so#"$WORK/check/"}: $(grep -aoE 'amdgcn-amd-amdhsa--gfx[0-9a-z]+' "$so" | sort -u | tr '\n' ' ')"
done
mv "$WORK/wheel/$WHEEL" "$OUT/"
echo "$OUT/$WHEEL  sha256 $(sha256sum "$OUT/$WHEEL" | cut -d' ' -f1)  built in $SECONDS s"
