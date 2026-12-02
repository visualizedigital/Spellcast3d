#!/usr/bin/env bash
# Build Spellcast's pinned image engine for Linux gfx1201. Optional arguments are
# the installed engine directory and the private, reusable source/build directory.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
code=$(cd "$here/../.." && pwd -P)
tag=spellcast-perf-25d4127
sd_pin=25d412700bd616e4a9118abe6c5b42498de038f4
ggml_pin=a7c45a7573f85e7032c1cf5da02dcc2ff2b0230b
patch="$here/ggml-gfx1201.patch"
patch_sha=$(sha256sum < "$patch")
out=$(realpath -m "${1:-$code/venvs/qwen/sdcpp/hip}")
work=$(realpath -m "${2:-$code/venvs/downloads/qwen-hip-${patch_sha:0:12}}")
src="$work/sd"
build="$work/build"
mkdir -p "$work"

has_sdk() {
    [[ -x "$1/bin/hipcc" && -x "$1/llvm/bin/clang++" && -f "$1/lib/libhipblas.so" ]]
}
if [[ -z ${ROCM_PATH:-} ]] || ! has_sdk "$ROCM_PATH"; then
    ROCM_PATH=/opt/rocm
    for venv in pixal3d qwen; do
        sdk="$code/venvs/$venv/bin/rocm-sdk"
        if [[ -x "$sdk" ]] && root=$("$sdk" path --root) && has_sdk "$root"; then
            ROCM_PATH=$root
            break
        fi
    done
fi
export ROCM_PATH HIP_PLATFORM=amd
export HIP_PATH="$ROCM_PATH"
if ! has_sdk "$ROCM_PATH"; then
    echo "A complete ROCm development SDK with hipcc and hipBLAS is required ($ROCM_PATH)." >&2
    exit 1
fi
export PATH="$code/venvs/qwen/bin:$code/venvs/pixal3d/bin:$PATH"

# Read upstream only when a pinned checkout is missing. Reuse only the exact
# base trees and the distributed HIP patch, including after an interrupted build.
if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 --branch "$tag" https://github.com/IgorAherne/stable-diffusion.cpp.git "$src"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$sd_pin" ]]
git -C "$src" diff --quiet HEAD --ignore-submodules
git -C "$src" submodule update --init --depth 1 ggml
[[ $(git -C "$src/ggml" rev-parse HEAD) == "$ggml_pin" ]]
if git -C "$src/ggml" diff --quiet HEAD; then git -C "$src/ggml" apply "$patch"; fi
# Compare the worktree to the tree produced by applying the patch to the pin.
# Use a private temporary index so the cached checkout can still be inspected.
index_dir=$(mktemp -d "$work/index.XXXXXXXX")
trap 'rm -rf "$index_dir"' EXIT
(
    export GIT_INDEX_FILE="$index_dir/index"
    git -C "$src/ggml" read-tree "$ggml_pin"
    git -C "$src/ggml" apply --cached "$patch"
    git -C "$src/ggml" diff --quiet || {
        echo "The cached ggml sources differ from the pinned HIP patch in $src/ggml" >&2
        exit 1
    }
)

generator=()
if command -v ninja >/dev/null; then generator=(-G Ninja); fi
cmake -S "$src" -B "$build" "${generator[@]}" -DCMAKE_BUILD_TYPE=Release \
    -DSD_HIPBLAS=ON -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
    -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DGGML_HIP_RCCL=OFF -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON \
    -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DSD_BUILD_EXAMPLES=ON \
    -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_SERVER_BUILD_FRONTEND=OFF -DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/rocm/lib' \
    -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags -DCMAKE_MODULE_LINKER_FLAGS=-Wl,--disable-new-dtags \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags
cmake --build "$build" --parallel "${JOBS:-2}" --target sd-cli sd-server ggml-cpu ggml-hip

# Mark the engine complete only after every library and its SDK link are in place.
mkdir -p "$out"
rm -f "$out/hip-build.json"
for name in libstable-diffusion.so libggml.so libggml-base.so libggml-cpu.so libggml-hip.so sd-cli sd-server; do
    install -m 755 "$build/bin/$name" "$out/$name.partial"
    mv -fT "$out/$name.partial" "$out/$name"
done
ln -sfnT "$(realpath --relative-to="$out" "$ROCM_PATH")" "$out/rocm"
install -m 644 "$src/LICENSE" "$out/stable-diffusion.cpp.txt"
install -m 644 "$src/ggml/LICENSE" "$out/ggml.txt"
PYTHONPATH="$code" python3 - "$out" <<'PY'
import sys
from pathlib import Path
from spellcast.install import sdcpp
sdcpp.record_hip_build(Path(sys.argv[1]))
PY
