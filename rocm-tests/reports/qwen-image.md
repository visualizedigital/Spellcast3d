# Qwen-Image 2.1 on the RX 9070 XT

Reviewed 2026-12-01. Spellcast's pinned engine builds for **gfx1201** and loads through its Python binding. All default model files are present. GPU rendering, timings, peak allocations and the visual assessment await the host run.

## Reproduce the GPU checks

Run this on the WSL host. Allow 5–15 minutes after the shared GPU lock becomes available. This is an estimate. A slow first run can take longer.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/projects/gpu-jobs/qwen/run-gpu.sh
```

The script prints its unique output directory, `projects/gpu-jobs/qwen/run.XXXXXXXX/`. It uses the normal installer with `--only qwen --if-needed --yes` and checks the install state and the named device from `sd-cli --list-devices`. It runs the following two images sequentially.

| Stage | Input and recipe | Evidence in the run directory |
|---|---|---|
| CLI smoke | Spellcast benchmark's wooden chest prompt, seed 4242, 1024². Turbo Q4, fixed eight sigmas, Euler, CFG 1, flash attention, diffusion weights pinned in RAM | `smoke-chest.png`, `smoke.log`, `smoke-wall.txt` |
| Hub Images job | New scratch project and prop. Upload `rocm-tests/refs/bunker.png` as an example, request an isolated concrete pillbox, seed 4242, 1024², transparent | `hub-bunker.png`, `hub-job.log`, `hub-result.json`, `spellcast/code/logs/qwen.log` |

The hub check enqueues the real job, polls for completion, checks its chosen candidate and seed, and compares the served file with the saved PNG. It also checks the stored example record and the presence of a varying alpha channel. Inspect the chest's hardware and wood detail, and the bunker silhouette, firing slits and transparent edges against the uploaded reference.

`summary.json` records sampling, VAE decode, engine generation and wall time when available. Peak HIP allocation is the high-water mark of successful `hipMalloc` calls less corresponding `hipFree` calls in each engine process. The meter passed a CPU shim test with a known 192-byte peak. Driver allocations, host-pinned weights and whole-card residency are outside this measurement. WSL provides no whole-card VRAM-in-use figure here.

## Build and checks

| Check | Result |
|---|---|
| Fork and ggml | `25d412700bd616e4a9118abe6c5b42498de038f4` and `a7c45a7573f85e7032c1cf5da02dcc2ff2b0230b`, the Linux CUDA release's commits |
| Cross-compile | CMake 3.28.3, Clang 23.0.0, pip SDK `rocm[libraries,devel]==7.13.0a20260425` from `code/venvs/pixal3d`. Build succeeded without a GPU. Re-running the script reused the checkout and build |
| Installed runtime | Seven ELF files, 123,105,992 bytes in `code/venvs/qwen/sdcpp/hip/`. The 77,655,360-byte HIP plugin contains 140 gfx1201 offload objects |
| Dynamic linking | `ldd -r` on all seven files reported no missing libraries or undefined symbols. With `LD_LIBRARY_PATH=/opt/rocm/lib`, the HIP plugin still resolved HIP, hipBLAS and rocBLAS from its SDK link |
| Binding | `qwen_sdcpp.load()` and `check_layout()` returned engine commit `25d4127` with context and image parameter sizes of 320 and 552 bytes |
| Focused CPU tests | 129 passed, 5 skipped, 1 deselected across the ROCm, launcher and profiling tests. GPU detection was mocked |
| Broader CPU suite | 165 passed, 72 skipped, 2 failed including Linux, Qwen installer and hub tests. Both the Qwen installer and hub suites have a pre-existing Windows-only skip |

The deselected masked-edit test also failed in the broader run and against the unmodified launcher from `HEAD` under the pinned Pillow 12.3.0. Its sampled RGB was (246, 216, 43) against (250, 220, 40) in the port. The other failure was the unrelated Linux parent-death test, which passed on an isolated retry. Logs are under `projects/gpu-jobs/qwen/`, including `focused-tests.log`, `final-tests.log`, `test-baseline.log`, `test-lifeline.log`, `build-final.log`, `reinstall.log`, `abi.log` and `offloading.log`.

The archived 16 GB RTX 4060 Ti smoke used the same model pins, resolution, seed, eight-step schedule, flash attention and offload settings. Its two runs took **19.67–21.49 s** in `generate_image`, including 14.31–15.48 s sampling and 2.78–2.99 s decoding. The manifest names a chest PNG but does not include it or the prompt text. Compare AMD appearance to the prompted objects and the bunker example. Source: `code/release/engine/sd-spellcast-perf-25d4127-bin-linux-cuda12-x64.linux.json`, field `picture`.

## Installed model files

All 16 entries from the default `Qwen.manifest` were checked against their SHA-256 and byte length under `models/qwen-image/`. `projects/gpu-jobs/qwen/model-pins.tsv` records the individual files and digests.

| Installer selection | Files | Bytes |
|---|---:|---:|
| Turbo Q4_K_M denoiser | 1 | 4,199,565,120 |
| Qwen3-VL-8B UD-Q4_K_XL text encoder | 1 | 5,148,699,488 |
| Qwen3-VL F16 vision projection | 1 | 1,159,030,336 |
| Qwen-Image 2.1 BF16 VAE | 1 | 675,508,656 |
| Albedo add-on, licence and credits | 6 | 1,203,088,229 |
| Detail add-on, SeedVR2 weights and dependency wheels | 6 | 3,901,736,931 |
| **Manifest total** | **16** | **16,287,628,760** |

SeedVR2's runner is a separate download. Its 5,991,140 bytes matched the installer's source-tree digest. The full Qwen model and FLUX.3 retain their existing opt-in downloads. The requested smoke and hub checks exercise Turbo.

## Source changes and build recipe

| File or symbol | Change |
|---|---|
| `code/release/engine/build_engine_linux_rocm.sh:1` | Builds the pinned sources with `SD_HIPBLAS=ON`, `GGML_HIP=ON` and `AMDGPU_TARGETS=gfx1201`. Uses the venv or system development SDK, installs the dynamic plugins and both CLIs, and records the build. RCCL and HIP VMM are disabled for this single WSL GPU |
| `code/release/engine/ggml-gfx1201.patch:1` | Excludes the fork's NVIDIA W8A8 and Pascal MMQX kernels from HIP. Adds the missing HIP 2-D copy mapping and explicit 32-lane rotary shuffle width. HIP uses ggml flash attention and standard quantized matmul. The fork already gates SageAttention on NVIDIA |
| `code/spellcast/install/sdcpp.py:230` | Pins the local recipe, detects cached sources and the SDK, checks the installed engine files, verifies the fork commit and requires a named ROCm device |
| `code/spellcast/install/components.py`, `Qwen._install_runtime()` | Selects the HIP recipe on AMD for installation, repair, fingerprint and runtime verification. Accounts for a fresh SDK on disk and installs it if needed |
| `code/spellcast/adapters/qwen.py:354` | Selects the isolated HIP engine and its SDK search path. Normalizes the unavailable NVIDIA W8A8 setting to MMQ when starting or reusing the process |
| `code/spellcast/gpu.py`, `qwen_supported()` | Enables the Images stage on Linux gfx1201. The old gate rejected the card before launching the adapter |
| `code/spellcast/launchers/qwen_sdcpp.py:216` | Checks the selected backend's libraries. The old binding required CUDA files even with a complete HIP engine |
| `code/spellcast/launchers/qwen_server.py:1225` | Queries HIP memory and device name, checks context health, and sets the engine compute backend explicitly. NVIDIA SM-based attention, prefix pass and direct VAE choices are gated. The old launcher required `libcudart.so.12` before model load |
| `code/tests/test_qwen_rocm.py:21`, `code/tests/test_qwen_launcher.py:905` | Adds Linux HIP selection, repair and runtime tests. Updates launcher startup and platform-specific load-error assertions |

To rebuild on this checkout, run `bash code/release/engine/build_engine_linux_rocm.sh` from the repository root. The default cache is `code/venvs/downloads/qwen-hip-<patch digest>/`. This checkout reuses its original cross-build in `code/venvs/downloads/qwen-hip-build/` via that cache path. The GPU batch, allocation meter and output files live under the ignored `projects/gpu-jobs/qwen/`.

The shared-checkout installer changes in `Qwen` and `gpu.qwen_supported()` are present in the working tree. Selectively staging them hit a read-only Git index. Their isolated diff is `projects/gpu-jobs/qwen/installer-and-gpu-gate.patch`; its reverse applies cleanly to the working files. The other nine paths above, including this report, form the source-build checkpoint.
