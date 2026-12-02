# Qwen-Image 2.1 on the RX 9070 XT

Reviewed 2026-12-01. Spellcast's pinned Qwen-Image 2.1 Turbo generated a 1024² chest through the CLI and a transparent 1024² prop reference through the hub on the RX 9070 XT. **The fine bunker crosshatch comes from the stock VAE.** An independent CPU reconstruction reproduces its two-pixel pattern. Decoding the hub's final latent on CPU matches the HIP output to within one 8-bit level across every RGBA channel. These results support keeping Spellcast's model and HIP settings.

## Host results

The manager ran the batch under the GPU lock with a 20 GiB memory cap. It exited 0. Outputs, generated PNGs, metrics and the scratch project are in `projects/gpu-jobs/qwen/run.UQ3C2j1N/`. Both requests used artist seed 4242. Spellcast mixed the example pixels into the bunker noise seed, giving `1922740952`.

| 1024² output | Sampling (s) | Engine generation (s) | Peak live HIP allocations (MiB) |
|---|---:|---:|---:|
| RX 9070 XT CLI chest | 15.72 | 27.46 | 4,872.1 |
| RTX 4060 Ti CLI chest, archived | 14.31–15.48 | 19.67–21.49 | — |
| RX 9070 XT hub bunker, one example | 21.31 | 29.44 | 8,252.7 |

The AMD chest took **5.97–7.79 s longer** in `generate_image` (28–40%) than the two archived 16 GB RTX 4060 Ti runs. Sampling took 0.24–1.41 s longer. The 2.82 s AMD decode falls within the 2.78–2.99 s CUDA range. The runs share model pins, resolution, seed, eight-step schedule, flash attention and offload settings. The CUDA manifest records timings and a chest filename but omits the image and prompt. It has no matching bunker result for an edit-speed or pixel comparison. [CUDA manifest, field `picture`](../../code/release/engine/sd-spellcast-perf-25d4127-bin-linux-cuda12-x64.linux.json) · [Fork release](https://github.com/IgorAherne/stable-diffusion.cpp/releases/tag/spellcast-perf-25d4127)

The hub returned the bunker in **38.12 s** from queue to result, including 2.38 s for VAE decode. The chest has readable wood grain, metal bands and a brass lock. The bunker preserves the example's shape, aperture, door and weathering. Its fine concrete texture shows the crosshatch.

## What produces the crosshatch

The effect is reproducible with **only the pinned VAE**. I resized the original 1254² opaque bunker to 1024² using the launcher's RGBA Lanczos path and cropped 256² pixels at (256, 496). Diffusers 0.43.0 strictly loaded all tensors from the installed BF16 VAE into its own `AutoencoderKLQwenImage21`. PyTorch 2.11.0+cpu performed an untiled FP32 encode and decode using the posterior mode. The latent and decoded image were finite. This isolates the VAE from the prompt, text and vision encoders, sampling, diffusion attention, RoPE, quantized diffusion kernels, and the HIP runtime.

| Matched facade crop | Darkest 2×2 pixel phase | Brightest 2×2 pixel phase | Correlation with hub texture change |
|---|---:|---:|---:|
| Resized input | −0.06 | +0.04 | — |
| Hub output on HIP | −2.60 | +2.08 | 1.000 |
| Diffusers VAE on CPU, FP32 | −2.66 | +1.98 | 0.877 |
| Pinned engine VAE on CPU | −2.66 | +1.98 | 0.877 |

The phase values are mean high-pass luminance on each alternating row/column parity, in 8-bit levels. Both CPU controls darken the same positions and brighten the same neighbors as the hub. Correlation compares each reconstruction's change from the input after subtracting a Gaussian blur (σ = 1.2 px), excluding a 16-pixel crop border. In the manager’s exact 64² example region, the independent CPU texture-change correlation was 0.882. Mean absolute RGB difference between the two CPU reconstructions was 0.064 levels, with 99% of channel differences at most one level.

Across twelve opaque 128² windows, the alternating-column Fourier peak was 2.39× its local background in the resized reference, 575× in the hub output and 546× in the chest. The diagonal alternating-pixel peak was 132× on the bunker. Spectral ratios measure regular spacing within each image. On the chest the wood grain and metalwork make the repeat harder to see. The hub's 8,593 MiB budget selected 512-pixel VAE tiles. The independent CPU reconstruction reproduces the fine pattern in one untiled crop. A full 1024² VAE-only pass in the fork on CPU also reproduced it. Its change from the input correlated **0.910** with the hub's change across 381,717 opaque interior pixels (alpha ≥250, with a 12-pixel eroded border). The full CPU encode took 57.94 s and the decode took 272.37 s.

![Same 64-pixel bunker detail in the source, HIP hub output, Diffusers CPU reconstruction and fork CPU reconstruction](qwen-image-vae-crops.png)

Each column shows the same 64² pixels beginning at (330, 600) in the 1024² image. The top row is a 5× nearest-neighbor enlargement. The bottom row shows local luminance detail at a common 3× gain, with zero shown as gray.

**Transparency.** The hub file has native RGBA. At (10, 10) its stored RGBA is (166, 56, 210, 1). Across the image, 60.33% of pixels have alpha ≤4/255. The purple is RGB under near-zero alpha. The requested cutout uses the model's native alpha channel and requires no chroma key. Spellcast requests transparency in `wrap_prompt()` and writes that alpha in `save_picture()`. Its magenta paint for a brushed edit is a separate code path. This job used an example image and no mask. [Qwen model card](https://huggingface.co/Qwen/Qwen-Image-2.1)

**Published comparisons.** A VAE author's controlled same-latent comparison shows checkerboarding from the original Qwen 2.1 decoder. A separate upstream report describes a 4/8-pixel grid at 2K on CUDA and Vulkan. Upstream changed the flow schedule for that case. Another report shows prompt-sensitive grids on Vulkan. Neither provides this same Turbo bunker run. The fork's GitHub issue tracker is disabled. This port uses the original pinned VAE and Turbo sigmas. [VAE reconstruction examples](https://huggingface.co/madebyollin/texture-fix-vae-for-qwen-image-2.1) · [CUDA/Vulkan report](https://github.com/leejet/stable-diffusion.cpp/issues/2041) · [Schedule fix](https://github.com/leejet/stable-diffusion.cpp/pull/2048) · [Vulkan report](https://github.com/leejet/stable-diffusion.cpp/issues/2193)

### Controlled comparisons on HIP and CPU

The manager ran `run-quality.sh` under the shared lock and 20 GiB cap from 17:38 to 17:39. All four trials completed. The instrumented engine replayed the archived hub edit **pixel for pixel across all four RGBA channels**, then exposed the reference and final float32 latents for comparison. The logs, images, latents and `comparison.json` are in `projects/gpu-jobs/qwen/quality/run.rLLv4lro/`.

| Comparison | Mean absolute RGB error (8-bit levels) | Relative L2 | Max channel error (levels) |
|---|---:|---:|---:|
| Archived hub edit vs exact replay | 0 | 0 | 0 |
| Replay vs edit with ggml fusion disabled | 1.087 | 1.440% | 37 |
| Replay vs untiled HIP decode of the same final latent | 1.114 | 1.520% | 38 |
| CPU vs HIP tiled decode of the same CPU-encoded reference latent | 0.00302 | 0.0321% | 1 |
| CPU vs HIP tiled decode of the same final bunker latent | 0.00563 | 0.0650% | 1 |

Errors use RGB where **both alpha values are at least 250/255**. The no-fusion and untiled trials each had a 99th-percentile channel error of six levels. Both retained the two-pixel pattern. The alternating-column spectral peak was 575× its local background in the replay, 582× with fusion disabled and 519× with untiled decode. The untiled log confirms tiling was disabled and records no memory fallback.

CPU and HIP reference encodes differed by 0.107% relative L2. Disabling fusion reproduced the HIP reference latent exactly and moved the final diffusion latent by 0.651% relative L2.

The final row comes from a separate four-thread CPU-only decode of `baseline.final.f32` using the same 512-pixel tiles. Across 410,450 opaque pixels, the 99th-percentile channel difference was zero. Across the entire image, including transparent pixels and alpha itself, the largest channel difference was one level. The same run directory holds `cpu-decode.png`, `cpu-decode.log` and `cpu-generated-comparison.json`.

### Independent CPU reproduction

From the repository root, use the prepared CPU venv. The config in the scratch directory is the Qwen release's pinned VAE config, and the weights come from the existing installer. This control uses the Diffusers implementation distributed in version 0.43.0. The optional fork crop adds the fourth column. [Pinned VAE config](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/vae/config.json)

```sh
q=projects/gpu-jobs/qwen/quality
"$q/pt-cpu/bin/python" code/release/engine/diagnose_qwen_texture.py \
    --input rocm-tests/refs/bunker.png \
    --hub projects/gpu-jobs/qwen/run.UQ3C2j1N/hub-bunker.png \
    --config "$q/vae-config.json" --vae models/qwen-image/qwen_image_2.1_vae_bf16.safetensors \
    --out "$q/independent" --fork-crop "$q/cpu-check/facade.png"
```

## CLI and hub validation recipe

The manager ran the original smoke and hub batch under the shared GPU lock and memory cap on the WSL host.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /usr/bin/systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/projects/gpu-jobs/qwen/run-gpu.sh
```

The script prints its unique output directory, `projects/gpu-jobs/qwen/run.XXXXXXXX/`. It uses the normal installer with `--only qwen --if-needed --yes` and checks the install state and the named device from `sd-cli --list-devices`. It runs the following two images sequentially.

| Stage | Input and recipe | Evidence in the run directory |
|---|---|---|
| CLI smoke | Spellcast benchmark's wooden chest prompt, seed 4242, 1024². Turbo Q4, fixed eight sigmas, Euler, CFG 1, flash attention, diffusion weights pinned in RAM | `smoke-chest.png`, `smoke.log`, `smoke-wall.txt` |
| Hub Images job | New scratch project and prop. Upload `rocm-tests/refs/bunker.png` as an example, request an isolated concrete pillbox, seed 4242, 1024², transparent | `hub-bunker.png`, `hub-job.log`, `hub-result.json`, `spellcast/code/logs/qwen.log` |

The hub check enqueues the real job, polls for completion, checks its chosen candidate and seed, and compares the served file with the saved PNG. It also checks the stored example record and the presence of a varying alpha channel. The generated files passed all of these checks.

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

### Linux bench regression

The ROCm adapter correctly selected `sdcpp/hip` on AMD. The bench tests created only the CUDA directory, `sdcpp`, and left card detection to the host. Running the original tests from two isolated `git archive` snapshots with a simulated RX 9070 XT exposed two earlier fixture issues as well.

| Linux bench setup | At `938a660` (passed / failed) | At `c3dc589` (passed / failed) |
|---|---:|---:|
| Test config requests Q5, checkout has only Q4 | 19 / 9 | 16 / 12 |
| Same config, Q5 filename supplied | 25 / 3 | 16 / 12 |

At `938a660`, six pinning cases stopped at the missing Q5 denoiser. Three engine-override cases expected only `PATH` to change, although the Linux bench also prepended the override to `LD_LIBRARY_PATH`. With Q5 supplied at `c3dc589`, all twelve reached the adapter and failed on the missing HIP directory.

`code/tests/test_qwen_bench.py` now runs those twelve cases against both engine layouts on Linux. It supplies the configured model filename, uses the real model-presence and launch code, and checks the entire override environment including library order and the HIP SDK path. Only test fixtures and assertions changed. From `code/`, `venvs/hub/bin/python -m pytest -q tests/test_qwen_bench.py` passed **40/40** in an isolated tree with no installed models. The six Qwen test files together had 151 passes and 91 skips.

In a broader run, 39 top-level test files produced 490 passes, 521 skips and seven failures. All seven reproduced independently of the bench tests (one in `test_config.py`, two in `test_profiling.py`, three in `test_release_contents.py` and one in `test_web.py`). The excluded `test_hi3d.py` imports `msvcrt` through `test_install_and_adapters.py`.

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

The source-build checkpoint is `085d6bc`. The manager committed the Qwen installer and GPU support hunks in `4916599`. Commit `4a46685` added the independent CPU reproduction in `code/release/engine/diagnose_qwen_texture.py` and its comparison figure in `rocm-tests/reports/qwen-image-vae-crops.png`.
