# Phase 2 — AMD installer and hub

Reviewed 2026-12-01 on the RX 9070 XT under WSL2. **Both geometry options produced a textured bunker GLB through the installed hub.** The initial install left substantial autotuning for the first Hi3D prop. A revised calibration covers the recorded convolution keys in a CPU replay. Its GPU verification is pending.

## Installed hub and artifacts

The host ran the real Pixal3D installer and hub under the shared lock in a 25 GB scope. All evidence below is under `projects/gpu-jobs/phase2/`. The independent install in `spellcast/` has its own hub and Pixal3D venvs, model-cache directories and projects. Its existing large weights were linked individually. There were **zero model downloads**.

| Hub geometry | Generation (s) | Job wall (s) | GLB (bytes) |
|---|---:|---:|---:|
| Pixal3D | 150.7 | 186.4 | 13,520,692 |
| Hi3D | 1,108.5 | 1,137.5 | 16,227,536 |

`hub_flow.py` uploaded `rocm-tests/refs/bunker.png`, set the prop's geometry, and submitted a textured mesh through `/api/jobs`. Both used seed 42, resolution 1536, target 300,000 faces and texture size 4096. The hub persisted `mesh/mesh.glb` for both props, and the HTTP downloads matched the saved files by SHA-256. An independent header/JSON check found one mesh and two textures in each GLB, with the declared length matching the file size.

| Prop | Location under `spellcast/projects/Bunker-gpu-a5afcf47/props/` | SHA-256 |
|---|---|---|
| Pixal3D | `p_0231e5/mesh/mesh.glb` | `01ba71bf0e6d1ede76f341082bed4c62a63e7915c3631395b000f09b0a43724d` |
| Hi3D | `p_74a787/mesh/mesh.glb` | `e0217d3a94cad63cb716f8ccd0da002d5ae0460cbacfdcadad3b8ee961d17edb` |

`hub-gpu-result.json` records zero job errors and both ports released. `spellcast/code/logs/hub.log` records shutdown of the launcher and hub at 15:52. The GPU reported 16,191 MiB total and unknown usage. The host ran the scratch source prepared with parent `8dd8e3f`, Pixal3D `42a8f2c`, Hi3D `c061713` and the Task A installer changes. Hi3D int8 attention was still opt-in in that run.

## What the first install covered

| Check | Result | Evidence |
|---|---|---|
| Installer plan, hub and Pixal3D | TheRock, five local HIP wheels and existing weights | `install-plan-final.log` |
| Real hub installation | 6 s, FastAPI 0.141.1 and Uvicorn 0.53.0 | `install-hub.log` |
| Scratch GPU installation after pip preparation | Ready in 2 min 33 s, including offline verification, model copies and calibration | `install-packages.log`, `install-host.log` |
| Standalone device verification | RX 9070 XT, HIP 7.13.26162, five HIP modules, flex_gemm Triton kernels, MoGe, utils3d and Pillow | `verify-host.log` |
| Original calibration | 23 FP16 sizes in 42.96 s, peak measured convolution 595 MiB, zero skipped | `calibration-summary.json` |
| Launcher packages | Gradio 6.14.0, gradio_client 2.5.0, hf-gradio 0.4.1, Spaces 0.51.3, hf-xet 1.6.0, pyfqmr 0.5.0 | `install-host.log`, `install-packages.log` |

The installer selected torch `2.11.0+rocm7.13.0a20260425`, torchvision `0.26.0+rocm7.13.0a20260425` and the matching ROCm SDK including devel, using the gfx120X TheRock index. The dependency metadata check still reports MoGe's optional-at-runtime `matplotlib` and `pipeline` declarations missing and its `trimesh>=4.11` requirement above Pixal3D's 4.10.1 pin. Both tested hub jobs completed with this environment.

## Why the first Hi3D prop took 1,108.5 seconds

**Calibration and the launcher used the same caches.** The binaries landed in the scratch Pixal3D venv's `triton-cache/`, and flex_gemm's choices landed in `spellcast/code/pixal3d/autotune_cache.json`. The calibration recorded only one FP16 bucket per width under `rocm_flex_gemm`. The runtime reads `flex_gemm` to reuse a tile at a new row count. The Hi3D VAE also requested FP32 tiles, which have separate dtype keys.

| Evidence | Pixal3D job | Hi3D job |
|---|---:|---:|
| Split-K keys tuned after installation (launcher log) | 9 | 29 |
| New Triton GPU binaries (file modification times between jobs) | 53 | 74 |
| Of those, new masked convolution binaries | 10 | 42 |

The remaining 32 Hi3D binaries comprised 20 voxelizer kernels and 12 fused or int8 sampler kernels. Voxelization specializes on grid resolution. The original job created binaries for ten resolutions, including adaptive retries. The 23 install measurements produced 57 binaries before either job. These counts establish when kernels were compiled. They do not measure time spent inside the compiler.

| Hi3D decoder pass | Scratch bunker (s) | Earlier checkout bunker (s) |
|---|---:|---:|
| 1 | 167.1 | 3.7 |
| 2 | 179.4 | 15.6 |
| 3 | 21.4 | 31.5 |

The first two passes spent **327.2 s more** decoding than the earlier bunker run. That comparison supports a substantial cold-cache cost. The two runs used different source revisions, and the scratch log has no separate sampler timer. Its three decode passes account for 367.9 s of 1,108.5 s. The older checkout's bunker itself took 986.4 s, and it still tuned six shape-encoder keys. The reported 200–600 s runs were other props. A warm end-to-end time for this bunker on the current revision remains unmeasured.

## Revised calibration and checks

| Location | Change |
|---|---|
| `code/pixal3d/pixal3d/calibrate.py:233`, `:312`, `:588` | Runs the fused and int8 sampler warm-ups, including Hi3D's checked self- and cross-attention at production widths and packed layouts. Precompiles the standard voxelizer grids with one triangle. Warms 23 FP16 channel pairs and all ten FP32 VAE pairs into the normal runtime calibration section. |
| `code/pixal3d/pixal3d/modules/sparse/conv/calibrate_conv.py:61`, `:204` | Uses the real decoder dtype for synthetic inputs and accounts for FP32 tables within the 1,500 MiB per-key estimate. |
| `code/pixal3d/pixal3d/modules/sparse/conv/tuning.py:310` | Reuses a tile only for a matching shape and dtype. New ROCm row counts borrow one split to bound temporary memory. Existing exact split counts still win. |
| `code/pixal3d/pixal3d/staged/engine.py:210` | Installs the calibrated lookup at batch entry. A Hi3D-first batch can call flex_gemm before Pixal3D constructs its first sparse decoder. |
| `code/spellcast/install/components.py:848` | Repairs the earlier FP16-only record and detects a missing flex cache or an empty Triton binary cache. A failed calibration remains available for explicit retry in Settings. |
| `code/tests/test_rocm_install.py:63`, `:152` | Covers migration, cache loss, partial calibration, FP32 memory limits, type-matched tile reuse and safe split borrowing. |

The three Pixal3D runtime/helper files beyond the original `calibrate*` scope are the synthetic convolution builder, the calibrated lookup and the staged engine entry above. They handle dtype-specific input allocation, split selection and Hi3D-first dispatch. The launcher instrumentation and both workers' Hi3D files were left to their owners.

| CPU verification | Result | Evidence |
|---|---|---|
| Graphics-card, Linux and AMD installer suites | 56 passed in 1.55 s | `revised-cpu-tests.log` |
| Replay of saved split-count keys | 61/61 resolved, all 61 matched the original run's selections | `warmup/offline-replay.log` |
| Replay of FP16 tile keys | 67/67 resolved, 62 matched the original winner | Same log |
| Replay of FP32 tile keys | 21/21 resolved, all 21 matched the original winner | Same log |

The offline replay evaluated the real lookup against earlier host measurements at the install's representative sizes. This proves coverage of the recorded signatures. It does not establish the speed of a newly calibrated install. Novel convolution shapes, other dtypes, grid sampling and adaptive voxelizer resolutions may still tune or compile at first use.

```bash
PATH="$PWD/projects/gpu-jobs/phase2/probe:$PATH" code/venvs/hub/bin/python -m pytest -q code/tests/test_rocm_install.py code/tests/test_graphics_card.py code/tests/test_linux.py
python projects/gpu-jobs/phase2/warmup/offline_replay.py
```

## Focused host verification pending

Allow an estimated **2–4 min** after acquiring the lock. The command limits host RAM to 8 GiB, disables swap for the scope, caps the PyTorch allocator at 20% of the GPU and terminates the batch after four minutes. It runs the revised calibration against empty caches in a new disposable venv that imports the existing scratch packages. A second process exercises two previously unmeasured sizes through Hi3D's real convolution layer and checks all 149 saved split-count and masked-tile keys. No model loading, hub launch or full prop generation is required for this check.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout --kill-after=5s 4m /home/ryan/spellcast3d-rocm/projects/gpu-jobs/phase2/warmup/run.sh > /home/ryan/spellcast3d-rocm/projects/gpu-jobs/phase2/warmup/host.log 2>&1
```

The first line of `warmup/host.log` names the attempt directory. It retains `calibration.log`, `calibration.json`, `replay.log` and `result.json`. The result includes new binaries after calibration, measured first and repeated layer calls, and missing cache keys.

## Installer and hub checkpoint

The manager committed the original installer and hub work in `a1589a4` (parent) and `b218321` (Pixal3D). The installer selects the HIP recipe and wheels in `code/spellcast/install/{components,wheels,preflight}.py`. `code/pixal3d/install.py` verifies HIP dependencies, and `code/spellcast/install/models.py` reuses the existing cache symlinks with Linux case sensitivity. The Pixal3D adapter selects SDPA for the base engine. The hub reports unknown WSL memory usage and explains unsupported NVIDIA-only tools. The broader capability audit and attention benchmarks are tracked separately.

The revised installer, regression tests and GPU findings are committed in parent `e2f13e0`. The Pixal3D calibration and runtime changes are committed in `c2b4122` on the submodule's `rocm` branch. The manager owns the superproject's submodule pointer update after host verification.
