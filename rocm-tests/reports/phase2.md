# Phase 2 — AMD installer and hub

**The clean scratch install resolved the ROCm packages.** The hub served its page and the uploaded bunker image, and saved both geometry choices. GPU calibration, generation and retrieval of the resulting GLBs await the host run below.

## Verification on 2026-12-01

All runs used `projects/gpu-jobs/phase2/`. Its `spellcast/` directory contains an isolated installation, new venvs, its own projects and writable model-cache directories. The large existing model files are linked individually. CPU tests used synthetic `rocminfo` output for a gfx1201 card. The GPU job uses the host's real probe.

| Check | Result | Evidence under the job directory |
|---|---|---|
| Installer entry point, `--only hub,pixal3d --dry-run --yes` | Selected TheRock, five local wheels and the existing models | `install-plan.log`, `install-plan-final.log` |
| Real installer, `--only hub --yes` | Ready in **6 s**, FastAPI 0.141.1 and Uvicorn 0.53.0 | `install-hub.log` |
| Fresh Pixal3D venv, real installer pip steps | All packages installed, **0 model downloads**. Cached wheels supplied torch, torchvision, Triton and the ROCm SDK. Device-dependent commands deferred | `prepare_packages.py`, `install-packages.log` |
| Linux, graphics-card and AMD regression suites | **52 passed** in 1.83 s | `tests.log` |
| Real hub, loopback HTTP | Served the page, reported Hi3D available, accepted both bunker uploads, persisted their settings and released its port after shutdown | `api-smoke.log`, `hub-cpu-result.json` |
| Package metadata check | Three MoGe declarations outstanding with the upstream deliberate `--no-deps` install. Missing `matplotlib` and `pipeline`, and MoGe declares `trimesh>=4.11` while Pixal3D pins 4.10.1 | `pip-check.log` |

The installed packages include `torch==2.11.0+rocm7.13.0a20260425`, `torchvision==0.26.0+rocm7.13.0a20260425`, `triton==3.6.0+rocm7.13.0a20260425`, the pinned SDK including devel, `gradio==6.14.0`, `gradio_client==2.5.0`, `hf-gradio==0.4.1`, `spaces==0.51.3`, `hf-xet==1.6.0` and `pyfqmr==0.5.0`. The CPU-side install executed the production pip commands and deferred module checks, model-copy preparation and calibration. The host command runs the complete installer and records the tool as installed only after its checks.

## Changes

| Location | Behavior |
|---|---|
| `code/spellcast/install/components.py:57`, `code/spellcast/install/wheels.py:56` | Selects pinned gfx120X ROCm torch and SDK, preserves CUDA recipes, fingerprints the five local HIP wheels and gives a build command for a missing wheel. ROCm has no CUDA overlay or torchaudio dependency. |
| `code/spellcast/install/components.py:1228` | Installs the existing Gradio, Spaces and Xet pins. Runs the fork’s verifier offline against complete cached models. Hi3D uses flex_gemm and pyfqmr. |
| `code/spellcast/install/preflight.py:250`, `code/spellcast/install/preflight.py:378` | Checks the compiler without linking against the NVIDIA driver on AMD. Probes the selected torch index. |
| `code/pixal3d/install.py:159`, `code/spellcast/install/models.py:659` | Uses uppercase MODELS for HF, torch and standalone weights. Preserves existing symlinks and reuses older, separate lowercase cache directories. |
| `code/pixal3d/install.py:704` | Checks the five HIP modules, flex_gemm’s Triton kernels, utils3d, MoGe and Pillow. CUDA-only attention and GEMM wheels are omitted on HIP. |
| `code/pixal3d/pixal3d/calibrate.py:561`, `code/spellcast/install/components.py:828` | Warms one representative row-count bucket for each of 23 decoder channel pairs from the existing RX 9070 XT prop cache. Uses the runtime’s caches and the existing memory-bounded convolution calibration. Keeps earlier entries and allows unseen sizes to tune on demand. Avoids NVIDIA-specific races and the later spconv-only pass. |
| `code/spellcast/adapters/pixal3d.py:148`, `code/spellcast/gpu.py:273`, `code/spellcast/adapters/forge.py:58` | Launches Pixal3D using SDPA and disables CUDA SageAttention on AMD. The shipped Linux HIP wheels target gfx1201. The hub and installer explain the current ROCm limitations of Forge, Qwen, LATO.2 and TriFlow. |
| `code/spellcast/gpu.py:49`, `code/spellcast/static/js/shell/settings.js:222`, `code/spellcast/profiling/qwen_bench.py:486` | Reports unknown usage as JSON null. The page shows card capacity and “usage unavailable”. The existing profiling consumer tolerates the missing reading. |
| `code/tests/test_rocm_install.py:33` | Exercises seven AMD cases, including missing or rebuilt wheels, the HIP verifier, calibration dispatch, legacy caches and adapter settings. |

The broader Pixal3D capability audit remains open outside this install path. The inference-side checks include fp16 choices in `staged/builders.py` and `pipelines/proj_cond.py`, self-checked int8 kernels in `modules/int8.py` and `modules/int8mm.py`, and the other worker’s Hi3D attention path. The pending host run targets the production 1536-resolution profile on gfx1201.

## Host verification

Run from any directory. Allow **20–60 min** for the complete installer, cold-cache tuning and both props, excluding time queued for the lock. The scratch checkout uses the committed launchers and Hi3D changes present at preparation (`8dd8e3f` parent, `42a8f2c` Pixal3D, `c061713` Hi3D) plus this task’s installer and hub edits.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/projects/gpu-jobs/phase2/run-gpu.sh > /home/ryan/spellcast3d-rocm/projects/gpu-jobs/phase2/gpu-run.log 2>&1
```

- `install-host.log`, `verify-host.log` and `calibration-summary.json` record real device checks, tuning time and warmed keys.
- `hub_flow.py` uses the installed hub’s `/api/projects` and upload routes, patches the prop’s geometry, posts a textured mesh job to `/api/jobs` and polls its job ID. Both variants use the supplied bunker, seed 42, resolution 1536 and texture size 4096.
- `hub-gpu-result.json` records each project GLB, HTTP versus disk SHA-256, byte size, generation stats, elapsed seconds and port release. GLBs live in the scratch hub’s own `projects/<project>/props/<id>/mesh/mesh.glb`. Logs for the child processes are in `spellcast/code/logs/`.
- The API rehearsal used a synthetic card and ended before job submission. GPU time, tuning benefit and generated GLBs have not yet been measured.

## Git handoff

**No Task A commits yet.** The sandbox mounted both Git indexes read-only. The edits remain in the working tree. Commit `install.py` and `pixal3d/calibrate.py` in the Pixal3D submodule, and the listed parent files and this report separately. The submodule pointers belong to the manager.
