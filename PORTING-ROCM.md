# Spellcast3D on ROCm (AMD) — handoff doc

Port of Spellcast3D to run on an **AMD RX 9070 XT (gfx1201) under WSL2**, for making assets for
a game project. Spellcast3D is AGPL; the port is public on branch `rocm` of three forks:

| Repo | Fork | Based on |
|---|---|---|
| Spellcast3D | https://github.com/visualizedigital/Spellcast3d | IgorAherne/Spellcast3d `1fab2d3` |
| Pixal3D (`code/pixal3d`) | https://github.com/visualizedigital/Pixal3D | IgorAherne/Pixal3D `e883514` |
| Hi3D (`code/hi3d`) | https://github.com/visualizedigital/Hi3Dv1.0 | IgorAherne/Hi3Dv1.0 `5213112` |

`.gitmodules` points `code/pixal3d` and `code/hi3d` at those forks' `rocm` branches. The test pictures in
`rocm-tests/` are credited in `rocm-tests/ATTRIBUTION.md`.

Reviewed: 2026-12-01

## Platform recipe (proven)

| Piece | Choice | Why |
|---|---|---|
| Python | `tools/python` (3.11.18, from `tools/environment.sh`) | Spellcast's own; wheels are cp311 |
| torch | `torch==2.11.0+rocm7.13.0a20260425`, `torchvision==0.26.0+rocm7.13.0a20260425` | Same build an earlier TRELLIS.2 ROCm setup ran under WSL |
| ROCm SDK | `rocm[libraries,devel]==7.13.0a20260425` (pip) | Gives `hipcc`, hipify, hipCUB, rocPRIM, thrust inside the venv: no `/opt/rocm` needed |
| Index | `https://rocm.nightlies.amd.com/v2/gfx120X-all/` | AMD TheRock nightlies; the only torch that works under WSL's `/dev/dxg` |

`torch.cuda.get_device_capability()` reports **(12, 0)** on gfx1201, so any code that picks a path by compute
capability thinks it is an RTX 50xx. Every such check needs a ROCm branch (`torch.version.hip`).

## Plan

### Phase 1 — Pixal3D (image → 3D) on ROCm

- [x] Branch, Python 3.11, `code/venvs/pixal3d` with ROCm torch (bf16 matmul verified on the card)
- [x] HIP wheels for Spellcast's pinned forks, built into `code/whl-rocm/` (cp311, gfx1201; the `.whl` files are
      gitignored, rebuild each with `code/release/wheels-rocm/<name>/build_<name>_rocm.sh`). Installed into
      `code/venvs/pixal3d` with `pip install --no-deps --force-reinstall code/whl-rocm/*.whl`:
  - [x] `cumesh` 0.0.1.post7+rocm — Spellcast's fork + Cardboard HIP + the needed part of PR #45 (not #36).
        Keeps upstream's face-dedup decomposer (Cardboard's 21-bit packing breaks past 2M vertices), avoids
        `hipMemcpy2D`. 1.6M-face drone: identical remesh, faster, lower peak than the reference build
  - [x] `flex_gemm` 0.0.1+rocm — `tl.dot` in `ieee` (Cardboard's fix). fp16 rel L2 4.1e-4 vs dense conv3d
  - [x] `o_voxel` 0.0.1+rocm — build-only patch (Spellcast's fork already had the source fix)
  - [x] `nvdiffrast` 0.4.0+spellcast3d.1.rocm — **fixes an antialias-backward hang** (128–512 px and up) that the
        Cardboard port and the reference build both have; the patch makes the source HIP-only
  - [x] `nvdiffrec_render` 0.0.0+rocm — all ops within 2.7e-5 of reference
  - Not needed: `pixal3d_kernels` (pre-Ampere and sm_80 GEMMs; Triton does that work on this profile),
    `flash_attn`, `natten`, `sageattention`
- [x] `pixal3d/modules/precision.py`: on ROCm the `ampere` profile with SDPA attention, NAF in plain torch;
      SageAttention off by default (`sage.py`)
- [ ] Audit every `get_device_capability` use in Pixal3D (list: `grep -rn get_device_capability code/pixal3d`)
- [x] Pixal3D's `install.py --models-only` (24 GB in `code/pixal3d/models`); NAF fetch fixed for torch 2.11
- [x] Run one image → 3D end to end: heavy drone via `inference.py --low_vram` in **250 s** (first run, incl.
      Triton autotune), 668k faces, 4096² PBR textures, main body 92% of faces; views match the reference
      (`rocm-tests/heavy-pixal3d-views.png`, checked with `rocm-tests/tools/inspect_glb.py`)
- [x] Through the app's own launcher (`pixal3d_server.py`, staged engine) at High (1536): **102 s**, 301k faces,
      98% main body (`rocm-tests/tools/run_pixal3d_batch.py`, renders `rocm-tests/heavy-1536-*.png`)
- [ ] Pixal3D's `verify_installation()` still demands flash_attn and natten: make it ROCm-aware
- [ ] int8 Triton GEMMs fail to compile on gfx1201 (`[INT8] ... CompilationError`); falls back to bf16. Speed only
- [ ] Installer must also: pin `PIXAL3D_GRADIO` + `spaces` + `hf-xet` (the launcher needs gradio's `Server`), and
      know that Linux is case-sensitive: install.py writes `code/pixal3d/models`, the app reads `MODELS` (both now link
      to `models/pixal3d`)
- [ ] Calibration (`python -m pixal3d.calibrate`) on the rocm profile, or skip it there

### Phase 2 — the hub drives it

- [x] `code/spellcast/gpu.py`: AMD cards through `rocminfo` (capability in torch's numbering, gfx1201 = 12.0;
      no used-memory figure under WSL). `code/venvs/hub` built; `test_graphics_card.py` + `test_linux.py` pass
- [ ] Installer: a ROCm torch build in `components.torch_build`, local `code/whl-rocm` wheels instead of
      `linux-wheels.json` downloads, skip `cuda_over`
- [ ] Hub starts, Pixal3D stage works from the page

### Phase 3 — images and texturing

- [ ] Qwen-Image engine: build the stable-diffusion.cpp fork with ggml's HIP backend (`-DSD_HIPBLAS=ON`);
      the fork's SageAttention kernels in `ggml-cuda` may need disabling
- [ ] Forge on ROCm torch
- [ ] Omnitexture / baking (nvdiffrast; both rasterizers work under WSL, verified 2026-11-30)

### Phase 3b — spconv swapped for flex_gemm (decided 2026-11-30)

spconv is **not ported**: its uses are swapped onto the ported `flex_gemm`. Hi3D's finer detail is the priority.
All three tools use spconv only for 3x3x3 **submanifold** convs (their strided layers are dense `nn.Conv3d`),
each behind a backend switch. Validate each swapped layer against a dense `conv3d` reference (spconv can't run here).

- [x] **Hi3D** (`code/hi3d` branch `rocm`): flex_gemm backend in `sparc3d/ops/sparse_backend.py` (spconv's weight
      layout works as is; fp32 rel err 8e-7 vs dense conv3d), streamed decode routed to it, AMDGCN fp16 round trip
      in `nn/fused.py` (the PTX one cannot compile; bit-exact). Models (11.4 GB) in `models/hi3d`.
      Heavy drone end to end through the launcher: **works**, one-piece 291k-face mesh, crisp payload detail, props
      thickened to paddles (grid 192). Renders: `rocm-tests/heavy-hi3d-*.png`
- [x] Hi3D speed: the first run's 1,087 s was **one-off Triton tuning + compile** (50 autotunes, 5-18 s each on
      AMD). Warm rerun **227 s**, decodes 1.3 / 4.4 / 10.4 s, 0 autotunes (`flex_gemm`'s `autotune_cache.json` and
      `~/.triton/cache` persist). The neighbour map is not the cost (2-7 ms/call: `rocm-tests/tools/hi3d_conv_bench.py`)
- [ ] Pay the tuning at install time on AMD (Spellcast's calibration step), so an artist's first prop is not 18 min
- [ ] **LATO.2**: a `flex_gemm` backend beside `lato2/modules/sparse/conv/conv_spconv.py` (model it on Pixal3D's
      `conv_flex_gemm.py`)
- [ ] **TriFlow**: the same in `third_party/TRELLIS` and `third_party/Direct3D-S2`; its ADPNCL licence needs a dated
      `CHANGES.md` entry for every change, made in its own repository

### Phase 4 — retopology (hardest)

- [ ] Instant Meshes (CPU) — likely works as is
- [ ] LATO.2 / TriFlow need `spconv` / `torchsparse`: no ROCm ports exist

## Parity with NVIDIA (2026-12-01)

Upstream Spellcast3D `1fab2d3`, unmodified, on a RunPod RTX 4090 (driver 570, full NVIDIA path: flash_attn,
SageAttention, int8), against this port on the RX 9070 XT; same pictures, seed 42, 1536, through the same launcher
driver. Results: `rocm-tests/parity/` (`parity.json`, a two-row render per prop), NVIDIA logs in `rocm-tests/nvidia/`.

- **Same models, same shapes.** Mean surface distance AMD vs NVIDIA 0.15-0.32 % of the bounding-box diagonal on all
  eight props (p95 under 0.75 %); the renders show the same parts, including the same guesses about unseen sides.
- **AMD's Pixal3D path leaves more loose fragments** (barn 85 pieces vs 2, silos 59 vs 10, bunker 217 vs 178).
  Hi3D is one piece on both. Cause not yet known (SDPA / bf16 instead of flash_attn / int8 is the suspect)
- **Speed, per prop:** Pixal3D 1536 2-5x slower (heavy drone 102 vs 47 s, barn 324 vs 63 s); Hi3D 2.6-6x slower
  (227 vs 87 s drone; buildings 941-1,367 vs 216-232 s). Hi3D's buildings need 19-21 GB on the 4090, more than
  the 9070 XT's 16 GB, so their decodes spill into shared memory (barn pass 3: 492 s) and the desktop lags
- [ ] Find why AMD's Pixal3D meshes have more loose fragments. Lead (from the logs): the barn's inner-shell
      cleanup removed 1,384,208 of 3.04M faces (46%) on AMD; NVIDIA removed 12,394 and kept an 896k-face hollow
      "that opens to the outside" (hard 70% ray-escape threshold, `launchers/pixal3d_server.py` / `pixal3d_guard.py`).
      Silos removed 38 vs 39%, so not the whole story. Experiment: save one barn's decoded mesh before remesh and
      replay only geometry post-processing on both machines; count face-bearing pieces per step. The archived AMD
      barn also predates the int8 fix, so rerun it first
- [x] Speed fixes (2026-12-01): Hi3D's fused kernels were off on AMD (their check failed on one cancelling element
      of 78,144; `rint` missing from Triton's AMD libdevice): fixed. Pixal3D's int8 GEMMs failed to compile (`rint`):
      fixed, Hi3D's weights 3.5 -> 2.1 GB on the card. Drone Hi3D 227 -> 200 s; **barn Hi3D 1,367 -> 635 s**
      (pass 3 decode 492 -> 34 s: no first-run tuning, no spill). NVIDIA: 87 / 225 s
- [x] Profiled (py-spy, `PYSPY_OUT=` on `run_pixal3d_batch.py`): what remains is Hi3D's last sampling pass
      (`hi3d_p3`), attention-bound. torch SDPA's flash kernel runs at head size 96 on gfx1201 at ~45 TFLOPS
      (`rocm-tests/tools/sdpa_hd96.py`); NVIDIA runs flash_attn + int8 SageAttention there
- [ ] Attention speed (Codex consult 2026-12-01, gpt-6.2-astra high; ranked below Phase 2: a 1.33x faster `hi3d_p3`
      saves ~85 s of the barn's 635 s). 45 TFLOPS is ~23% of gfx1201's ~195 TFLOPS dense fp16 WMMA peak. In order:
  - [ ] Benchmark at Hi3D's real shape (22 heads x 96, packed strides, cross-attn with 2,917 keys), not just
        `sdpa_hd96.py`'s 16-head case; also time 96 -> 128 padding and returning the SDPA result directly
        (skip `empty_like` + copy at `sparc3d/nn/sparse/attention/backend.py:36`)
  - [ ] A newer AOTriton in a side venv: torch here ships 0.11.2; AMD reports a large gfx1201 D=96 fwd gain in
        0.14.2b (https://github.com/ROCm/aotriton/releases/tag/0.14.2b)
  - [ ] Hi3D's own `sparc3d/nn/sparse/attention/int8_attention.py` (int8 QK, fp16 PV; this, not Pixal3D's wheel
        kernel, is what Hi3D uses on NVIDIA): `rint` -> `nearbyint` at line 72-73, a HIP gate separate from
        `sage.from_env()` in `pixal3d/staged/hi3d.py:403`, retune tiles for wave32 (128x64/4 warps came from a 3060).
        Triton here already emits `v_wmma_i32_16x16x16_iu8` on gfx1201. Expected gain modest (QK only)
  - Pixal3D's `sage_triton.py` (PTX `rcp.approx`, `rint`, wheel `_attn_fwd`, fixed D=128) is a bigger job: later

## Known facts

- An earlier TRELLIS.2 ROCm setup on this machine (the Cardboard-box-a forks above) is the reference build.
- CuMesh benchmark (2026-11-30, six TRELLIS game-asset meshes): Cardboard fork 6–15 s, peak 1.6–5.7 GB;
  fork + PR #45 same geometry at about half the peak VRAM; PR #36 10–25× slower and wrong output.
- **Memory:** WSL has 32 GB and Pixal3D peaks at **24 GB RSS**. Run ad hoc analysis under
  `systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 …`; never `trimesh .split()` a Pixal3D GLB
  (an OOM there took the whole distro down on 2026-11-30); never run Pixal3D beside another heavy job.
- Claude scratchpads live in `/tmp` and are wiped when WSL restarts: keep results in this repo.
