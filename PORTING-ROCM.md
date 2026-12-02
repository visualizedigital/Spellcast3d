# Spellcast3D on ROCm (AMD) — handoff doc

Port of Spellcast3D to run on an **AMD RX 9070 XT (gfx1201) under WSL2**, for making assets for
a game project. Spellcast3D is AGPL; the port is public on branch `rocm` of six forks (Instant Meshes needed no change and stays on upstream):

| Repo | Fork | Based on |
|---|---|---|
| Spellcast3D | https://github.com/visualizedigital/Spellcast3d | IgorAherne/Spellcast3d `1fab2d3` |
| Pixal3D (`code/pixal3d`) | https://github.com/visualizedigital/Pixal3D | IgorAherne/Pixal3D `e883514` |
| Hi3D (`code/hi3d`) | https://github.com/visualizedigital/Hi3Dv1.0 | IgorAherne/Hi3Dv1.0 `5213112` |
| Forge (`code/forge`) | https://github.com/visualizedigital/stable-diffusion-webui-forge | IgorAherne/stable-diffusion-webui-forge `7e79011` |
| LATO.2 (`code/lato2`) | https://github.com/visualizedigital/LATO2-stableprojectorz | IgorAherne/LATO2-stableprojectorz `fbb1f5a` |
| TriFlow (`code/triflow`) | https://github.com/visualizedigital/triflow | IgorAherne/triflow `5cf7f00` |

`.gitmodules` points the five changed submodules at those forks' `rocm` branches. The test pictures in
`rocm-tests/` are credited in `rocm-tests/ATTRIBUTION.md`.

Reviewed: 2026-12-01 (night)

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
- [x] Pixal3D's `verify_installation()` is ROCm-aware (no flash_attn/natten on HIP) (2026-12-01, worker A)
- [x] int8 Triton GEMMs on gfx1201 (`rint` -> `nearbyint`, 2026-12-01)
- [x] Installer also pins `PIXAL3D_GRADIO` + `spaces` + `hf-xet` (the launcher needs gradio's `Server`), and
      know that Linux is case-sensitive: install.py writes `code/pixal3d/models`, the app reads `MODELS` (both now link
      to `models/pixal3d`)
- [x] Calibration on the ROCm profile: tunes fp16 + fp32 flex_gemm tiles and Hi3D's fused/int8 sampler kernels at
      install time (2.5 min + 23 s, 773 MiB peak); a fresh process reused all 149 bunker keys, 0 new compiles

### Phase 2 — the hub drives it

- [x] `code/spellcast/gpu.py`: AMD cards through `rocminfo` (capability in torch's numbering, gfx1201 = 12.0;
      no used-memory figure under WSL). `code/venvs/hub` built; `test_graphics_card.py` + `test_linux.py` pass
- [x] Installer: a ROCm torch build in `components.torch_build`, local `code/whl-rocm` wheels instead of
      `linux-wheels.json` downloads, skip `cuda_over`
- [x] Hub starts, props work from its API (2026-12-01, fresh scratch install, 0 model downloads, 56 tests pass):
      bunker Pixal3D 151 s, Hi3D 1,109 s (that Hi3D time predates the calibration fix above). Report:
      `rocm-tests/reports/phase2.md`
- [ ] Measure a fresh install's first Hi3D prop after the calibration fix (expected near the warm 200-600 s)
- [ ] Click through the hub page by hand once (the test drove its HTTP API)

### Phase 3 — images and texturing

Done 2026-12-01 by Codex workers D and E (reports `rocm-tests/reports/qwen-image.md`, `texturing.md`).

- [x] **Qwen-Image** (Spellcast's pinned Qwen-Image 2.1 Turbo, 16.3 GB): the sd-spellcast fork built with ggml HIP
      for gfx1201 (`code/release/engine/build_engine_linux_rocm.sh`, `ggml-gfx1201.patch`); installer picks it on AMD.
      1024² chest: sampling **15.7 s** (RTX 4060 Ti archive 14.3-15.5 s), engine 27.5 s vs 19.7-21.5 s (load is
      slower), peak 4.9 GB; hub edit job 21.3 s sampling. HIP decode = CPU reference within 1 level. The faint
      two-pixel texture on concrete is the stock VAE (reproduced in Diffusers fp32), not the port
      (`rocm-tests/reports/qwen-image-vae-crops.png`, `rocm-tests/qwen-crosshatch-example.png`)
- [x] **Forge** on ROCm torch in its own venv (`code/forge` branch `rocm`: PyTorch attention, native allocator):
      txt2img/img2img through the hub. Spellcast pins no Forge checkpoint; SDXL-Turbo (6.9 GB) used for the test
- [x] **Omni-Texture** end to end through the hub on the bunker: Qwen + Marigold paint 8 views (87% coverage), SeedVR2
      detail, Instant Meshes retopo, Projection bake, GLB/FBX/OBJ export; 0 errors. Wall stripes / olive slit plate
      come from Qwen's raw painting (upstream CPU code reproduces the projected sheets byte for byte)
- [x] Fixed a Spellcast bug: Omni-Texture used an imported GLB as its reference picture (`projects.py`,
      `adapters/omnitexture.py`, `test_omnitexture_import.py`)
- [x] **SeedVR2** first use: MIOpen had no tuned db for gfx1201 (cold 640² figure 145 s); detail worker now defaults
      to `MIOPEN_FIND_MODE=FAST`: cold 13.9 s, warm ~2 s, 99.7% of values identical. MoSR 3.3 s
- [x] HIP nvdiffrast / nvdiffrec_render bake: 4096² atlas, 300k tris in 4.8 s (Projection itself uses the upstream
      CPU baker, as on CUDA)
- [ ] Whole-hub Omni-Texture wall time with the FAST fix (the 549 s run predates it); an empty-venv Forge install;
      two upstream CPU bake-suite edge-texel tolerance failures
- [x] `code/tests/test_qwen_bench.py`: fixtures now cover the CUDA and HIP engine layouts (40/40 pass; 9 had failed
      on Linux before the port). Broader Linux run: 490 passed, 7 pre-existing failures unrelated to the port
- [ ] Several upstream test files import `msvcrt` (Windows-only), so `pytest tests/` can't collect on Linux
- [ ] Optional larger image models (full Qwen, FLUX.3) untested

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
- [x] Pay the tuning at install time on AMD (Spellcast's calibration step), so an artist's first prop is not 18 min
- [x] **LATO.2** (`code/lato2` branch `rocm`): `modules/sparse/conv/conv_flex_gemm.py`; all 18 conv layers match a
      dense reference in 3 precisions
- [x] **TriFlow** (`code/triflow` branch `rocm`): `triflow/models/rocm_sparse.py`, dated `CHANGES.md` entry; all 38
      layers match; recursive byte audit shows only the documented changes

### Phase 4 — retopology (hardest)

Done 2026-12-01 by Codex worker F (`rocm-tests/reports/retopo.md`, renders in `rocm-tests/reports/retopo/`).
Models 6.1 GB, hashes match. Bunker through the hub:

| Tool | Output | Time |
|---|---|---|
| Instant Meshes | 838 quads + 279 tris, clean | 2 s |
| LATO.2 | 3,130 tris; door lost at seed 42 | 25 s |
| TriFlow | 6,118 tris (over its 2,000 target), keeps door/hinges | 31 s (first request 243 s: compile) |

- [x] LATO.2's lost door is **the model, not the port**: an exact fp64 conv oracle loses it too; seed 0 keeps it;
      Spellcast's `auto` precision picks bf16 on RTX 30/4090 too (`lato2_server.py` L245-262), so parity holds.
      Barn 38-41% uncovered either way (Spellcast warns above 5%; upstream documents holes)
- [ ] TriFlow's first-request compile (243 s): pay it at install/calibration time like Hi3D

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
- [x] Loose fragments explained (2026-12-01, `rocm-tests/reports/fragments.md`): the launcher's **joined inner-shell
      cut** shatters one component (barn 28,171 pieces after the cut, silos 16,341); simplify/cleanup leave barn 185, silos
      53 (NVIDIA 2 / 10). Deterministic on AMD. CuMesh's ray-triangle test has a false-hit bug (shared with upstream),
      but correcting it flips no keep/cut decision and makes the barn worse (357), so the wheel stays as shipped.
      Shapes still match NVIDIA (0.19-0.21% of the diagonal). Instrumentation: `PIXAL3D_*` capture env in the launcher,
      `rocm-tests/tools/frag_*`
- [x] Decided 2026-12-01 (user): **no** "preserve joined interior walls" option; the hidden inner walls would be
      wasted faces/texture and compute. Keep upstream's cut
- [x] Speed fixes (2026-12-01): Hi3D's fused kernels were off on AMD (their check failed on one cancelling element
      of 78,144; `rint` missing from Triton's AMD libdevice): fixed. Pixal3D's int8 GEMMs failed to compile (`rint`):
      fixed, Hi3D's weights 3.5 -> 2.1 GB on the card. Drone Hi3D 227 -> 200 s; **barn Hi3D 1,367 -> 635 s**
      (pass 3 decode 492 -> 34 s: no first-run tuning, no spill). NVIDIA: 87 / 225 s
- [x] Profiled (py-spy, `PYSPY_OUT=` on `run_pixal3d_batch.py`): what remains is Hi3D's last sampling pass
      (`hi3d_p3`), attention-bound. torch SDPA's flash kernel runs at head size 96 on gfx1201 at ~45 TFLOPS
      (`rocm-tests/tools/sdpa_hd96.py`); NVIDIA runs flash_attn + int8 SageAttention there
- [x] Hi3D attention (2026-12-01, `rocm-tests/reports/hi3d-attention.md`): Hi3D's own int8-QK attention now runs on
      gfx1201 by default (64x32 tile, 4 warps, 1 stage, fp32 PV accumulation, native `v_wmma_i32_16x16x16_iu8`, no
      spills; ~0.9% rel L2 vs SDPA; `PIXAL3D_HI3D_INT8_ATTN=off` for SDPA). 1.46-1.60x per attention call. Whole prop:
      **drone 177 -> 147 s, barn 613 -> 464 s** (NVIDIA 87 / 225 s), both one piece, 0.11-0.16% from AMD controls.
      SDPA fallback returns a single span directly (bit-identical)
- [ ] Later: a newer AOTriton (torch ships 0.11.2; AMD reports gfx1201 D=96 gains in 0.14.2b) in a side venv;
      Pixal3D's `sage_triton.py` (PTX `rcp.approx`, `rint`, wheel `_attn_fwd`, D=128) for Pixal3D's own speed

## Review and fixes (2026-12-01, night)

A read-only Codex review (gpt-6.2-astra, max reasoning; `rocm-tests/reports/review-2026-12-01.md`) found real bugs;
three Codex fix workers (G Hi3D, H installer, I UI/evidence/licences) fixed them. Reports: `rocm-tests/reports/fix-hi3d.md`,
`fix-installer.md`, `fix-ui-evidence.md`.

- [x] **CUDA regression fixed**: `int8mm.py`'s CUDA `rint` helper called itself (my replace-all), silently turning
      int8 off on NVIDIA (pixal3d c661056)
- [x] **Hi3D budget invariance**: the HIP large conv now reduces input channels in a fixed order in Triton
      (`sparc3d/ops/triton/row_product.py`): hipBLAS rounds the same row differently by GEMM slot. Frozen bunker latent
      decodes **bit-identically at 12 and 8 GB** (was 254M differing values, 20 sign flips); drone 147.6 s (was 145.3),
      one piece. Also: whole-level `large` decision + upstream offset order, HIP dispatch ignores CUDA-only packages,
      the looser fused-kernel tolerance is HIP-only (hi3d 712829c)
- [x] **Installer**: ROCm wheel manifest `code/spellcast/install/rocm-wheels.json` (SHA-256, ABI, gfx1201 checked;
      local `code/whl-rocm` preferred), model-identity manifest (this machine = pinned upstream bytes, 34 files / 49 GB),
      receipts survive hard-link/chmod changes, calibration requires real warm-up calls (cold 178 s, warm 9 s, 90/0
      Triton hits/misses), mixed-GPU selection, Linux release packaging passes
- [x] The main checkout is now installed **through the installer** (`install.py --only pixal3d,imesh,lato2,triflow`);
      before, the hub would have shown Pixal3D "not installed"
- [x] **Pixal3D modes on AMD through the hub**: multi-view + two-item wave (140 s), forced spill, interrupt + resume
      (skipped 10 stages): all pass
- [x] UI: the "faster image generation" switch no longer promises a speed-up on HIP; AGPL source link in the hub header
      in remote mode. nvdiffrast notices + full licence verified. Parity metric now point-to-triangle + area +
      components + materials (barn: 0.12% mean distance, 45% less area, 185 vs 2 pieces)
- [x] Re-review (round 3) found 8 issues in the fixes; all fixed and verified (2026-12-01): per-vendor GPU visibility,
      model repair replaces bad snapshot entries, full verification covers derived dtype/int8 copies, slow checks off
      the hub's event loop, calibration v4 honours `PIXAL3D_HI3D_INT8` and warms Hi3D's RowProduct (fresh-process replay:
      0 compiles), AMD manifests load lazily, CUDA flex_gemm path restored exactly, public evidence JSONs in
      `rocm-tests/evidence/`. Main checkout recalibrated to v4
- [ ] RTX: run `rocm-tests/tools/hi3d_fix_job.sh cuda-flex` and the fork's int8 / fused self-checks
- [ ] **Owner**: send `rocm-tests/triflow-delivery/` (TriFlow 643d8dc + change supplement + cover note) to TriFlow's
      Exhibit A contributor and keep the delivery record (ADPNCL §3.4(b))
- [ ] **Owner**: approve publishing the five HIP wheels as release assets (tag `rocm-wheels-1`) so a clean install works
- [ ] An RTX run of **this fork** (all NVIDIA evidence is upstream 1fab2d3); a clean-WSL install from the public
      instructions after the wheels are published; clicking through the hub page by hand
- [ ] Commercial use: Spellcast's licence notice treats Pixal3D and Hi3D meshes (and TriFlow) as non-commercial

## Known facts

- An earlier TRELLIS.2 ROCm setup on this machine (the Cardboard-box-a forks above) is the reference build.
- CuMesh benchmark (2026-11-30, six TRELLIS game-asset meshes): Cardboard fork 6–15 s, peak 1.6–5.7 GB;
  fork + PR #45 same geometry at about half the peak VRAM; PR #36 10–25× slower and wrong output.
- **Memory:** WSL has 32 GB and Pixal3D peaks at **24 GB RSS**. Run ad hoc analysis under
  `systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 …`; never `trimesh .split()` a Pixal3D GLB
  (an OOM there took the whole distro down on 2026-11-30); never run Pixal3D beside another heavy job.
- Host scripts must not use `rg` (not installed). GPU jobs share `flock .gpu.lock` (gitignored); Codex workers' sandbox has no GPU and read-only `.git`, so the
  manager runs their GPU jobs and commits. Other GPU users on this machine coordinate through a shared
  folder outside the repo (see the local notes).
- Claude scratchpads live in `/tmp` and are wiped when WSL restarts: keep results in this repo.
