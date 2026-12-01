# Spellcast3D on ROCm (AMD) — handoff doc

Local port of Spellcast3D to run on an **AMD RX 9070 XT (gfx1201) under WSL2**, for making assets for
a game project. Branch `rocm` here and in `code/pixal3d`. Local only: nothing is pushed (Spellcast3D is AGPL;
if this is ever published, it goes to a public fork with the source).

Reviewed: 2026-11-30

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
- [ ] HIP wheels for Spellcast's pinned forks, built into `code/whl-rocm/` (cp311, gfx1201):
  - [ ] `cumesh` — IgorAherne/CuMesh @ `REV` in `code/release/wheels/cumesh/build_cumesh_linux.sh`;
        ROCm changes from Cardboard-box-a/CuMesh `2ef5f9d`. Apply upstream PR #45 (halves VRAM peak).
        **Avoid upstream PR #36** (wrong geometry on gfx1201, measured 2026-11-30)
  - [ ] `flex_gemm` — JeffreyXiang/FlexGEMM @ pinned REV; ROCm changes from Cardboard-box-a/FlexGEMM-rocm `2a92675`
  - [ ] `o_voxel` — IgorAherne/TRELLIS.2-stableprojectorz `o-voxel/` @ pinned REV; ROCm from Cardboard-box-a/o-voxel `c4c8505`
  - [ ] `nvdiffrast` — IgorAherne/nvdiffrast (branch updates-1) @ pinned REV; ROCm from Cardboard-box-a/nvdiffrast-hip `d298923`
  - [ ] `nvdiffrec_render` — JeffreyXiang/nvdiffrec (renderutils) @ pinned REV; ROCm from Cardboard-box-a/nvdiffrec `a762ded`
- [ ] `pixal3d/modules/precision.py`: a `rocm` profile (bf16 torso, SDPA attention, flex_gemm convs, Triton on,
      NAF in plain torch, no SageAttention / natten / pixal3d_kernels)
- [ ] Audit every `get_device_capability` use in Pixal3D (list: `grep -rn get_device_capability code/pixal3d`)
- [ ] Pixal3D's `install.py --models-only` for the models; run one image → 3D end to end
- [ ] Calibration (`python -m pixal3d.calibrate`) on the rocm profile, or skip it there

### Phase 2 — the hub drives it

- [ ] `code/spellcast/gpu.py`: detect AMD cards (no `nvidia-smi`; use torch in a venv or `rocminfo`)
- [ ] Installer: a ROCm torch build in `components.torch_build`, local `code/whl-rocm` wheels instead of
      `linux-wheels.json` downloads, skip `cuda_over`
- [ ] Hub starts, Pixal3D stage works from the page

### Phase 3 — images and texturing

- [ ] Qwen-Image engine: build the stable-diffusion.cpp fork with ggml's HIP backend (`-DSD_HIPBLAS=ON`);
      the fork's SageAttention kernels in `ggml-cuda` may need disabling
- [ ] Forge on ROCm torch
- [ ] Omnitexture / baking (nvdiffrast; both rasterizers work under WSL, verified 2026-11-30)

### Phase 4 — retopology (hardest)

- [ ] Instant Meshes (CPU) — likely works as is
- [ ] LATO.2 / TriFlow need `spconv` / `torchsparse`: no ROCm ports exist

## Known facts

- An earlier TRELLIS.2 ROCm setup on this machine (the Cardboard-box-a forks above) is the reference build.
- CuMesh benchmark (2026-11-30, six TRELLIS game-asset meshes): Cardboard fork 6–15 s, peak 1.6–5.7 GB;
  fork + PR #45 same geometry at about half the peak VRAM; PR #36 10–25× slower and wrong output.
- Claude scratchpads live in `/tmp` and are wiped when WSL restarts: keep results in this repo.
