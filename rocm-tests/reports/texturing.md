# Texturing on the RX 9070 XT

Reviewed 2026-12-01. **The RX 9070 XT completed the full bunker texturing flow through the hub**, from the reference PNG and Pixal3D GLB to GLB, FBX and OBJ exports. With the production MIOpen FAST setting, SeedVR2 enlarged the eight saved views in 59.28 s with empty caches and 53.64 s with reused caches. Both runs produced identical PNGs. The visible wall stripes and the green plate inside the firing slit first appear in Qwen’s painted view.

## Bunker through the hub

The manager ran the production stages under the shared GPU lock. The successful scratch project is `projects/gpu-jobs/texturing/texture.T8kuCL/`. Its three hub jobs returned zero errors and zero job warnings.

| Stage | Wall time (s) | Result |
|---|---:|---|
| Omni-Texture, including Detailed | 548.69 | Qwen Turbo painted eight views on 2048² and 1664² sheets. Painted coverage was 87.07% of the high-poly texture. |
| Painting and base composition | 302.4 | Adapter timing within Omni-Texture. The albedo add-on ran on both sheets. |
| Detailed | 235.9 | Adapter timing within Omni-Texture, including the SeedVR2 worker and high-poly recomposition. This run used the previous solver setting. |
| Instant Meshes retopo | 2.01 | 2,203 polygons and 3,904 output triangles. |
| Projection | 12.10 | 10.31 s inside the CPU worker, 1024² output, AO on, 59.63% UV coverage, 0.0456% ray misses. |

The exported GLB matched the saved Projection bake byte for byte. GLB, FBX and OBJ were 2,249,012, 2,190,124 and 350,929 bytes. The low-poly GLB contains the base colour, normal and material textures. The exported and high-poly GLBs also passed a separate HIP UV rebake at mean absolute errors of 0.000171 and 0.000299 respectively (8-bit scale). The imesh log includes an upstream NumPy divide warning in the UV chart stretch diagnostic at `spellbake/lowpoly.py:605`. It reported two UV-degenerate triangles and zero untextured triangles.

The eight raw painted views and their inputs are under the prop’s `omnitexture/ot_001/` in the scratch project. Its detailed high poly is `ot_002/omnitexture.glb`. `omnitexture-render/views.png` and `glb-render/views.png` at the run root show the result before and after low-poly projection. Exports are in `exports/Bunker/Bunker/`.

## Where the two marks first appear

![The artist reference, Pixal3D starting texture, Qwen answer, Marigold albedo, projection input, SeedVR2 sheet, high-poly GLB and exported GLB](texturing-bunker-stages.jpg)

The five sheet panels use the exact same `front_left` window from sheet 1. The artist reference shows the door side. The last two renders use the export inspection camera. The measurements below use native image pixels, before the figure was resized for this report.

| Saved stage | Wall direction ratio | Firing-slit plate, median RGB |
|---|---:|---|
| Pixal3D starting texture, `model.png` | 1.16 | 56, 55, 43 |
| Qwen Turbo painting, `answer.png` | 3.05 | 78, 82, 64 |
| Marigold, `albedo.png` | 3.02 | 95, 108, 94 |
| Sheet used for base composition, `projected.png` | 3.06 | 102, 107, 83 |
| SeedVR2, `detailed.png`, averaged to sheet scale | 3.20 | 102.5, 108, 84 |

**Wall stripes.** The artist reference and the Pixal3D input have irregular weathering. The long near-parallel bands first appear in the Qwen answer, in several side views on the same sheet. For the central wall between the two openings, the table gives mean absolute horizontal divided by vertical intensity change after 3-pixel Gaussian smoothing. Vertical bands give a large ratio. Qwen smooths away much of the variation *along* the wall marks. Mean vertical change drops from 0.747 to 0.268 levels per pixel while horizontal change goes from 0.869 to 0.818. This is a broad painted feature, observable before the albedo pass, SeedVR2 and either bake. The two-pixel VAE crosshatch has a separate diagnosis in [the Qwen report](qwen-image.md).

**Firing slit.** The imported mesh already has a dark sloped surface in the recess. Qwen draws a distinct olive metal plate there, including a small dark hole. Marigold lifts the shadow and makes the plate look cooler. Spellcast puts Qwen’s colour back at the albedo brightness. The corresponding central patch in the inspection camera reads (99, 105, 77) on the painted 300,422-triangle GLB and (100, 105, 78) on the exported 3,904-triangle GLB. A rough pale edge around the plate is more apparent on the low-poly export. The coloured centre is present on the high poly.

**CUDA comparison.** The saved request used the upstream Turbo recipe (seed 42 for sheet 1, 0.85 strength, Euler, eight nominal steps, depth plus artist reference, Pixal3D texture as the start). The upstream CPU code from commit `1fab2d3` reproduced every RGB channel of both `projected.png` sheets from their stored Qwen and Marigold outputs. Both platforms use that same CPU composition and projection code. With these paintings as inputs, CUDA’s downstream path would retain the marks. There is no corresponding NVIDIA Qwen painting of this bunker to establish whether its diffusion run produces the same bands and plate.

Reproduction data and the measurement script are in `projects/gpu-jobs/texturing/visual-review/`. Coordinates are relative to the 948×473 front-left sheet window at (1038, 787). The wall crop is x=336…553, y=196…381. The plate crop is x=194…211, y=248…265. The final-render plate comparison uses x=193…202, y=343…352 of the first 640² view.

## Which engine does the work

| Stage | Production engine | Model or operation |
|---|---|---|
| Images when configured for Forge | Forge Neo, separate torch venv, A1111 REST API | Artist's checkpoint, optional LoRAs, VAE and encoders. Forge installs no image checkpoint. |
| Pixal3D's 3D-stage texture bake | Pixal3D venv on the GPU | nvdiffrast rasterizes UVs and interpolates positions, CuMesh maps them to the source surface, flex_gemm samples decoded material voxels. Its PBR renderer also uses nvdiffrec_render for lighting. |
| Omni-Texture | Qwen-Image 2.1 through stable-diffusion.cpp, plus an imesh CPU worker | Eight camera views by default. Qwen paints the sheets. Spellcast's Marigold albedo LoRA, conditioning and VAE remove lighting. The CPU worker uses Embree for visibility and composes the new texture. |
| Omni-Texture, Upscaled | Pixal3D's torch venv | 4xNomos2_hq_mosr. The worker retains a 2× image. |
| Omni-Texture, Detailed | Pixal3D's torch venv | ByteDance SeedVR2-3B FP8 checkpoint, FP16 VAE, pinned numz runner. One-step diffusion, SDPA, per-figure inference and 2× output. |
| Projection and export | Instant Meshes venv, CPU on both platforms | NumPy UV rasterization, Embree high-to-low rays, normal/material/AO maps and GLB/FBX/OBJ encoding. No neural weights. |

The selected Images backend determines whether Omni-Texture is available. The integration driver opens a scratch hub for Forge and another configured for Qwen. Qwen uses the Turbo unless the prop has explicitly selected Full. The host job requested Turbo, required the albedo pass, ran Detailed, and checked that Projection actually uses the resulting Omni-Texture as its high poly.

The production paths are `adapters/forge.py`, `adapters/omnitexture.py`, `adapters/omnitexture_detail.py`, `adapters/projection.py` and `launchers/bake_worker.py:91` under `code/spellcast/`. The GPU atlas bake is in `launchers/pixal3d_glb.py:924`. The separate HIP test rebakes a GLB's base colour onto its UVs with nvdiffrast and nvdiffrec_render, checks covered texels against the source atlas, and renders four views. Adding a GPU renderer to the production Projection stage would require a different engine and GPU scheduling for the CPU-only Instant Meshes tool. This port retains its upstream bake.

## Source changes

| Source | Change |
|---|---|
| `code/spellcast/gpu.py`, `forge_supported()` | Admits Linux gfx1201 in both the installer and Forge adapter. |
| `code/spellcast/projects.py:1052`, `code/spellcast/adapters/omnitexture.py:633`, `code/tests/test_omnitexture_import.py` | Uses the chosen reference pictures when painting an imported mesh. Covers modern and legacy import records and leftover generated views. |
| `code/spellcast/install/components.py`, `Forge` | Uses TheRock alongside PyPI, constrains nested pip installs to the ROCm torch ABI and verifies the loaded torch is HIP. On AMD, supplies ONNX 1.19.1 and ReportLab 4.5.1 for the legacy preprocessor requirements. |
| Forge `modules/launch_utils.py:349` | Skips the CUDA wheel installers for xformers, Sage, flash-attn, Nunchaku and ONNX Runtime GPU, and skips NVML on ROCm. |
| Forge `backend/memory_management.py:210` | Uses torch SDPA on AMD with its math fallback, bypasses CUDA attention imports and NVML, and checks BF16 through the ROCm frontend. The upstream sliced VAE attention path remains available. |
| Forge `modules/errors.py:100` and `extensions-builtin/sd_forge_radial/lib_radial/attn_mask.py:7` | Checks ROCm's torch version independently of NVIDIA SM numbers and skips the optional CUDA-only sparse radial kernel on HIP. |
| Forge `modules_forge/initialization.py:41` | Handles a saved `--cuda-malloc` flag on the ROCm startup branch. This avoids enabling the CUDA async allocator through an NVIDIA-only detection script. |
| `code/spellcast/launchers/detail_worker.py:43` and `half_precision()` | Configures ROCm’s native allocator, FAST convolution search and TheRock’s CK plugin before torch imports. Respects explicit environment settings and selects FP16 for MoSR without an NVIDIA capability query. |
| `code/tests/test_rocm_install.py`, `code/tests/test_detail_worker.py` | Covers Forge package/index selection, preservation of NVIDIA's installer path and the HIP precision branch. The AMD support test also contains edits from the retopo and Qwen tasks. |
| `rocm-tests/tools/texturing_hub.py`, `texturing_gpu.py`, `texturing_job.sh` (same folder) | Scratch HTTP workflows, GPU detail and UV tests, and host commands with memory scopes. |

## Models on disk

The 16 files in the configured Qwen install manifest verified by size and SHA-256, **16,287,628,760 bytes** total. The SeedVR2 code additionally verified against the pinned tree digest. The two workers shared the canonical files under `models/qwen-image/`. The complete per-file evidence is `projects/gpu-jobs/texturing/model-verification.tsv`.

| Files | Bytes | Selection |
|---|---:|---|
| Qwen-Image 2.1 Turbo denoiser | 4,199,565,120 | Q4_K_M |
| Qwen image VAE | 675,508,656 | BF16 |
| Qwen3-VL-8B-Instruct text encoder | 5,148,699,488 | UD-Q4_K_XL |
| Qwen3-VL vision projector | 1,159,030,336 | F16 |
| Albedo add-on, licence and credits | 1,203,088,229 | Installer pin |
| MoSR checkpoint and its README | 8,595,739 | Installer pin |
| SeedVR2-3B DiT | 3,391,544,696 | FP8 E4M3FN |
| SeedVR2 VAE | 501,324,814 | FP16 |
| OmegaConf and rotary embedding wheels | 271,682 | 2.4.0 and 0.9.2 |
| SeedVR2 runner, separate from manifest | 5,991,140 | 126 files at `f7362118` |
| Forge test checkpoint, separate from manifest | 6,938,081,905 | SDXL-Turbo 1.0 FP16, scratch only |

I selected SDXL-Turbo as a reproducible example of the artist-supplied SDXL workflow described in `models/README.txt`. It lives under `projects/gpu-jobs/texturing/checkpoints/` and verified at SHA-256 `e869ac7d6942cb327d68d5ed83a40447aadf20e0c3358d98b2cc9e270db0da26`. [Publisher's pinned checkpoint](https://huggingface.co/stabilityai/sdxl-turbo/blob/71153311d3dbb46851df1931d3ca6e939de83304/sd_xl_turbo_1.0_fp16.safetensors)

## Results from the sandbox

| Check | Result | Evidence under `projects/gpu-jobs/texturing/` |
|---|---|---|
| Dedicated Forge install | `code/venvs/forge` has torch 2.11.0+rocm7.13.0a20260425, torchvision 0.26.0 and Gradio 4.40.0. Forge's own setup exited zero with the device test deferred. A top-level installer dry run selected the TheRock pins and GPU verification with the gfx1201 probe fixture. | `forge-torch.log`, `forge-setup.log`, `forge-plan.log` |
| Forge native HTTP API | Modified Forge started with `--cpu`, passed the adapter's readiness probes and listed 21 samplers and 17 schedulers in 11.72 s. The same check with the ROCm venv and explicit `--cuda-malloc` passed in 10.99 s. Mocked pip calls checked optional installer flags on both wheel flavours. | `cpu-forge-h75h2hbg/result.json`, `forge-allocator-check.log` |
| Forge CPU dependency check | An unconstrained legacy install selected ONNX 1.23.2, which failed to import with Forge's protobuf 4.25.9. After the two preprocessor pins, ONNX and ReportLab imported. One upstream metadata conflict persists between Gradio 4.40.0's Pillow <11 declaration and Forge's Pillow 12.3.0 pin. | `forge-extension-pins.log`, `forge-pip-check.log` |
| Pinned detail networks | MoSR loaded 208 state tensors and made a finite 256² CPU image in 0.616 s from a 128² bunker crop. The real SeedVR2 CLI imported and selected the FP8 DiT and SDPA with the device probe mocked. | `mosr-cpu.png`, `mosr-cpu.log`, `seed-import.log` |
| Detail and installer tests | 14 detail tests and all 13 ROCm installer tests passed, including both HIP and NVIDIA Forge recipes. | `detail-tests-final.log`, `rocm-install-tests.log` |
| Linux bake and Omni worker tests | 283 passed, 2 failed, 6 skipped, 6 real-asset cases deselected. | `bake-tests.log` |
| Hub tests | Initial focused suites had 20 passes and 132 skips. Several upstream hub test modules have Windows-only markers. | `hub-tests.log` |

The CPU integration test sent the real 300,422-triangle `projects/rocm-test/bunker-1536/mesh/mesh.glb` through model import, retopo, Projection, and all three export routes. Its scratch hub registered the prepared imesh venv from the pinned Linux wheels and used Phase 2's device-detection fixture. The CPU control ran these stages without a GPU. The test requested one 2k retopo variant and a 1024² Good bake, including AO.

| Measurement | Value |
|---|---:|
| Retopo job wall, including HTTP polling | 2.01 s |
| Projection job wall, including HTTP polling | 8.02 s |
| Projection worker bake | 6.92 s |
| Low-poly output | 2,138 polygons, 3,801 triangles |
| Atlas coverage / ray miss fraction | 61.17% / 0.0150% |
| Exported GLB / FBX / OBJ bytes | 2,231,184 / 2,170,748 / 340,843 |

The GLB export matched the persisted bake byte for byte and contained an embedded base-colour material. Expanding the maps and running the upstream Omni worker's cameras produced the four views. Stats, exports and renders are in `cpu-u8qwv7dr/result.json`, `cpu-u8qwv7dr/exports/Bunker/Bunker/` and `cpu-u8qwv7dr/bunker-projection.png`.

A second scratch hub repeated retopo, Projection and all three exports. Its bake took 5.72 s and covered 57.73% of the atlas, with 0.0342% ray misses. The integration test checks each exported GLB against its own bake. Run details are in `cpu-d48__6vo/result.json`. To repeat the CPU control from the repository root, run `flock /home/ryan/spellcast3d-rocm/.gpu.lock code/venvs/pixal3d/bin/python rocm-tests/tools/texturing_hub.py cpu`.

**Open bake-suite discrepancy.** The displaced-sphere fixture with UV repacking off fails in both Mikk and per-vertex tangent modes. Both found 4 of 11,150 edge-ring texels exceeding 24 colour levels. Zero of 698,167 interior texels exceeded tolerance, and neither case had a gross normal error. These tests exercise the unmodified CPU baker. The bunker run returned zero job errors and warnings. The cause of the fixture discrepancy is open.

## SeedVR2 first-figure timing

The host's first `enlarge` took **139.92 s** for a 320² input, 640² output. The detail process including startup took 146.45 s. The phase boundaries in `engines.bRuWV5/detailed/detailed.log` localize 122.30 s to the VAE.

| Interval | Seconds | Evidence |
|---|---:|---|
| VAE encode, including materialization | 37.43 | Start of Phase 1 to start of Phase 2 |
| DiT, including materialization | 3.64 | One diffusion step took 2.25 s. 31 of 32 blocks stayed resident. |
| VAE decode, including allocation | 84.87 | Start of Phase 3 to start of Phase 4 |
| Weight read-ahead | 1.7 | Overlapped encoding, 3.6 GiB |

The runner used the upstream SDPA default and 512-pixel VAE tiles with 64-pixel overlaps. At 640² this produced four spatial shapes per VAE pass, 512×512, 512×192, 192×512 and 192×192. The installed MIOpen FindDb contains BF16 channels-first VAE convolution records for all four shapes. The worker's `half: false` is a constant on its SeedVR2 wrapper. The actual VAE convolutions used BF16. The runner's torch.compile flags were off.

MIOpen reported a missing system FindDb for gfx1201. Its user solver database recorded 1,523 ms for a naive candidate versus 5.07 ms for GEMM on one 256-channel 512² 3×3 convolution. Isolating the MIOpen user database and kernel cache reproduced the first-figure delay in a separate worker process.

| 640² test output | First figure (s) | Same worker repeat (s) | Mean RGB difference vs existing on figure, levels / 255 |
|---|---:|---:|---:|
| Existing user caches | 9.84 | 1.93 | 0 |
| Empty caches, original mode | 144.55 | 1.88 | 0.41978 |
| Empty caches, FAST | 13.89 | 1.92 | 0.00489 |

**FAST removed 130.66 s from first use** with equivalent repeat throughput. Across the whole FAST image 99.684% of channel values were identical to the existing-cache output, mean error was 0.00322 levels, p99 was zero and the largest difference was four levels. No trial emitted the CK loader warning after the plugin path fix. The empty FAST trial populated the compiled-kernel cache and wrote no solver records. The test isolates the cost of MIOpen’s first-use solver search, including its extra compilation. It does not apportion timing between individual compiler and benchmark calls. No matching SeedVR2 CUDA timing is available.

The dedicated ROCm detail worker now defaults to `MIOPEN_FIND_MODE=FAST` before importing torch. MIOpen reuses entries it already has and selects a solver in immediate mode for missing shapes. The real bunker had four different **output** figure sizes, which explains why prewarming just a square 640² image left it exposed to further searches. FAST handles those shape changes without a distributed per-device database. A first process can still pay for weight loading and compilation of the selected kernels. Explicit user overrides are honoured. [AMD MIOpen find modes](https://rocm.docs.amd.com/projects/MIOpen/en/docs-7.2.4/how-to/find-and-immediate.html)

## Full-size detail replay

The manager ran the production worker on the two saved bunker sheets at the hub’s original 0.25 detail boldness. Both processes logged all eight figures. The first started with empty MIOpen user and kernel caches. The second started a new worker with those caches populated. The full batch, including the MoSR check and output comparisons, took **134.34 s** under a 20 GiB memory cap and exited 0.

| Output | Cold / warm enlargement (s) | Foreground pixels | RGB error, mean / p99 / max (8-bit levels) |
|---|---:|---:|---:|
| SeedVR2 sheet 1, six side views, 4096² | 43.64 / 38.38 | 8,732,168 | 0.108 / 1 / 14 |
| SeedVR2 sheet 2, top and bottom, 3328² | 15.64 / 15.26 | 4,537,448 | 0.262 / 1 / 9 |
| MoSR, 640², one pass after SeedVR2 | 3.29 | 262,144 | 0.070 / 1 / 3 |

**Cold start added 5.64 s across both sheets** (59.28 s cold, 53.64 s warm). The cold and warm PNGs matched by SHA-256 for each sheet. Against the earlier outputs from the original solver mode, at least 99% of foreground channel values were within one level for each of the three comparisons. All passed the prespecified bounds of mean ≤1 and p99 ≤5. These timings measure the worker’s `enlarge` calls. The 235.9 s recorded by the earlier hub run also included loading the worker and recomposing the high-poly texture. End-to-end hub wall time after the FAST change was not measured.

The production results and images are in `projects/gpu-jobs/texturing/detail-sheets-af83cwn_/`. The 640² solver comparison is in `projects/gpu-jobs/texturing/seedvr2-timing-5sgnuu7s/`. All 17 focused CPU detail/import tests passed. The following command produced the host measurements.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python /home/ryan/spellcast3d-rocm/rocm-tests/tools/texturing_gpu.py detail-sheets --hub-run /home/ryan/spellcast3d-rocm/projects/gpu-jobs/texturing/texture.T8kuCL --mosr-baseline /home/ryan/spellcast3d-rocm/projects/gpu-jobs/texturing/engines.bRuWV5/upscaled
```

## Host verification

The first GPU runs used the following scratch directories under `projects/gpu-jobs/texturing/`.

| Run | Measured result | Artifacts |
|---|---|---|
| HIP wheels and detail | 4.78 s total to rebake the bunker and render four views. Atlas 4096², 10,832,891 covered texels, mean absolute error 0.000336 on the 0–255 scale. MoSR enlarged the reference in 6.72 s and SeedVR2 in 139.92 s. | `engines.bRuWV5/{bunker,upscaled,detailed}/` |
| Forge | The top-level installer verified ROCm in the prepared venv in 5 s. The hub's 512² txt2img and img2img jobs finished in 30.11 s and 1.01 s. Both images passed the checks and the Forge log selected PyTorch cross-attention. The wrapper then exited 127 because the host lacked `rg`. The manager changed its log checks to GNU grep. | `forge.wsflOA/{result.json,txt2img.png,img2img.png}` |
| Omni-Texture | Qwen loaded Turbo on ROCm0 and reported the albedo add-on ready. The first painting request failed to decode `mesh/import_001/bunker.glb` as an example image. The saved prop had the correct chosen PNG. | `texture.wL7wFA/{result.json,code/logs/qwen.log}` |

The cause was in `projects.made_from_one_picture()` and `adapters/omnitexture.own_views()`. A generated mesh's source can name its input picture. An imported mesh's source names the uploaded 3D file for material remapping. The fix preserves that import record and uses the prop's current pictures, including when a previous generated mesh left files in `mesh/views/`. Three regression cases cover current and legacy import records. The hub driver also verifies the uploaded PNG bytes and the recorded picture 2 of each painting request.

The corrected CPU replay used the real scratch hub, two sheets at the default camera settings, eight projected views, detail recomposition, retopo, Projection, and GLB/FBX/OBJ export. Only the Qwen painting/albedo and SeedVR2 network outputs were substituted. Both sheet requests decoded `images/upload_001.png` and the exported GLB matched the bake made from `ot_002/omnitexture.glb`. All three jobs returned zero errors and warnings. Evidence is in `cpu-replay-1ej5cdqr/result.json` and `cpu-replay-1ej5cdqr/code/logs/qwen.log`.

Invoke each command under the shared lock. The wrapper makes a fresh directory per attempt under `projects/gpu-jobs/texturing/` and tees the console to its `host.log`. A failure exits nonzero and preserves per-tool logs. Each hub uses scratch installation state and projects. The Forge job also invokes the production `code/install.py --only forge --yes` on the prepared, dedicated Forge venv, checks the recorded state, and writes `forge-install.log`. Installation starting from an empty venv through that entry point remains unverified.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/texturing_job.sh engines
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/texturing_job.sh forge
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/texturing_job.sh texture
```

## Parity and integration

All requested stages ran on the AMD workstation with Spellcast’s selected models and upstream CPU bake. The saved inputs confirm downstream colour parity. Direct NVIDIA speed and generated-pixel comparisons for the same Forge, Qwen Omni-Texture and detail jobs remain unavailable. The Forge host check covered an artist-supplied SDXL-Turbo checkpoint in a prepared venv. The two displaced-sphere bake-fixture failures above remain open.

The manager should include the Forge hunks in `code/spellcast/gpu.py`, `code/spellcast/install/components.py` and `code/tests/test_rocm_install.py` during integration. All three have simultaneous edits for other stages. The manager also owns the superproject pointer to `code/forge`.
