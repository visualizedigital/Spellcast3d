# Texturing on the RX 9070 XT

Reviewed 2026-12-01. **Forge image generation, both detail networks and the 4096² UV rebake passed on the RX 9070 XT.** The first full GPU painting run exposed an imported-model reference bug. A corrected CPU replay reached all three exports. A real painted GPU export is pending. The CPU render at `projects/gpu-jobs/texturing/cpu-u8qwv7dr/bunker-projection.png` shows the original bunker colours.

## Which engine does the work

| Stage | Production engine | Model or operation |
|---|---|---|
| Images when configured for Forge | Forge Neo, separate torch venv, A1111 REST API | Artist's checkpoint, optional LoRAs, VAE and encoders. Forge installs no image checkpoint. |
| Pixal3D's 3D-stage texture bake | Pixal3D venv on the GPU | nvdiffrast rasterizes UVs and interpolates positions, CuMesh maps them to the source surface, flex_gemm samples decoded material voxels. Its PBR renderer also uses nvdiffrec_render for lighting. |
| Omni-Texture | Qwen-Image 2.1 through stable-diffusion.cpp, plus an imesh CPU worker | Eight camera views by default. Qwen paints the sheets. Spellcast's Marigold albedo LoRA, conditioning and VAE remove lighting. The CPU worker uses Embree for visibility and composes the new texture. |
| Omni-Texture, Upscaled | Pixal3D's torch venv | 4xNomos2_hq_mosr. The worker retains a 2× image. |
| Omni-Texture, Detailed | Pixal3D's torch venv | ByteDance SeedVR2-3B FP8 checkpoint, FP16 VAE, pinned numz runner. One-step diffusion, SDPA, per-figure inference and 2× output. |
| Projection and export | Instant Meshes venv, CPU on both platforms | NumPy UV rasterization, Embree high-to-low rays, normal/material/AO maps and GLB/FBX/OBJ encoding. No neural weights. |

The selected Images backend determines whether Omni-Texture is available. The integration driver opens a scratch hub for Forge and another configured for Qwen. Qwen uses the Turbo unless the prop has explicitly selected Full. The host job requests Turbo, requires the albedo pass, runs Detailed, and checks that Projection actually uses the resulting Omni-Texture as its high poly.

The production paths are `adapters/forge.py`, `adapters/omnitexture.py`, `adapters/omnitexture_detail.py`, `adapters/projection.py` and `launchers/bake_worker.py:91` under `code/spellcast/`. The GPU atlas bake is in `launchers/pixal3d_glb.py:924`. The separate HIP test rebakes a GLB's base colour onto its UVs with nvdiffrast and nvdiffrec_render, checks covered texels against the source atlas, and renders four views. Adding a GPU renderer to the production Projection stage would require a different engine and GPU scheduling for the CPU-only Instant Meshes tool. This port retains its upstream bake.

## Source changes

| Source | Change |
|---|---|
| `code/spellcast/gpu.py`, `forge_supported()` | Admits Linux gfx1201 in both the installer and Forge adapter. This shared file is the one necessary runtime edit outside the named components. |
| `code/spellcast/install/components.py`, `Forge` | Uses TheRock alongside PyPI, constrains nested pip installs to the ROCm torch ABI and verifies the loaded torch is HIP. On AMD, supplies ONNX 1.19.1 and ReportLab 4.5.1 for the legacy preprocessor requirements. |
| Forge `modules/launch_utils.py:349` | Skips the CUDA wheel installers for xformers, Sage, flash-attn, Nunchaku and ONNX Runtime GPU, and skips NVML on ROCm. |
| Forge `backend/memory_management.py:210` | Uses torch SDPA on AMD with its math fallback, bypasses CUDA attention imports and NVML, and checks BF16 through the ROCm frontend. The upstream sliced VAE attention path remains available. |
| Forge `modules/errors.py:100` and `extensions-builtin/sd_forge_radial/lib_radial/attn_mask.py:7` | Checks ROCm's torch version independently of NVIDIA SM numbers and skips the optional CUDA-only sparse radial kernel on HIP. |
| Forge `modules_forge/initialization.py:41` | Handles a saved `--cuda-malloc` flag on the ROCm startup branch. This avoids enabling the CUDA async allocator through an NVIDIA-only detection script. |
| `code/spellcast/launchers/detail_worker.py:43` and `half_precision()` | Selects the native allocator before torch or the SeedVR2 CLI is imported on ROCm, respects an existing allocator setting, and selects FP16 for MoSR without an NVIDIA capability query. |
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

MIOpen reported a missing system FindDb for gfx1201. Its user solver database recorded expensive benchmarks alongside much faster GEMM choices. A 256-channel 512² 3×3 convolution recorded 1,523 ms for the naive candidate and 5.07 ms for GEMM. The kernel cache was written during the run. This implicates first-use solver benchmarking and compilation. Their exact share awaits a warm measurement. The available RTX 4090 parity logs cover Pixal3D and Hi3D and provide no matching SeedVR2 time. [AMD MIOpen 3.5.1 find modes](https://rocm.docs.amd.com/projects/MIOpen/en/docs-7.2.4/how-to/find-and-immediate.html)

The log also identified a packaging issue. TheRock's runtime has only the versioned CK grouped-convolution library. The venv's development SDK has the unversioned name MIOpen requests. `code/spellcast/launchers/detail_worker.py` now supplies that directory through `MIOPEN_CK_LIB_PATH` when present on ROCm and respects an existing setting. The venv successfully loaded the exact library name in the sandbox. Its contribution to GPU speed is unmeasured.

The timing command runs the identical figure twice per worker with the existing cache, fresh MIOpen caches, and fresh caches in MIOpen's FAST find mode. The latter two use different private directories. Per-trial images, worker logs, cache inventories, pixel differences and reply times go into `projects/gpu-jobs/texturing/seedvr2-timing-*/`. FAST is experimental in this test. The production worker uses the installed default. Estimate 3–12 minutes.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python /home/ryan/spellcast3d-rocm/rocm-tests/tools/texturing_gpu.py seedvr2-timing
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

| Run | What must pass | Estimated time |
|---|---|---|
| `engines` | Both HIP wheels on the real bunker in an 8 GiB analysis scope, a checked UV rebake and four renders, plus independent real 2× MoSR and SeedVR2 worker outputs. | 2–8 min |
| `forge` | The Forge venv computes SDPA on gfx1201 and passes the production installer. The hub renders distinct 512² txt2img and img2img pictures from the same scratch checkpoint. Its Forge log must select PyTorch cross-attention. | 2–10 min |
| `texture` | The hub paints the bunker through Qwen Turbo and albedo, applies SeedVR2, bakes the result and exports all formats. Checks the active source mesh and saves separate Omni-Texture and exported renders. | 10–45 min |

The Qwen worker's HIP library is present at `code/venvs/qwen/sdcpp/hip/libstable-diffusion.so`. The outstanding hub run is `texture`. The scoped GPU commands need the host.

The manager should include the Forge hunks in `code/spellcast/gpu.py`, `code/spellcast/install/components.py` and `code/tests/test_rocm_install.py` during integration. All three have simultaneous edits for other stages. The manager also owns the superproject pointer to `code/forge`.
