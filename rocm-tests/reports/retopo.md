# Retopology on the RX 9070 XT

Reviewed 2026-12-01. Instant Meshes, LATO.2 and TriFlow installed and completed direct launcher requests and hub jobs on the bunker. All **92 native numerical checks** passed on gfx1201. Output quality differed substantially. Instant Meshes produced mostly quads, LATO.2 lost the front door at seed 42 with both production and reference convolution, and retained it at the hub default seed 0. The RX 9070 XT matches the RTX 4090 and RTX 30-series BF16 precision policy. TriFlow preserved the door and side openings at roughly three times the requested face count.

## ▌ Bunker results

The source was `projects/rocm-test/bunker-1536/mesh/mesh.glb`. Each tool received a fresh import and the hub's 1k-vertex variant. Both learned tools used seed 42 and SDPA. The hub returned a UV-mapped OBJ for each job, and the served bytes matched the file on disk. All jobs finished and their private ports closed.

| Mesh | Vertices | Triangles | Quads |
|---|---:|---:|---:|
| Source GLB | 181,011 | 300,422 | 0 |
| Instant Meshes | 993 | 279 | 838 |
| LATO.2 | 1,542 | 3,130 | 0 |
| TriFlow | 4,842 | 6,118 | 0 |

| Source | Instant Meshes | LATO.2 | TriFlow |
|---|---|---|---|
| [![Bunker with a closed front door and narrow side openings](retopo/source.png)](retopo/source.png) | [![Mostly quads with a simplified roof and recessed door](retopo/imesh-hub.png)](retopo/imesh-hub.png) | [![Triangulated bunker with a large gap in the front wall](retopo/lato2-hub.png)](retopo/lato2-hub.png) | [![Triangulated bunker retaining the front door, hinges and side openings](retopo/triflow-hub.png)](retopo/triflow-hub.png) |

- **Instant Meshes** retained the roof silhouette, door recess and horizontal side openings. The roof and door hardware were simplified. Of 1,117 final polygons, 838 were quads (75.0%). The direct solve produced 1,003 vertices, 285 triangles and 843 quads. The CPU solver ran with four threads and its default nondeterministic setting.
- **LATO.2** left a visible gap through the front door and adjacent wall in both renders. Both calls returned 1,542 vertices and 3,130 triangles. The launcher estimated 22.81% of its prepared high-poly surface lay more than one vertex spacing from the output. Its normal 5% threshold triggered the warning on the hub variant. The model conditions on the requested density, placed 1,535 vertices, and the topology pass closed 43 small holes. The CUDA launcher's own reference records comparable losses on some props, including a sword blade at 40–48%. The paired experiment below reproduces this loss with independent convolution and attention. See `code/spellcast/launchers/lato2_faces.py:230` and `lato2_server.py:475` in the same directory.
- **TriFlow** retained the clearest door outline, hinge detail and side openings in this camera view. The direct OBJ had 4,841 vertices and 6,118 triangles. The separate hub inference produced 4,844 vertices and 6,120 triangles before UV unwrap. The final OBJ had 4,842 and 6,118 respectively. The variant's over-budget warning refers to the raw solve. With a 2,000-face target, QEM threshold 12 and quad-ratio conditioning of 0.95, Spellcast's CUDA path also writes triangles and allows the simplifier to exceed the target. The launcher's measured frame error was 0.07% on each call. See `code/spellcast/adapters/triflow.py:1` and `code/spellcast/launchers/triflow_server.py:425`.

The source and all six output renders were inspected at the same camera and scale. These are geometry renders. The low-poly wire overlay shows polygon edges. The two learned-tool warnings are stored in the variant stats shown by the retopology UI, even though the job-level error and warning dictionaries were empty.

---

## ▌ Bunker door attribution

**Keep the BF16 default on ROCm.** The seed-42 bunker lost the door with production convolution, independent convolution, and independent convolution plus explicit attention. Two native runs reproduced the archived OBJ byte for byte. The hub default seed 0 produced a continuous front panel with either convolution. This is reproducible seed sensitivity in Spellcast’s pinned LATO.2 pipeline. Same-input CUDA geometry on an RTX remains unmeasured.

### Precision selected by the hub

1. `Lato2Adapter.launch_spec()` passes `--low-vram` and leaves `--precision` at the launcher's `auto` default. The per-prop request specifies the vertex target and seed. The hub defaults `lato2_seed` to 0. [Hub launch and request](../../code/spellcast/adapters/lato2.py#L86) · [Project defaults](../../code/spellcast/projects.py#L181)
2. On the original CUDA revision `1fab2d3`, `choose_precision("auto", capability)` selects BF16 at SM 8.0 and above, FP16 at SM 7.x, and FP32 below SM 7.0. The pure selector returned BF16 for the RTX 4090 (8.9) and GeForce RTX 30 series (8.6) in both the CUDA revision and the port. The HIP branch explicitly selects BF16 for `auto`. CUDA can use installed FlashAttention on these RTX cards, with SDPA as fallback. HIP uses the SDPA shim. [CUDA selector](https://github.com/IgorAherne/Spellcast3d/blob/1fab2d33e76c64d8fd351e33a55bcca8ed60ddac/code/spellcast/launchers/lato2_server.py#L245-L262) · [HIP dispatch](../../code/spellcast/launchers/lato2_server.py#L860) · [NVIDIA capability table](https://developer.nvidia.com/cuda/gpus)
3. BF16 describes mixed precision. The vertex flow and vertex decoder run under autocast, as does the topology VAE’s edge scoring. The topology flow samples in FP32 outside autocast. Both production paths enable TF32 where supported. Under AMP, the port mirrors native spconv’s FP16 input rounding for the spatial convolutions. The experiment’s full-precision controls used FP32 with TF32 disabled. [Launcher stages](../../code/spellcast/launchers/lato2_server.py#L398) · [Sparse convolution precision](../../code/lato2/modules/sparse/conv/conv_flex_gemm.py#L28) · [Pinned model inference](../../code/lato2/scripts/e2e_inference.py#L268)

### What the renders and measurements show

All 12 requests targeted 1,000 vertices. **Door gap** is the percentage of the 3,337 source foreground pixels in a fixed door rectangle that became background. **Source uncovered** uses a fixed distance of `sqrt(original_surface_area / 1000)` and identical source samples for all variants of each prop. **Launcher uncovered** uses the prepared mesh and its area divided by the actual output vertex count under the square root. This last column drives Spellcast’s warning. [Same-camera renders, before and after cleanup](retopo/lato2-door-comparison.png) · [Coverage calculation](../tools/lato2_door.py#L346)

| Prop, seed and inference path | Final door gap (%) | Source uncovered (%) | Launcher uncovered (%) |
|---|---:|---:|---:|
| Bunker 42, BF16 native and repeat | 99.82 | 20.845 | 22.81 |
| Bunker 42, BF16 reference convolution | 100.00 | 21.078 | 23.19 |
| Bunker 42, BF16 reference + explicit attention | 99.82 | 21.300 | 23.77 |
| Bunker 42, BF16 native, preparation off | 0.00 | 26.808 | 29.67 |
| Bunker 42, FP32 native / reference / reference + explicit attention | 0.00 | 20.830 | 22.33 |
| Bunker 0, BF16 native | 0.00 | 1.070 | 0.00 |
| Bunker 0, BF16 reference convolution | 0.00 | 1.220 | 0.00 |
| Barn 42, BF16 native | — | 37.907 | 45.47 |
| Barn 42, BF16 reference convolution | — | 40.823 | 47.28 |

- **Bunker, BF16 seed 42.** Preparation left the door intact. All 216 front-surface probes lay within the fixed distance of an active voxel centre. After vertex placement, 41.20% were farther than that distance from any predicted vertex in each of the three prepared BF16 paths. The raw faces already had the doorway-sized gap. Final cleanup left it open. The GPU conditioning image matched the CPU rendering pixel for pixel.
- **Bunker, FP32 seed 42.** All three paths had a 100% door gap in the raw faces. Spellcast’s final hole closure spanned the doorway with coarse triangles, taking the gap to 0% while leaving a visible breach in the left wall. All three runs closed 48 loops across the mesh, ended at 1,553 vertices and 3,198 faces, and produced byte-identical final PNGs from this camera. The OBJ hashes differ. FP32 restored coverage at the doorway while the original door detail and 20.830% of the source surface were still missing. [Hole closure](../../code/spellcast/launchers/lato2_faces.py#L344)
- **Bunker, seed and preparation.** At BF16 seed 0, both sets of raw faces already covered the door. The request seed controls preparation sampling as well as the flows. The prepared-mesh and conditioning-image hashes differed between seeds, so the seed comparison applies to the whole request. Turning preparation off at seed 42 also covered the door but worsened whole-mesh coverage. [Seeded preparation](../../code/spellcast/launchers/lato2_prepare.py#L126)
- **Barn, BF16 seed 42.** Preparation passed the mesh through as supplied. The source shows a continuous pitched roof and front wall. Both raw outputs already lack much of each and consist largely of disconnected strips. Fixed-distance loss increased from 32.572% to 37.907% during native cleanup and from 33.620% to 40.823% during reference cleanup. The two paths dropped 281 and 429 small-island faces respectively. The barn was tested at one seed.

### How unusual is the loss?

Spellcast warns when **more than 5%** of the prepared surface lies over one output-vertex spacing away and suggests changing the seed. The CUDA launcher’s RTX 3060 measurements recorded 0–1.6% on good meshes, 10% for a missing ogre neck, 13% for a lantern side and 40–48% for a sword blade. The FP32 bunker’s 22.33% and the barn’s 45.47–47.28% are severe failures on that same warning scale. The CUDA measurements establish precedent for losses this large on difficult props. These two inputs cannot establish how frequently they occur on buildings. [Warning threshold](../../code/spellcast/launchers/lato2_server.py#L475) · [CUDA reference measurements](../../code/spellcast/launchers/lato2_faces.py#L230)

The upstream README warns about holes and incorrect connectivity. The paper explains that the topology stage cannot correct errors in the generated vertex positions. In issue 7 the maintainer also identifies an apparent-hole case caused by upstream face winding and backface culling. Spellcast’s comparison renderer draws both sides, and the source-to-surface distances independently confirm geometric loss here. The upstream sources give no expected percentage for this coverage metric on these props. [Upstream notes](https://github.com/LoHhhha/LATO.2#notes) · [Paper limitations](https://arxiv.org/html/2607.10623v1#S5) · [Maintainer’s reply in issue 7](https://github.com/LoHhhha/LATO.2/issues/7#issuecomment-7150736638)

### Controls and reproduction

The 2026-12-01 host batch passed BF16, FP32 and analysis in about 12 minutes, from 18:02:42 to 18:14:41 Pacific. The host used the shared GPU lock and a 24 GiB RAM cap, with CPU mesh analysis capped at 8 GiB. Per-request times include instrumentation. The BF16 native repeat took 24.36 s, the BF16 reference took 29.43 s on bunker 42, and its FP32 controls took 115.43–143.18 s. [Host script](../tools/lato2_door.sh)

- The experiment called the hub handler’s inference method with the pinned weights and the original hub-imported bunker (SHA-256 `5c5739b051f72b5176e53538176b393adae0caf0d76a81df5694fb993a00b3c3`). Each native/reference pair had identical prepared geometry, pre-decoder latent and RNG state even before replay. Attention controls generated their own latents. [Experiment driver](../tools/lato2_door.py)
- The reference evaluated zero-padded dense convolution patches at each active site in FP64 and applied the original input/output rounding. On CPU it matched literal dense `conv3d` on all 54 layer/precision checks with zero measured relative L2 error. On the real seed-42 bunker activations the worst relative L2 errors across 10 inference calls were 4.14 × 10⁻⁴ for BF16 and 1.56 × 10⁻⁶ for FP32. The CPU synthetic replay and attention checks are in `projects/gpu-jobs/retopo/door-{oracle,replay}-cpu.log`. [Independent reference](../tools/lato2_oracle.py)
- Per-case OBJs, timings, layer traces, full-size stage renders and `comparison.json` are in `projects/gpu-jobs/retopo/door.2nBaVuxg/`. The archived comparison sheet is an exact copy of that attempt’s `comparison.png`. [Paired measurements](../../projects/gpu-jobs/retopo/door.2nBaVuxg/comparison.json) · [Comparison sheet](retopo/lato2-door-comparison.png)

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p RuntimeMaxSec=20min /bin/bash /home/ryan/spellcast3d-rocm/rocm-tests/tools/lato2_door.sh > /home/ryan/spellcast3d-rocm/projects/gpu-jobs/retopo/door-host.log 2>&1
```

---

## ▌ Manifoldness

Every measured mesh was open, including the input. Each had zero winding conflicts across edges incident to exactly two faces. Counts below weld vertices with exactly equal positions to avoid treating UV seams as openings. The two numbers in the last column count nonmanifold edges and vertices respectively. A vertex with disconnected polygon fans counts even when none of its edges has more than two incident faces.

| Mesh | Connected components | Boundary edges | Nonmanifold edges / vertices |
|---|---:|---:|---:|
| Source | 217 | 4,792 | 124 / 189 |
| Instant Meshes direct | 3 | 28 | 4 / 8 |
| Instant Meshes hub | 3 | 21 | 4 / 7 |
| LATO.2 direct | 1 | 64 | 0 / 48 |
| LATO.2 hub | 1 | 64 | 0 / 48 |
| TriFlow direct | 80 | 3,429 | 1 / 3 |
| TriFlow hub | 79 | 3,435 | 2 / 5 |

The unwelded source has 1,280 components and 60,192 boundary edges. Instant Meshes' hub OBJ has two nonmanifold edges and three nonmanifold vertices by index, rising to four and seven after welding coincident positions. The learned tools' indexed and exact-welded measurements agree for each file. All polygon counts precede triangulation. No output had an n-gon or a zero-length index edge.

TriFlow's own input cleanup welds and removes duplicate and degenerate faces before inference. Its input report was 300,352 faces and 4,820 boundary edges. Its note compares raw output to that cleaned input. Boundary counts do not establish that every opening occupies the same location. LATO.2's zero nonmanifold-edge count likewise coexists with a missing door and 48 nonmanifold vertices. [Topology measurement code](../tools/retopo_mesh.py)

---

## ▌ Timing and memory

The host batch ran on WSL2, `gfx1201`, with torch `2.11.0+rocm7.13.0a20260425`. Host timestamps span 17:24:18–17:34:32 Pacific. GPU commands shared one lock. The batch RAM cap was 24 GiB and the separate topology scope used 8 GiB, both with swap disabled.

| Tool | Direct request wall (s) | Subsequent hub job wall (s) | Hub variant processing (s) |
|---|---:|---:|---:|
| Instant Meshes on CPU | 1.46 | 2.01 | 1.15 |
| LATO.2 on GPU | 45.06 | 25.09 | 24.10 |
| TriFlow on GPU | 242.52 | 31.11 | 30.40 |

Direct and hub timings exclude server startup. The neural tools first ran their numerical sweep, then processed the direct and hub requests in the same server process per tool. The hub jobs include the CPU UV unwrap (0.49 s for LATO.2, 0.55 s for TriFlow). A fresh install's first job and separate warm-process startups were not timed independently.

- **LATO.2** loaded its seven networks on the card in 10 s with BF16 autocast and low-VRAM mode off. The decode stage fell from 16.42 s to 0.67 s. Torch logged recoverable hipBLASLt unsupported-shape warnings and selected its alternate GEMM path. Both requests finished with matching topology and coverage.
- **TriFlow** reported peak torch-reserved memory of 2,852 MiB direct and 2,594 MiB on the hub inference, including 2,442 and 2,349 MiB of allocated tensors respectively. The three checkpoints were read at startup and served from RAM on both requests. These figures cover torch allocations. Whole-card VRAM in use was unavailable under WSL.
- **Linux RAM telemetry** in this batch reported end-of-request RSS (4,493 and 4,663 MiB) under a peak label. The launcher now reads the Linux process-lifetime RSS high-water mark with `getrusage(RUSAGE_SELF)`. A CPU allocation/release check and regression test verified the fix. Historical peak RAM cannot be recovered from these snapshots. See `code/spellcast/launchers/triflow_server.py:647`.

The flex_gemm profiles persisted four production shape/bucket combinations for LATO.2 (log₂ rows 13) and 20 for TriFlow (11, 13, 15, 16, 17 and 18), excluding the numerical sweep's small bucket. The first-to-second timing difference includes compilation, tuning and other initialization. Retopology-specific install-time warm-up remains a performance follow-up. The measured cache inputs are in the host attempt directory.

---

## ▌ Numerical agreement and pinned models

Strict loading succeeded for each full checkpoint used in the comparison. The test used two batches with gaps and shuffled active coordinates, checked sparse coordinate identity, layout and output dtype, and compared all checkpoint convolution weights against float64 dense `conv3d` with the original precision policy. The CPU run used the wheel's explicit GEMM and torch neighbour builder. The GPU run used the native HIP neighbour builder and Triton kernels. [Layer test](../tools/retopo_layers.py)

| Checkpoint and precision | Checks on each device | Worst CPU relative L2 | Worst GPU relative L2 |
|---|---:|---:|---:|
| LATO.2 vertex VAE, BF16 / FP16 / FP32 | 54 (18 layers × 3) | 6.320e-5 | 5.110e-5 |
| TriFlow TRELLIS flow, FP32 under FP16 autocast | 8 | 3.418e-7 | 6.885e-7 |
| TriFlow Direct3D-S2 SDF VAE, FP16 | 15 | 1.614e-5 | 2.924e-5 |
| TriFlow Direct3D-S2 NVV VAE, FP16 | 15 | 1.273e-5 | 3.194e-5 |

All ten weight files matched their pinned SHA-256 hashes. LATO.2 used its original six checkpoints and DINOv2 ViT-L/14 register weights. TriFlow used its flow and both VAE checkpoints through the installer's hard links.

| Source | Files | Bytes | Revision |
|---|---:|---:|---|
| LATO.2 and DINOv2 weights | 7 | 4,790,003,491 | LATO.2 HF `a91090e8`, DINOv2 per `install/models.py` |
| DINOv2 source | 203 | 3,956,490 | `7764ea0f`, tree digest verified |
| TriFlow weights | 3 | 1,318,894,664 | TriFlow HF `e3403f35` |

The host installer verified HIP torch, the existing `flex_gemm` and LATO.2 `o_voxel` wheels, and the pinned CPU wheels used by Instant Meshes/xatlas and TriFlow/pyfqmr. Scratch venvs and models had been prepared beforehand. `pip check` passed for Instant Meshes. It lists three unused `o_voxel` dependencies for LATO.2 and the deliberately omitted test/optional dependencies of `rootpath` and `meshiki` for TriFlow. Both production inference paths passed.

---

## ▌ Reproduction and handoff

The recorded attempt is `projects/gpu-jobs/retopo/host.jN3D9anv/`. Each tool JSON records the request results, timings, stats and served OBJ hash. Its `topology/` folder holds all seven PNG/JSON pairs. The per-layer results, flex_gemm profiles and launcher logs are alongside them. The pinned model sizes and hashes were checked separately in `projects/gpu-jobs/retopo/models.log`. The host ran this command.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p RuntimeMaxSec=3h /bin/bash /home/ryan/spellcast3d-rocm/projects/gpu-jobs/retopo/run-host.sh > /home/ryan/spellcast3d-rocm/projects/gpu-jobs/retopo/host.log 2>&1
```

| Repository | Files or paths | Work |
|---|---|---|
| LATO.2 `7b9e8ba` | `modules/sparse/{__init__.py,basic.py,conv/__init__.py,conv/conv_flex_gemm.py}` | Preserve spconv weights, coordinates and AMP while dispatching to flex_gemm |
| TriFlow `cfd3fdb` | `triflow/models/rocm_sparse.py`, `triflow/datasets/mesh.py`, `CHANGES.md` | Preserve both nested libraries' checkpoint layouts, defer debug rendering, record both changes under ADPNCL |
| Instant Meshes | Existing CPU build and launcher | Verified direct and hub |
| Superproject `be29433` and manager-owned integration | `code/spellcast/{gpu.py,adapters/triflow.py,install/components.py,install/preflight.py,launchers/attn_shim.py,launchers/lato2_server.py,launchers/triflow_server.py}` | GPU support gate, ROCm installs, SDPA and sparse dispatch |
| Superproject validation | `code/tests/{test_retopo_install.py,test_rocm_install.py,test_rocm_retopo.py,test_triflow_launcher.py}`, `rocm-tests/tools/{retopo_layers.py,retopo_mesh.py}` | Installer, launcher, byte identity, dense validation and polygon analysis |
| Host review | `code/spellcast/launchers/triflow_server.py`, `code/tests/test_triflow_launcher.py`, this report and its four PNGs in `rocm-tests/reports/retopo/` | Correct Linux peak RSS, pin the release audit to the committed port, archive the visual evidence |

The recursive byte audit found zero differences from `cfd3fdb` and verified all four nested Git revisions. The exact pytest check also passed from a release-style tree using the pinned fallback and the real committed checkout. The shared checkout suites recorded **133 passed, 93 skipped, 1 failed**. The sole failure is the parent gitlink assertion. Superproject `HEAD` still points to `5cf7f00`. The manager owns the gitlink update and the four shared integration files. See `projects/gpu-jobs/retopo/pytest-host-review.log` and `projects/gpu-jobs/retopo/identity-{source,release,after-commit}.log`.

The direct and hub runs verified all three tools on the bunker. The LATO.2 attribution batch also measured the barn on the same card. There was no same-input NVIDIA run for a geometric or timing comparison. The tabled mesh-quality limitations and the first-use latency remain relevant when evaluating these results.
