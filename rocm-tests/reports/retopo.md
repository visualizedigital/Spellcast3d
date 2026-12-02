# Retopology on the RX 9070 XT

Reviewed 2026-12-01. Instant Meshes, LATO.2 and TriFlow installed and completed direct launcher requests and hub jobs on the bunker. All **92 native numerical checks** passed on gfx1201. Output quality differed substantially. Instant Meshes produced mostly quads, LATO.2 lost the front door, and TriFlow preserved the door and side openings at roughly three times the requested face count.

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
- **LATO.2** left a visible gap through the front door and adjacent wall in both renders. Both calls returned 1,542 vertices and 3,130 triangles. The launcher estimated 22.81% of its prepared high-poly surface lay more than one vertex spacing from the output. Its normal 5% threshold triggered the warning on the hub variant. The model conditions on the requested density, placed 1,535 vertices, and the topology pass closed 43 small holes. The CUDA launcher's own reference records comparable losses on some props, including a sword blade at 40–48%. This run establishes the defect for this prop and seed. Its cause cannot be assigned to a backend without a matching CUDA run. See `code/spellcast/launchers/lato2_faces.py:230` and `lato2_server.py:475` in the same directory.
- **TriFlow** retained the clearest door outline, hinge detail and side openings in this camera view. The direct OBJ had 4,841 vertices and 6,118 triangles. The separate hub inference produced 4,844 vertices and 6,120 triangles before UV unwrap. The final OBJ had 4,842 and 6,118 respectively. The variant's over-budget warning refers to the raw solve. With a 2,000-face target, QEM threshold 12 and quad-ratio conditioning of 0.95, Spellcast's CUDA path also writes triangles and allows the simplifier to exceed the target. The launcher's measured frame error was 0.07% on each call. See `code/spellcast/adapters/triflow.py:1` and `code/spellcast/launchers/triflow_server.py:425`.

The source and all six output renders were inspected at the same camera and scale. These are geometry renders. The low-poly wire overlay shows polygon edges. The two learned-tool warnings are stored in the variant stats shown by the retopology UI, even though the job-level error and warning dictionaries were empty.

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

This verifies the three tool paths on one real prop within the card's capacity. There was no same-input NVIDIA run for a geometric or timing comparison. The tabled mesh-quality limitations and the first-use latency remain relevant when evaluating these results.
