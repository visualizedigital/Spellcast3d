# ROCm retopology on the RX 9070 XT

Reviewed 2026-12-01. Instant Meshes installed and completed direct and hub requests on the bunker GLB. LATO.2 and TriFlow loaded their released checkpoint layers and passed CPU comparisons against dense convolution. Their native HIP kernels, full prop outputs, topology measurements and renders still need the host run below. No NVIDIA reference run was available.

## Bunker and expected outputs

The input for all paths is `projects/rocm-test/bunker-1536/mesh/mesh.glb`. The harness imports it into a fresh hub project through the multipart import API, starts the tool, calls its launcher directly, then submits a normal retopology job. It checks the final OBJ bytes through the hub file route, its face count, UV flag and the release of the private ports. Each run requests the 1k vertex variant.

| Tool | CUDA version's output contract | Direct result | Hub result |
|---|---|---|---|
| Instant Meshes | CPU solve, default 4/4 symmetry, UV seams can turn a quad into triangles | 1,010 vertices, 1,146 faces, UVs, 1.44 s | 978 vertices, 1,072 faces, UVs, 1.13 s solver, 2.01 s wall |
| LATO.2 | Requested 1,000 vertices, raw triangle OBJ in the input frame, CPU unwrap in the hub | Pending | Pending |
| TriFlow | Requested 2,000 faces, 0.95 quad-ratio conditioning, QEM threshold 12, triangle OBJ and hub unwrap | Pending | Pending |

Instant Meshes used four threads and its normal nondeterministic solve. The job finished with zero warnings or errors. The raw OBJ's triangle and quad counts are measured separately from the hub's aggregate face count. Expect triangles from TriFlow even at high quad-ratio conditioning. The CUDA contracts are in `code/spellcast/launchers/imesh_server.py:249`, `code/spellcast/adapters/lato2.py:1` and `code/spellcast/adapters/triflow.py:1`. Evidence is in `projects/gpu-jobs/retopo/imesh-cpu/imesh.json`.

## Sparse layers and numerical checks

| Released model | Layers | Storage / autocast tested | Worst relative L2 |
|---|---:|---|---:|
| LATO.2 vertex VAE | 18 | BF16 / BF16, FP16 / FP16, FP32 / off | 6.320e-5 |
| TriFlow TRELLIS flow | 8 | FP32 / FP16 | 3.418e-7 |
| TriFlow Direct3D-S2 SDF VAE | 15 | FP16 / FP16 | 1.614e-5 |
| TriFlow Direct3D-S2 NVV VAE | 15 | FP16 / FP16 | 1.273e-5 |

`rocm-tests/tools/retopo_layers.py:33` constructs the real models, strictly loads each full checkpoint and compares the instantiated sparse layers with the complete set of convolution keys. Each test covers two batches with holes and shuffled active coordinates. The reference uses float64 `torch.nn.functional.conv3d`, rounding for the released backend's AMP behaviour, and the original checkpoint layout. It also checks output feature dtype, batch layout and coordinate identity. LATO.2's launcher separately loaded all seven networks, including DINOv2, into CPU RAM in 11 s.

On CPU the test selects the installed wheel's explicit GEMM and torch neighbour builder. The `--device cuda` path uses the native HIP neighbour builder and normal Triton convolution. CPU and GPU tolerances are the same. Per-layer data are in `projects/gpu-jobs/retopo/cpu-lato2.json` and `cpu-triflow.json`.

## Models and dependencies

All ten local weight files were independently streamed through SHA-256 and matched Spellcast's pinned manifests. DINOv2's code tree also matched its pinned digest. File-level byte counts are in `projects/gpu-jobs/retopo/models.log`.

| Source | Files | Bytes | Revision |
|---|---:|---:|---|
| LATO.2 checkpoints plus DINOv2 ViT-L/14 register weights | 7 | 4,790,003,491 | LATO.2 HF `a91090e8`, DINOv2 as in `install/models.py` |
| DINOv2 source | 203 | 3,956,490 | `7764ea0f` |
| TriFlow flow, SDF VAE and NVV VAE | 3 | 1,318,894,664 | TriFlow HF `e3403f35` |

TriFlow's three files in `checkpoints/` are hard links to the verified weights. The HIP installs reuse the existing `flex_gemm` wheel and LATO.2's existing `o_voxel` wheel. The installer fetched the pinned Linux CPU wheels for Instant Meshes, xatlas and TriFlow's fork of pyfqmr. The scratch venvs installed the actual ROCm package set. The installer's HIP plan for both neural tools passed its dry run with the phase 2 hardware probe fixture.

`pip check` passed in the Instant Meshes venv. In the LATO.2 venv it lists three unused `o_voxel` dependencies (`easydict`, `plyfile`, `zstandard`). The production launcher imports only the convert module and its compiled extension, which loaded here. In TriFlow it lists five test dependencies of `rootpath` and two unused dependencies of `meshiki`, intentionally omitted by Spellcast's pinned install. See `projects/gpu-jobs/retopo/pip-check-*.log`.

## Changes by repository

Paths here are relative to the indicated repository. The submodules and superproject have separate indexes.

| Repository | Files | Change |
|---|---|---|
| LATO.2 | `modules/sparse/__init__.py:43`, `modules/sparse/basic.py:67`, `modules/sparse/conv/__init__.py:45` | Select flex_gemm and retain sparse coordinate, scale, layout and geometry-cache semantics |
| LATO.2 | `modules/sparse/conv/conv_flex_gemm.py:10` | Keep spconv parameter names and tap layout, dispatch pointwise matmul and 3³ submanifold conv, respect native AMP |
| TriFlow | `triflow/models/rocm_sparse.py:27`, `triflow/models/rocm_sparse.py:104` | Bind the two nested libraries' public layer factories to flex_gemm before construction. Preserve spconv weights for TRELLIS and convert TorchSparse x-fastest taps for Direct3D-S2 |
| TriFlow | `triflow/datasets/mesh.py:321`, `CHANGES.md:10` | Import the debug renderer where used. Both source changes carry dated notices and entries in the fork's ADPNCL log |
| Instant Meshes | None | Existing Linux CPU wheels and adapter served both routes |
| Superproject | `code/spellcast/gpu.py:309`, `code/spellcast/adapters/triflow.py:131`, `code/spellcast/launchers/attn_shim.py:322` | Gate ROCm on Linux gfx1201. Select SDPA and bypass NVIDIA-only capability checks |
| Superproject | `code/spellcast/launchers/lato2_server.py:860`, `code/spellcast/launchers/triflow_server.py:858` | Select ROCm sparse layers, per-venv caches, and the existing SDPA implementation |
| Superproject | `code/spellcast/install/components.py:1784`, `code/spellcast/install/preflight.py:248` | Choose pinned HIP wheels and SDK, filter CUDA-only pins and verify runtime dependencies. Require a C compiler for AMD LATO.2. TriFlow's inference dataset loads without GLU |
| Superproject | `code/tests/test_rocm_install.py`, `code/tests/test_rocm_retopo.py`, `code/tests/test_retopo_install.py`, `code/tests/test_triflow_launcher.py` | Cover support, wheel selection, fingerprint, filtering, attention and compiler checks. Verify byte identity against the superproject gitlink when available |
| Superproject | `rocm-tests/tools/retopo_layers.py:97`, `rocm-tests/tools/retopo_mesh.py:39`, `rocm-tests/reports/retopo.md` | Dense-reference sweep, raw-polygon topology and comparison render, and this handoff |

The extra shared-product edits in `gpu.py`, `preflight.py` and `attn_shim.py` address hub gating, the headless install and the common SDPA capability test. The release-style scratch tree has a physical copy of TriFlow's source. The original four nested Git checkouts retain their pinned bytes and revisions. Against the pre-port TriFlow commit, the installer's recursive byte audit reported exactly the three paths listed above.

## Host run

From the shared WSL host, run this batch once. Budget roughly 30–90 minutes from cold, depending on autotuning. The two learned tools run sequentially. The batch runs the real installer, sweeps the native GPU layers, then submits direct and hub requests with seed 42. A numerical deviation is recorded and the prop still runs. A native execution error skips the affected tool's generation. Intermediate successes, launcher logs, return statuses, and autotuning caches survive a later failure.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p RuntimeMaxSec=3h /bin/bash /home/ryan/spellcast3d-rocm/projects/gpu-jobs/retopo/run-host.sh > /home/ryan/spellcast3d-rocm/projects/gpu-jobs/retopo/host.log 2>&1
```

`projects/gpu-jobs/retopo/latest-host.txt` gives the attempt directory. Under its `topology/` subdirectory, each JSON / PNG pair contains an exact raw-polygon count and a common-camera render. JSON includes indexed and exact-position-welded edge incidence, boundary edges, nonmanifold edges, disconnected vertex fans, connected components and winding conflicts. The renderer draws the original polygon edges on low-poly outputs. The analysis runs under its own 8 GiB scope with swap disabled.

In the sandbox, the required user systemd scope failed before execution with `Failed to connect to bus: No data available`. The topology reader and renderer passed synthetic tests for a quad, bow-tie vertex, closed tetrahedron, three faces sharing an edge and a GLB cube. Measurements and renders of the real outputs await the host's scope.

## Verification and remaining work

- Launcher, installer, hub and ROCm suites recorded **132 passed, 93 skipped, 1 failed** in `projects/gpu-jobs/retopo/pytest-final.log`. The failure is TriFlow's byte-identity check seeing the three documented, uncommitted files. The Windows-specific suites skip on Linux. All three new ROCm installer tests passed.
- The sandbox cannot write the Git indexes. Commit the LATO.2 and TriFlow files on their respective `rocm` branches, then advance the gitlinks in the manager's checkout. Rerun the byte-identity check there. The displayed SHA for the licence URL still refers to the original licence text.
- Native HIP numerical agreement, learned inference within 16 GB, direct and hub topology and render comparison remain unverified. Use the host's observed convolution widths and row-count buckets to finish install-time warming for real props. The runtime currently persists new flex_gemm choices per venv. No first-prop calibration or speed claim has been verified for these tools.
