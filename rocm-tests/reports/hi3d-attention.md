# Hi3D attention on gfx1201

Reviewed 2026-12-01. **The HIP int8 kernel cross-compiles to native wave32 integer WMMA.** The production HIP default is SDPA. Choosing a faster path requires the captured token counts, GPU timings, numeric self-check and mesh comparisons below.

## Archived launcher measurements

| AMD input, seed 42 at 1536 | Driver total (s) | Sampling P1 + D1 / P2 / P3 (s) | Decode only D1 / D2 / D3 (s) |
|---|---:|---:|---:|
| Heavy drone | 200 | ~10 / ~23 / **~91** | 1.2 / 4.6 / 9.8 |
| Barn | 635 | ~15 / ~95 / **~342** | 2.3 / 9.7 / 34.1 |

The sampling estimates come from consecutive status polls in `rocm-tests/{heavy,barn}-hi3d-int8.out`. The poller skipped D1 on both jobs, so the first interval includes D1. The decoder's own timings are from `projects/rocm-test/{heavy,barn}-hi3d-int8/launcher.log`. The archived “int8” names refer to the linear layers. Both runs used SDPA for Hi3D attention.

The released detail checkpoint has 24 blocks, 22 heads, 96 channels per head and a downsampling factor of two. The logs record decoded points. The new baseline trace observes the query rows after downsampling at block 0, along with the actual number of image keys. The heavy drone reference is the original run's PNG in `projects/rocm-test/heavy-hi3d-int8`. Its SHA-256 matches the earlier heavy Hi3D reference. The barn reference matches `rocm-tests/refs/barn.png`.

## Changes and checks

| Location | Change |
|---|---|
| `code/pixal3d/pixal3d/staged/hi3d.py:386` | Separate HIP opt-in through `PIXAL3D_HI3D_INT8_ATTN=on`. CUDA continues to consult `sage.from_env()`. |
| `code/pixal3d/pixal3d/staged/hi3d.py:454` | `PIXAL3D_HI3D_ATTN_TRACE=1` logs the first cross-attention input shape and sampling wall time for each pass. Timing ends after the CPU latent copies. |
| `code/hi3d/sparc3d/nn/sparse/attention/int8_attention.py:39` | Initial opt-in HIP tile of 64 queries × 64 keys, 8 warps, 1 stage. It preserves the original 64-key PV reduction. Runtime tuning is pending. |
| `int8_attention.py:58`, `:214` | Quantization uses HIP `nearbyint` and CUDA `rint`. Installation checks the HIP architecture and runs the existing masked self/cross numeric check before activating both hooks. |
| `rocm-tests/tools/attn_hi3d_bench.py:100` | Warm, interleaved medians on captured pass-3 shapes. Records individual samples, dispatch backend, output strides, full-output errors and exact runtime assembly path per int8 tile and PV mode. |
| `rocm-tests/tools/attn_hi3d_compile.py:12` | CPU cross-compilation to an explicit gfx1201 target for both quantizers and all 30 attention combinations. |
| `rocm-tests/tools/attn_hi3d_job.sh` | Runs fresh launcher controls, both benchmark suites, subsequent after-runs and memory-capped mesh comparisons. Outputs go in `projects/gpu-jobs/hi3d-attention/`. |

CPU checks exercised packed self-attention (137 rows) and packed cross-attention (137 queries, 47 keys). Direct return, contiguous input and zero padding to 128 with the original scale all gave **zero differing fp16 elements** against the checked-in SDPA span function on these tensors. Five mocked gate cases verified independent HIP and CUDA switches. The pass trace fired once, removed its hook and generated a shape record accepted by the benchmark. The timing loop, JSON records and assembly recorder also passed CPU fixture checks. The fixture and log are in `projects/gpu-jobs/hi3d-attention/cpu_checks.{py,log}`.

## Cross-compiled assembly

All **30** attention binaries contain `v_wmma_i32_16x16x16_iu8`. Both quantization binaries contain `v_rndne_f32_e32`. The table shows LLVM metadata with runtime integer strides and aligned pointers, in fp16-PV / fp32-PV order.

| Q × K, warps, stages | VGPRs | VGPR spills | Scratch bytes per work item |
|---|---:|---:|---:|
| 128 × 64, 4, 3 (RTX control) | 256 / 256 | 1,576 / 1,615 | 1,444 / 1,760 |
| 32 × 32, 4, 1 | 147 / 147 | 0 / 0 | 0 / 0 |
| 64 × 32, 4, 1 | 189 / 189 | 0 / 0 | 0 / 0 |
| 64 × 64, 8, 1 (HIP opt-in) | 190 / 190 | 0 / 0 | 0 / 0 |

Reproduce from the repository root with the following CPU command. Full per-mode records and the corresponding `.amdgcn` files are under `projects/gpu-jobs/hi3d-attention/`. Runtime specialization of sequence lengths and strides can change the register counts and code.

```bash
TRITON_CACHE_DIR="$PWD/projects/gpu-jobs/hi3d-attention/offline-cache" code/venvs/pixal3d/bin/python -B rocm-tests/tools/attn_hi3d_compile.py > projects/gpu-jobs/hi3d-attention/offline.jsonl
```

## GPU measurements pending

Run these commands in order on the GPU host. Each releases the shared lock before the next job. The wrapper prints its attempt directory before redirecting output. A successful run also updates a stable link named after the job.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh drone-before
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh barn-before
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh sdpa
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh int8
```

- **Launcher controls.** The wrapper uses `code/venvs/hub/bin/python rocm-tests/tools/run_pixal3d_batch.py <image> <fresh-name> hi3d 1536 <free-port>`. The jobs capture `launcher.log`, `batch.log`, `mesh/mesh.glb` and source fingerprints. Allow roughly 4 and 11 minutes, excluding the lock queue.
- **SDPA.** Each shape gets the current span-copy path and a direct return under both default and forced flash. The contiguous-input row includes packing. A second row times prepacked tensors. Padding includes all three input copies, the 96-channel scale, the output slice and the transformer's head flatten. All timings include that flatten so a downstream layout copy counts. Results go to `sdpa/results.jsonl`.
- **Int8.** Fifteen tiles, both PV modes, two real self and two real cross shapes. Each tile must pass the production self-check (finite answers within 3% relative L2 against fp32). The real-shape rows also measure error against current fp16 SDPA. Complete-call time includes the K mean and both quantizers. Each tile has an interleaved SDPA control. Results go to `int8/results.jsonl`.
- **Decision and validation.** Review warm timings and errors before selecting any fast path. Then run the wrapper's `drone-after`, `barn-after` and `parity` jobs with the same outer lock. The parity job calls `parity_compare.py` under `systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0`, against both the archived and fresh AMD controls. Inspect the welded piece counts, mean/p95 surface distances and two-angle renders before accepting a default. The local systemd user bus was unavailable for standalone baseline mesh inspection.
- **Optional stack trial.** Deferred pending the results on the installed stack.

The sandbox mounts the parent Git directory and both submodule Git directories read-only. Task files are in the checkout. Git could not create its index locks to commit them.

Separate source finding for the Pixal3D owner: the CUDA branch of `code/pixal3d/pixal3d/modules/int8mm.py:422` currently calls its own `rint(x)` recursively. Hi3D's CUDA quantizer calls `libdevice.rint(x)` directly. The Pixal3D file is outside this task's ownership.
