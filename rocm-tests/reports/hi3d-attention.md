# Hi3D attention on gfx1201

Reviewed 2026-12-01. **Barn pass-3 self-attention took 76.13 ms with int8 QK and fp32 PV accumulation, down from 122.06 ms with interleaved SDPA.** The gfx1201 launcher now selects the 64 × 32 tile with four warps and one stage after a successful device self-check. End-to-end speed, connected components and surface parity with this default await the after runs.

## Fresh launcher baselines

Both controls ran through `run_pixal3d_batch.py` at 1536, seed 42, with `PIXAL3D_HI3D_INT8_ATTN=off`. All six passes used 22 heads, 96 channels per head and 2,917 cross-attention keys. The query counts come from the first transformer block's cross-attention input after spatial downsampling. The sampling timer ends once the latents reach the CPU.

| Prop / pass | Query tokens | Sampling (s) | Decode / extract (s) |
|---|---:|---:|---:|
| Heavy drone P1 | 1,049 | 4.400 | 1.2 / 0.3 |
| Heavy drone P2 | 4,905 | 25.218 | 4.3 / 0.3 |
| Heavy drone P3 | 11,918 | **93.673** | 10.1 / 0.6 |
| Barn P1 | 2,688 | 11.138 | 2.2 / 0.2 |
| Barn P2 | 12,332 | 98.917 | 9.9 / 1.0 |
| Barn P3 | 26,086 | **359.495** | 34.6 / 3.0 |

| Prop | Item result (s) | Driver wall time (s) | Launcher batch (s) |
|---|---:|---:|---:|
| Heavy drone | 177.4 | 204 | 211.9 |
| Barn | 612.7 | 672 | 705.1 |

The earlier warm AMD runs recorded 200 s and 635 s of driver wall time, with pass 3 estimated at 91 s and 342 s from polling. Their `*-hi3d-int8` directory names refer to int8 linears. The drone image is the archived `projects/rocm-test/heavy-hi3d-int8/reference.png`. The barn image is `rocm-tests/refs/barn.png`. Each matches its historical input by SHA-256. Fresh references, meshes, logs and source hashes are under `projects/gpu-jobs/hi3d-attention/{drone-before,barn-before}/`. The drone control predates the manager's launcher diagnostics fix `a1585a2`. The barn control includes it.

## SDPA at the captured shapes

The benchmark used packed fp16 self QKV, packed cross KV, two warmups and five interleaved synchronized samples per implementation. Timings include flattening the heads as the output projection does. Each pair below gives **self / cross** medians. All 40 dispatch records selected torch flash SDPA.

| Backend and layout | Drone (ms) | Barn (ms) |
|---|---:|---:|
| Default, original output copy | 27.31 / 6.94 | 132.08 / 15.03 |
| Default, packed views and direct return | 26.77 / 6.73 | 131.10 / 14.45 |
| Default, contiguous including input copies | 27.72 / 7.26 | 129.09 / 15.46 |
| Default, contiguous inputs prepared before timing | 27.18 / 6.91 | 127.88 / 14.89 |
| Default, pad to 128 including copies and slice | 33.49 / 8.83 | 156.30 / 18.89 |
| Forced flash, original output copy | 27.29 / 6.89 | 131.84 / 14.76 |
| Forced flash, packed views and direct return | 27.27 / 6.73 | 131.30 / 14.62 |
| Forced flash, contiguous including input copies | 27.48 / 7.20 | 128.93 / 15.27 |
| Forced flash, contiguous inputs prepared before timing | 27.06 / 6.90 | 127.99 / 14.79 |
| Forced flash, pad to 128 including copies and slice | 33.68 / 8.88 | 156.29 / 18.92 |

**Direct return was bit-identical on all four shapes.** Its token-major output stride was `(2112, 96, 1)`, matching the original copy and allowing the head flatten to be a view. It reduced default SDPA median latency by 0.74–3.87%. Contiguous packing won only for barn self-attention, by 2.01 ms over packed direct return, and requires materializing all three inputs. The fallback keeps the packed layout and automatic dispatch. Padding used `96**-0.5`, gave relative L2 errors of 0.0052–0.0071% and increased latency on every shape.

## Int8 tile selection

All **15 tiles passed the production device self-check** against fp32 attention. That check exercised both PV modes for self-attention and the then-default fp16 block sums for cross-attention. The full-shape sweep exercised both modes for cross-attention as well. The after launchers will run the cross self-check with the selected fp32 accumulation. The table uses each tile's own interleaved SDPA control to account for GPU timing drift across the sweep. Timings include quantizing Q and K, the K mean, PV, output allocation and the consumer's flatten.

| Pass-3 case | SDPA control (ms) | Selected tile, fp16 / fp32 PV sums (ms) | Speedup with fp32 sums |
|---|---:|---:|---:|
| Heavy drone self | 27.02 | 18.22 / 17.62 | 1.53× |
| Heavy drone cross | 6.89 | 4.80 / 4.72 | 1.46× |
| Barn self | 122.06 | 77.78 / 76.13 | **1.60×** |
| Barn cross | 14.86 | 10.20 / 10.01 | 1.48× |

The 64 × 32, four-warp, one-stage tile with fp32 sums had the largest speedup relative to its control on every shape. Its full-output relative L2 error against fp16 SDPA was 0.897–0.912%. Both modes multiply fp16 P and V. The gfx1201 default accumulates those products in fp32. The default applies to eligible Hi3D calls across sampling passes. The separate measurements above cover pass 3.

All 30 distinct runtime `.amdgcn` files contained `v_wmma_i32_16x16x16_iu8`. The selected kernel used 166 VGPRs with zero VGPR spills, SGPR spills or scratch bytes. The original RTX tile (128 × 64, four warps, three stages, fp16 PV sums) used 256 VGPRs, spilled 1,437 VGPRs and 94 SGPRs, and took 286.09 ms on barn self-attention. The provisional spill-free tile (64 × 64, eight warps, one stage) also lost to its SDPA controls. The relative timings determined the selection.

The GPU suites ran on RX 9070 XT, torch `2.11.0+rocm7.13.0a20260425`, HIP `7.13.26162`, Triton `3.6.0`. The raw samples, errors and ISA paths are in `projects/gpu-jobs/hi3d-attention/{sdpa,int8}/results.jsonl`. The initial CPU cross-compile is recorded in `offline.jsonl` beside those directories. Both quantizers emitted `v_rndne_f32_e32`. A newer torch/AOTriton side environment was deferred to keep this GPU batch to launcher and parity validation.

## Implementation and checks

| Location | Behavior |
|---|---|
| `code/hi3d/sparc3d/nn/sparse/attention/backend.py:39` | A single span covering Q and K returns the SDPA result directly. Variable-length batches still assemble each independent span. |
| `code/hi3d/sparc3d/nn/sparse/attention/int8_attention.py:40` | HIP uses the measured tile, fp32 accumulation and ties-to-even `nearbyint`. CUDA uses its existing RTX tile, fp16 block sums and `rint`. |
| `int8_attention.py:217` | Installation checks the HIP architecture and numeric result before enabling the hooks. Unsupported hardware, a failed self-check or a recoverable kernel failure use the fallback. |
| `code/pixal3d/pixal3d/staged/hi3d.py:386` | Unset or `auto` enables checked int8 attention on gfx1201. `PIXAL3D_HI3D_INT8_ATTN=off` selects the ROCm SDPA fallback independently of Pixal3D Sage. The CUDA launcher follows its existing Sage setting. |
| `code/pixal3d/pixal3d/staged/hi3d.py:455` | `PIXAL3D_HI3D_ATTN_TRACE=1` records downsampled shapes and sampling times per pass. |
| `rocm-tests/tools/attn_hi3d_bench.py:77` | Preserves the original copy path for future SDPA and int8 timing controls. The direct-return row now calls production `sdpa_spans()`. |
| `rocm-tests/tools/attn_hi3d_job.sh` | After runs clear the override and verify installation of both HIP hooks, completion of P3, mesh output and absence of a kernel fallback warning. |

CPU checks covered full-span and ragged self/cross outputs and gradients, empty spans, the decoder's explicit scale, and removal of the output allocation. Mocked-device checks covered the unset and explicit gate values, independent CUDA Sage behavior, production fp32 PV selection on both hooks, unsupported HIP architecture and fallback on kernel failure. The fixtures and log are in `projects/gpu-jobs/hi3d-attention/cpu_checks.py` and `cpu-defaults.log`.

The manager committed the first checkpoint as Hi3D `c061713`, Pixal3D `42a8f2c` and main `0b1255e`. The selected defaults and this report update are in the shared checkout for the manager to commit.

## End-to-end validation pending

Run each command separately on the host. The two launcher jobs use the same seed, resolution and images as the controls. The parity job runs `parity_compare.py` under an 8 GiB memory cap with swap disabled and compares both after meshes to their fresh and archived AMD controls.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh drone-after
flock /home/ryan/spellcast3d-rocm/.gpu.lock systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh barn-after
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/attn_hi3d_job.sh parity
```

The wrapper prints a fresh attempt directory and links successful jobs under `projects/gpu-jobs/hi3d-attention/{drone-after,barn-after,parity}/`. Compare per-pass sampling times and query counts, whole-item seconds, welded component counts, mean/p95 symmetric surface distance, and the two-angle renders before accepting the end-to-end result.

Separate source finding for the Pixal3D owner: the CUDA branch of `code/pixal3d/pixal3d/modules/int8mm.py:422` calls its own `rint(x)` recursively. The Pixal3D file is outside this task's ownership.
