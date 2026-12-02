# Hi3D attention on gfx1201

Reviewed 2026-12-01. **Keep int8 QK with fp32 PV accumulation as the gfx1201 default.** Through the launcher, the heavy drone saved 30.2 s (17.0%) and the barn saved 148.9 s (24.3%) in whole-item time. Both optimized assets exported as one connected mesh.

## ▌ End-to-end launcher results

Each pair shows the fresh SDPA control → the optimized default. All runs used the same image per prop, seed 42, resolution 1536 and the launcher's normal texture and mesh stages. Both after logs record successful int8 hook installation and completion of all three passes. The job wrapper checked for runtime fallback warnings.

| Prop | Whole item (s) | Driver wall time (s) | Launcher batch (s) |
|---|---:|---:|---:|
| Heavy drone | **177.4 → 147.2** | 204 → 167 | 211.9 → 173.7 |
| Barn | **612.7 → 463.8** | 672 → 501 | 705.1 → 524.4 |

The pass timer ends when the latents reach the CPU. Query counts come from the first transformer block after spatial downsampling. All passes used 22 heads, 96 channels per head and 2,917 cross-attention keys.

| Prop / pass | Query tokens | Sampling (s) | Decode / extract (s) |
|---|---:|---:|---:|
| Heavy drone P1 | 1,049 → 1,049 | 4.400 → 5.968 | 1.2 / 0.3 → 1.1 / 0.2 |
| Heavy drone P2 | 4,905 → 4,893 | 25.218 → 20.663 | 4.3 / 0.3 → 4.2 / 0.3 |
| Heavy drone P3 | 11,918 → 11,953 | **93.673 → 71.905** | 10.1 / 0.6 → 9.7 / 0.6 |
| Barn P1 | 2,688 → 2,688 | 11.138 → 10.616 | 2.2 / 0.2 → 2.3 / 0.2 |
| Barn P2 | 12,332 → 12,318 | 98.917 → 74.258 | 9.9 / 1.0 → 9.7 / 1.0 |
| Barn P3 | 26,086 → 26,164 | **359.495 → 245.534** | 34.6 / 3.0 → 32.9 / 2.5 |

Pass 3 accounted for 21.8 s of the drone saving and 114.0 s of the barn saving, with slightly more queries in both after runs. Drone P1 took 1.568 s longer. The P1 timer includes first-use hook installation and its self-check. Each end-to-end figure is one run per configuration on a shared GPU. Available memory also varied, with the barn P3 decode budget rising from 13,333 to 14,449 MiB.

Earlier warm AMD runs recorded 200 s and 635 s of driver wall time, with pass 3 estimated at 91 s and 342 s from polling. The archived `*-hi3d-int8` names refer to int8 linears. The drone input was `projects/rocm-test/heavy-hi3d-int8/reference.png`, and the barn input was `rocm-tests/refs/barn.png`. Each matched its historical reference by SHA-256. The fresh drone control predates launcher diagnostics fix `a1585a2`. The fresh barn control and both after runs include it.

---

## ▌ Geometry and visual parity

Both optimized meshes have **one welded component**, containing every face. The drone has 293,800 faces and the barn has 298,318. Surface distance is the symmetric nearest-neighbor distance between 200,000 sampled points per mesh, expressed as a percentage of the after mesh's bounding-box diagonal.

| Prop / AMD control | Components, control → after | Mean distance (%) | 95th percentile (%) |
|---|---:|---:|---:|
| Heavy drone / fresh | 2 → 1 | 0.113 | 0.227 |
| Heavy drone / archived | 1 → 1 | 0.141 | 0.311 |
| Barn / fresh | 1 → 1 | 0.156 | 0.265 |
| Barn / archived | 1 → 1 | 0.156 | 0.266 |

The fresh drone control had 99.8% of its faces in its largest component. At both viewing angles the optimized drone preserves the rotor and landing-skid silhouettes. Small markings on its central body differ. The barn retains its roof profile, side extension and doors. Roof and siding textures differ visibly between runs. [Drone against fresh](../../projects/gpu-jobs/hi3d-attention/parity/against-fresh/drone.jpg) · [Drone against archived](../../projects/gpu-jobs/hi3d-attention/parity/against-earlier/drone.jpg) · [Barn against fresh](../../projects/gpu-jobs/hi3d-attention/parity/against-fresh/barn.jpg) · [Barn against archived](../../projects/gpu-jobs/hi3d-attention/parity/against-earlier/barn.jpg)

---

## ▌ SDPA at the captured shapes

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

---

## ▌ Int8 tile selection

All **15 tiles passed the production device self-check** against fp32 attention. That check exercised both PV modes for self-attention and the then-default fp16 block sums for cross-attention. The full-shape sweep exercised both modes for cross-attention as well. Both after launchers passed the cross-attention self-check using the selected fp32 accumulation. The table uses each tile's own interleaved SDPA control to account for GPU timing drift across the sweep. Timings include quantizing Q and K, the K mean, PV, output allocation and the consumer's flatten.

| Pass-3 case | SDPA control (ms) | Selected tile, fp16 / fp32 PV sums (ms) | Speedup with fp32 sums |
|---|---:|---:|---:|
| Heavy drone self | 27.02 | 18.22 / 17.62 | 1.53× |
| Heavy drone cross | 6.89 | 4.80 / 4.72 | 1.46× |
| Barn self | 122.06 | 77.78 / 76.13 | **1.60×** |
| Barn cross | 14.86 | 10.20 / 10.01 | 1.48× |

The 64 × 32, four-warp, one-stage tile with fp32 sums had the largest speedup relative to its control on every shape. Its full-output relative L2 error against fp16 SDPA was 0.897–0.912%. Both modes multiply fp16 P and V. The gfx1201 default accumulates those products in fp32. The default applies to eligible Hi3D calls across sampling passes. The separate measurements above cover pass 3.

All 30 distinct runtime `.amdgcn` files contained `v_wmma_i32_16x16x16_iu8`. The selected kernel used 166 VGPRs with zero VGPR spills, SGPR spills or scratch bytes. The original RTX tile (128 × 64, four warps, three stages, fp16 PV sums) used 256 VGPRs, spilled 1,437 VGPRs and 94 SGPRs, and took 286.09 ms on barn self-attention. The provisional spill-free tile (64 × 64, eight warps, one stage) also lost to its SDPA controls. The relative timings determined the selection.

The GPU suites ran on RX 9070 XT, torch `2.11.0+rocm7.13.0a20260425`, HIP `7.13.26162`, Triton `3.6.0`. The raw samples, errors and ISA paths are in `projects/gpu-jobs/hi3d-attention/{sdpa,int8}/results.jsonl`. The initial CPU cross-compile is recorded in `offline.jsonl` beside those directories. Both quantizers emitted `v_rndne_f32_e32`. Measurements cover the installed stack. The optional newer torch/AOTriton trial was deferred.

---

## ▌ Implementation and checks

| Location | Behavior |
|---|---|
| `code/hi3d/sparc3d/nn/sparse/attention/backend.py:39` | A single span covering Q and K returns the SDPA result directly. Variable-length batches still assemble each independent span. |
| `code/hi3d/sparc3d/nn/sparse/attention/int8_attention.py:40` | HIP uses the measured tile, fp32 accumulation and ties-to-even `nearbyint`. CUDA uses its existing RTX tile, fp16 block sums and `rint`. |
| `int8_attention.py:217` | Installation checks the HIP architecture and numeric result before enabling the hooks. Unsupported hardware, a failed self-check or a recoverable kernel failure use the fallback. |
| `code/pixal3d/pixal3d/staged/hi3d.py:386` | Unset or `auto` enables checked int8 attention on gfx1201. `PIXAL3D_HI3D_INT8_ATTN=off` selects the ROCm SDPA fallback independently of Pixal3D Sage. The CUDA launcher follows its existing Sage setting. |
| `code/pixal3d/pixal3d/staged/hi3d.py:458` | `PIXAL3D_HI3D_ATTN_TRACE=1` records downsampled shapes and sampling times per pass. |
| `rocm-tests/tools/attn_hi3d_bench.py:77` | Preserves the original copy path for future SDPA and int8 timing controls. The direct-return row now calls production `sdpa_spans()`. |
| `rocm-tests/tools/attn_hi3d_job.sh` | After runs clear the override and verify installation of both HIP hooks, completion of P3, mesh output and absence of a kernel fallback warning. |

**Verified PV precision.** The after-run source hashes match the selected kernel. On HIP, `DEFAULT_PV_F16=False` reached the self- and cross-attention hooks and the Triton `PV_F16=False` specialization. That branch multiplies fp16 P and V and passes the running fp32 accumulator into `tl.dot()`. The selected benchmark binary contains `v_wmma_f32_16x16x16_f16` for PV and `v_wmma_i32_16x16x16_iu8` for QK. The archived launcher wording “with fp16 P.V” described the operands and omitted the accumulator. The launcher now passes one explicit mode to `install()` and formats the message from that same value. The gfx1201 message reads “with fp16 P and V, fp32 accumulation”.

CPU checks passed for the message and both installed hooks in each accumulation mode. The broader CPU fixtures also passed for ragged and full-span outputs and gradients, empty spans, decoder scale, output allocation, HIP and CUDA switches, unsupported architectures, hook fallback and pass tracing. Run the focused regression with `code/venvs/pixal3d/bin/python -B rocm-tests/tools/attn_hi3d_test.py -v`. The broader fixture and its final output are under `projects/gpu-jobs/hi3d-attention/cpu_checks.py` and `cpu-final.log`.

The host ran `rocm-tests/tools/attn_hi3d_job.sh` under a separate `flock /home/ryan/spellcast3d-rocm/.gpu.lock` for each job. The job arguments in order were `drone-before`, `barn-before`, `sdpa`, `int8`, `drone-after`, `barn-after` and `parity`. The launcher driver was `code/venvs/hub/bin/python rocm-tests/tools/run_pixal3d_batch.py <image> <fresh-name> hi3d 1536 <port>`. The manager used 25 GB outer caps on the two after jobs and 10 GB on parity. The wrapper ran each `parity_compare.py` invocation with `MemoryMax=8G` and `MemorySwapMax=0`. All three final jobs exited zero. Complete timings, mesh paths, render comparisons and source fingerprints are under `projects/gpu-jobs/hi3d-attention/`.

| Checkpoint | Hi3D | Pixal3D | Main |
|---|---|---|---|
| Initial port and benchmark | `c061713` | `42a8f2c` | `0b1255e` |
| Validated selection and benchmark results | `03695b6` | `4727f0b` | `1b47818` |

Separate source finding for the Pixal3D owner: the CUDA branch of `code/pixal3d/pixal3d/modules/int8mm.py:422` calls its own `rint(x)` recursively. The Pixal3D file is outside this task's ownership.
