# Hi3D review fixes on ROCm

**The first observed RX divergence is the output of the first large convolution in the final-level ResNet.** The full field at each budget is byte-identical before and after the projection change in Hi3D `71a1852`. The drone passed. The exact convolution operation responsible for the cross-budget difference awaits the focused RX bisection below. Reviewed 2026-12-01.

## ▌ RX verification and first divergent layer

The manager ran `verify.ixhFtN` at 20:13–20:17 under the shared lock and 25 GiB cap. Replay exited 1, and the drone exited 0. Parent `c58504d` pins Hi3D `71a1852`. [Job status](../../projects/gpu-jobs/fix-hi3d/verify.ixhFtN/status.json)

| Comparison | Result |
|---|---|
| 12,288 vs. 8,192 MiB | 253,692,587 of 264,086,400 field elements differ, maximum absolute error 0.02178955078125, 20 corner-logit sign changes |
| Two fresh 8,192 MiB decodes | Every field bit, coordinate, matrix entry and sweep fingerprint matches |
| Local vs. fixed child projection on the RX | 0 differing FP16 elements in 3,012,186 × 128 and 1,978,718 × 128 elements |
| Prior vs. patched decoder at each budget | `cmp` matched both complete `values.npy` files between `replay.gsOIgj` and `replay.dMpHLo` |
| Warm drone vs. archived baseline | 145.3 vs. 147.2 s item, 169.4 vs. 173.7 s batch, 1 welded component, 293,476 faces |

The **first 25** of 42 fingerprints match across budgets, including every recorded normalization statistic up through sweep 14 and the sampled convolution input at sweep 15. The first difference is `15-resnet1-L3/conv-output` (128→128 channels, two slabs versus four). Its stored hidden rows and the subsequent normalization statistics then differ. Every 1,024th core row was sampled at the convolution boundary. All 6,602,160 saved final coordinates are unique and in lexicographic order. [Cross-budget comparison](../../projects/gpu-jobs/fix-hi3d/replay.dMpHLo/comparison.json) · [Fixed-budget control](../../projects/gpu-jobs/fix-hi3d/replay.dMpHLo/repeat-comparison.json) · [Drone result](../../projects/gpu-jobs/fix-hi3d/drone.5mTSVB/timing.json)

### Next RX run

`hi3d_fix_job.sh bisect` stops each budget's production decode at sweep 15. It hashes every earlier stored feature row before GroupNorm, the statistics, latent geometry and upsampled coordinates and source indices. For sweep 15 it compares every convolution input bit and coordinate, including both budgets' halos, and every owned output bit against its corresponding high-budget row. The job records the first mismatching global row, channel and slab. Archived window lengths and the original output samples check reproducibility.

On the first affected pair of slabs it replays the production convolution with the saved operands. An ATen observer follows up to six differing output elements through their center and mirrored neighbor gathers, FP32 products, additions and output cast. Each reconstructed result must match the bits recorded during its production prefix. If a product differs with identical source coordinates and features, an additional control puts that same feature in both observed row positions of a single GEMM. [Bisection driver](../tools/hi3d_bisect.py)

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /usr/bin/systemd-run --user --scope -q -p MemoryMax=25G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/rocm-tests/tools/hi3d_fix_job.sh bisect
```

Allow **1–3 minutes** and about 4.0 GB of scratch disk. The printed `projects/gpu-jobs/fix-hi3d/bisect.*` directory contains `bisection.json` for the prefix and slab comparisons, `operations.json` for the per-offset trace and GEMM control, and `job.log`. The real operator trace and the two-budget comparison were exercised on CPU with known neighbor maps, a deliberately position-sensitive test convolution and a signed-zero mismatch. The next full-field verification follows a measured cause and fix.

---

## ▌ CUDA contract and first RX replay

At upstream Hi3D `5213112`, `sparc3d/models/autoencoders/streamed.py:14` specifies identical bits across pieces on one card. The author measured the FP16 linear and FP32 convolution padding thresholds on an RTX 3060 and cautions that thresholds can differ on other cards. That evidence supports retaining **bitwise equality on the same RX**. [Streamed decoder](../../code/hi3d/sparc3d/models/autoencoders/streamed.py)

The large path takes native spconv neighbor pairs and evaluates explicit padded matrix products in center and mirrored-offset order. Each offset contributes at most once to each target. Streamed GroupNorm reduces fixed 32,768-row chunks in FP64. The claim is specific to streamed decode on one card. The available CUDA evidence is upstream's recorded measurement.

The scratch hub finished the bunker in **707.0 s** wall time, with 658.5 s item time, and served a 16,650,440-byte GLB. The capture log records completed flex convolution and SDPA window calls. The frozen pass-three latent has 100,545 points and SHA-256 `a0706f6d60e6e5d2ec50a0919d92f696e876eb181602bd6cd228fda3b29d5d76`. [Capture](../../projects/gpu-jobs/fix-hi3d/capture.rKMaVd/hub-gpu-result.json)

| Budget (MiB) | Slabs per final sweep¹ | Decode (s) | Host stores (MiB) |
|---:|---|---:|---:|
| 12,288 | 2, 3, 3, 3, 2 | 28.8 | 0 |
| 8,192 | 4, 5, 5, 5, 3 | 24.2 | 0 |

¹ The two ResNet blocks' four convolutions followed by `conv_out`. Every one of those 13 or 22 calls used the large path with fixed-height products. The earlier sweeps, including final-level projection for the first normalization, each used one piece at both budgets. The final blocks have identity shortcuts. The flex autotuner never saw a changing slab size in these traces, and both runs started after sampling from the same saved latent. [12,288 MiB trace](../../projects/gpu-jobs/fix-hi3d/replay.gsOIgj/12288/decode.json) · [8,192 MiB trace](../../projects/gpu-jobs/fix-hi3d/replay.gsOIgj/8192/decode.json)

Rechecking the saved fields on CPU reproduced the original comparison. The drone did not run in that queue. [Original comparison](../../projects/gpu-jobs/fix-hi3d/replay.gsOIgj/comparison.json)

| Quantity | Result |
|---|---:|
| Coordinate triples and transform entries | 6,602,160 triples and 16 entries matched |
| Differing FP32 field elements | 253,692,587 / 264,086,400 |
| Nonfinite pairs | 0 |
| Maximum absolute error | 0.02178955078125 |
| Overall RMS error | 0.00038655 |
| Corner-logit sign changes | 20 |

| Final-grid x interval | Field RMS error |
|---|---:|
| 300–311 | 0.0001393 |
| 316–336 | 0.0002421 |
| 338–387 | 0.0002528 |
| 392–409 | 0.0004540 |

The increases bracket the first low-budget slab cuts of the first ResNet block, near x=314 for its shortcut read and x=391 for its normalized input. These locations motivated testing `ChildSource.get()`, which planned projection tiles starting at the requested parent box. Fixing tile membership and GEMM row position produced identical before/after fields at each budget on this input. [Per-x counts and squared errors](../../projects/gpu-jobs/fix-hi3d/field-error-by-x.npy)

---

## ▌ Decoder arithmetic

| Hi3D source | Change |
|---|---|
| `sparc3d/models/autoencoders/streamed.py:570` | Pass the whole-level `large` decision into every flex convolution, including windows individually below the limit. |
| `sparc3d/ops/sparse_backend.py:490` | Ordinary calls still measure their own input. Streamed calls use the supplied decision. |
| `sparc3d/ops/sparse_backend.py:381` | Store the first half of the kernel offsets. The reverse of a valid source/target pair supplies its mirror. |
| `sparc3d/ops/sparse_backend.py:454` | Initialize from the center, accumulate each offset followed by its mirror in CUDA order, then add bias. Chunk and pad all large products to 65,536 rows so slab boundaries cannot change the GEMM height. |
| `sparc3d/models/autoencoders/streamed.py:638` | Plan the HIP child projection's 96 MiB tiles once over the whole parent level. Each requested box reads intersecting complete tiles, recomputes the same parent rows in the same positions and gathers its children in level order. CUDA keeps its existing window-local tiling. |

The CPU fixture in `tests/test_review_regressions.py:46` uses an 18-row FP32 level and a 72-byte threshold. Both split windows contain 12 rows, including halo. At the interior point the former ascending-offset sum is **1.0**. Both fixed outputs match the complete field from the production CUDA-order `large_conv()` running on CPU with independently generated native-format pairs. The test also observes the actual matrix multiply heights, with a four-row test chunk for tails. A second fixture checks direction, bias and output dtype against dense `conv3d` on 37 unordered occupied points.

The new test in `tests/test_review_regressions.py:113` makes a child's value depend on both GEMM height and the parent's row position. It reproduces window-dependent output with the former planner. The patched HIP path matches the upstream whole-level tiling for overlapping halos, odd bounds, pruned children, y-strips and an empty box. This deliberately shape-sensitive CPU projector exercises addressing independently of the host BLAS.

---

## ▌ Vendor dispatch and fused tolerance

| Finding | Source in Hi3D | CPU result |
|---|---|---|
| Old 6, sparse convolution | `sparc3d/ops/sparse_backend.py:27` | Mock HIP selects `flex_gemm` with importable `spconv.pytorch`, even with an inherited `spconv` override. Mock CUDA retains its existing backend selection. |
| Old 6, sparse attention | `sparc3d/nn/sparse/attention/backend.py:16` | HIP bypasses the NVIDIA capability gate and wheel import. With an importable wheel, mock CUDA selects FlashAttention at SM 80 and SDPA at SM 75. The existing HIP int8 hook checks the actual gfx target. |
| Old 7, modulated norm | `sparc3d/nn/fused.py:272`, `:318` | For addends 1 and −0.9990234375, a 0.0009765625 output error fails the upstream CUDA predicate and passes the HIP predicate. Both reject a 0.00390625 error. |

The shared Omni-Texture imported-GLB repair remains an intentional CUDA behavior change. Its three regression cases pass. [Imported-mesh repair](texturing.md)

---

## ▌ CPU verification

Run from the superproject root.

```sh
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=code/hi3d code/venvs/pixal3d/bin/python -B -m unittest discover -s code/hi3d/tests -v
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 code/venvs/pixal3d/bin/python -B code/tests/test_hi3d_bisection.py -v
code/venvs/hub/bin/python -B -m pytest -q code/tests/test_omnitexture_import.py
code/venvs/pixal3d/bin/python -B rocm-tests/tools/attn_hi3d_test.py -v
```

| Suite | Passed |
|---|---:|
| Hi3D regressions in `code/hi3d/tests/test_review_regressions.py` | 5 |
| Bisection regressions in `code/tests/test_hi3d_bisection.py` | 3 |
| Existing imported-mesh regression | 3 |
| Existing Hi3D launcher attention-hook regression | 1 |

The scratch-hub preflight imported the bunker picture, served it back and saved Hi3D settings through the in-process API with a mock card. The capture tap round-tripped the pass-three tensors and preserved the first sample on retry. The field comparator accepted identical finite data and rejected separate numeric, NaN, coordinate and identical-window controls. The drone timing parser recovered the archived **147.2 s** item time.

The initial scratch preflight requested an installer pin receipt unavailable for the pre-existing local models. The job now checks the installed model files and Hi3D sizes directly, and records the existing venv in its private hub inventory. Its evidence covers inference with the existing install.

---

## ▌ Completed RX verification batch

The completed batch reused the checksummed capture, ran the two budgets in fresh processes and then ran the drone through `run_pixal3d_batch.py`. The `verify.ixhFtN` directory contains `replay.path`, `drone.path`, `status.json` and `job.log`. All attempts live under `projects/gpu-jobs/fix-hi3d/`.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /usr/bin/systemd-run --user --scope -q -p MemoryMax=25G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/rocm-tests/tools/hi3d_fix_job.sh verify
```

| Job | Estimate (min) | Evidence produced |
|---|---:|---|
| Replay before meshing | 1–2 | `decode.json` for both budgets with actual windows, old/fixed projection differences, sweep fingerprints and memory peaks. `comparison.json` checks coordinates, transform and all 40 channels bitwise. |
| Warm drone through `run_pixal3d_batch.py` | 3–6 | `timing.json`, `components.json`, launcher log and GLB. Same reference bytes, seed 42, resolution 1536 and 4096² texture as the archived control. |

In each decode, the probe at `rocm-tests/tools/hi3d_field_replay.py:27` reruns the second slab's child projection in the first final-level ResNet block using the previous local tiling, the very same weights, input store and autocast context. It compares every projected element and records both sets of parent ranges. The decoder consumes the fixed result. Diagnostics also hash every 1,024th absolute row before moments and on entry to and exit from large convolutions, plus all normalization means and inverse standard deviations. These hashes locate an early observed difference. Acceptance uses the full finite fields and actual distinct partitions. Replay timing includes the probes.

If the cross-budget comparison fails, the batch automatically repeats 8,192 MiB once in a fresh process and writes `repeat-comparison.json`, requiring an identical partition for this control. The batch still reports the initial failure and proceeds to the drone. CPU preflight checked both comparison modes, signed-zero rejection, the old/fixed probe on synthetic parent features and all four replay/drone success and failure combinations.

The older bunker run reached **6,635,452** decoded points on pass three. The warm optimized drone baseline reached 3,327,598, below the 4,194,304-row threshold for 128 FP32 channels. Its archived GLB had 293,800 faces in one welded piece and its launcher batch took 173.7 s. The drone job uses the shared driver's `--attempt-dir` option and labels connected components under an 8 GiB no-swap scope. [Drone baseline](hi3d-attention.md)

All models are local. Model download size is **0 GB**. Two complete dumps take about 2.3 GB, plus about 1.1 GB if the repeat is needed.

---

## ▌ Remaining work

- Use the RX bisection to identify the first differing operation in sweep 15, correct it, and verify both complete fields before meshing.
- On the eventual RTX with the fork installed, run `sparc3d.nn.fused.check(torch.device("cuda"))` and require its success flag. The CPU predicate check covers the cancellation decision only. For a checkout with this layout, the exact invocation is below.
- Parent `c58504d` contains the gitlink for `71a1852`. Future publication needs the verified Hi3D source and its parent pin. The installed HIP wheels can be reused.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock env PYTHONPATH=/home/ryan/spellcast3d-rocm/code/hi3d /home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python -c 'import torch; from sparc3d.nn import fused; assert torch.version.cuda and not torch.version.hip; ok, why = fused.check(torch.device("cuda")); print(ok, why); raise SystemExit(int(not ok))'
```
