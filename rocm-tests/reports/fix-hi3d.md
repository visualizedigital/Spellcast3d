# Hi3D review fixes on ROCm

Reviewed 2026-12-01 on parent `c28c5d8`, Hi3D `03695b6`, with the working-tree changes below. **The CPU cancellation fixture now gives 0.0 for both one slab and two haloed slabs.** The full RX decoded-field comparison and drone rerun await the host.

## ▌ Decoder arithmetic

| Hi3D source | Change |
|---|---|
| `sparc3d/models/autoencoders/streamed.py:570` | Pass the whole-level `large` decision into every flex convolution, including windows individually below the limit. |
| `sparc3d/ops/sparse_backend.py:490` | Ordinary calls still measure their own input. Streamed calls use the supplied decision. |
| `sparc3d/ops/sparse_backend.py:381` | Store the first half of the kernel offsets. The reverse of a valid source/target pair supplies its mirror. |
| `sparc3d/ops/sparse_backend.py:454` | Initialize from the center, accumulate each offset followed by its mirror in CUDA order, then add bias. Chunk and pad all large products to 65,536 rows so slab boundaries cannot change the GEMM height. |

The CPU fixture in `tests/test_review_regressions.py:46` uses an 18-row FP32 level and a 72-byte threshold. Both split windows contain 12 rows, including halo. At the interior point the former ascending-offset sum is **1.0**. Both fixed outputs match the complete field from the production CUDA-order `large_conv()` running on CPU with independently generated native-format pairs. The test also observes the actual matrix multiply heights, with a four-row test chunk for tails. A second fixture checks direction, bias and output dtype against dense `conv3d` on 37 unordered occupied points.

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
code/venvs/hub/bin/python -B -m pytest -q code/tests/test_omnitexture_import.py
code/venvs/pixal3d/bin/python -B rocm-tests/tools/attn_hi3d_test.py -v
```

| Suite | Passed |
|---|---:|
| New Hi3D regressions in `code/hi3d/tests/test_review_regressions.py` | 4 |
| Existing imported-mesh regression | 3 |
| Existing Hi3D launcher attention-hook regression | 1 |

The scratch-hub preflight imported the bunker picture, served it back and saved Hi3D settings through the in-process API with a mock card. The capture tap round-tripped the pass-three tensors and preserved the first sample on retry. The field comparator accepted identical finite data and rejected separate numeric, NaN, coordinate and identical-window controls. The drone timing parser recovered the archived **147.2 s** item time.

The initial scratch preflight requested an installer pin receipt unavailable for the pre-existing local models. The job now checks the installed model files and Hi3D sizes directly, and records the existing venv in its private hub inventory. This run exercises inference. It does not test a fresh install or certify weight hashes.

---

## ▌ RX jobs and acceptance

Run these separately under the shared lock. Each prints its attempt directory under `projects/gpu-jobs/fix-hi3d/` and writes `job.log` there. The replay uses the capture's frozen pass-three file. The drone can run independently.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/hi3d_fix_job.sh capture
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/hi3d_fix_job.sh replay
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/hi3d_fix_job.sh drone
```

| Job | Estimate (min) | Evidence produced |
|---|---:|---|
| Bunker through the scratch hub | 8–20 | `hub-gpu-result.json`, served GLB checksum, completed flex and SDPA calls in launcher log, frozen `bunker-p3.pt` and SHA-256. |
| Replay before meshing | 3–15 | `decode.json` for 12,288 and 8,192 MiB with actual large-window sizes, sweep timings and memory peaks. `comparison.json` with coordinates, matrix and all 40 field channels checked bitwise. |
| Warm drone through `run_pixal3d_batch.py` | 3–6 | `timing.json`, `components.json`, launcher log and GLB. Same reference bytes, seed 42, resolution 1536 and 4096² texture as the archived control. |

The capture uses `hi3d_capture_hub.py:16` and the existing Phase 2 hub API driver. Observation hooks are confined to a private source copy. The replay uses production Hi3D from this checkout in two fresh processes. It requires the same latent hash, different actual large-convolution windows, finite fields and zero differing elements. On mismatch it preserves both complete fields for diagnosis. The before-meshing check and its comparator are in `rocm-tests/tools/hi3d_field_replay.py:25` and `:79`.

The older bunker run reached **6,635,452** decoded points on pass three. The warm optimized drone reached 3,327,598, below the 4,194,304-row threshold for 128 FP32 channels. Its archived GLB had 293,800 faces in one welded piece and its launcher batch took 173.7 s. Those figures are baselines. Fresh timing and component count are pending. The drone job uses the shared driver's `--attempt-dir` option and labels connected components under an 8 GiB no-swap scope. [Drone baseline](hi3d-attention.md)

All models are local. Model download size is **0 GB**. At the archived bunker row count the two dense field dumps plus their sparse coordinates occupy about 2.3 GB in total.

---

## ▌ Remaining work

- Record RX replay equality, backend calls, drone time and welded component count after the three host jobs.
- On the eventual RTX with the fork installed, run `sparc3d.nn.fused.check(torch.device("cuda"))` and require its success flag. The CPU predicate check covers the cancellation decision only. For a checkout with this layout, the exact invocation is below.
- Staging the four Hi3D source changes and its test failed because the submodule index is read-only. The manager owns the Hi3D commit and the parent gitlink update. The parent job tools and report are prepared separately. Future release packaging needs the updated source revisions. This change requires no rebuilt wheel.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock env PYTHONPATH=/home/ryan/spellcast3d-rocm/code/hi3d /home/ryan/spellcast3d-rocm/code/venvs/pixal3d/bin/python -c 'import torch; from sparc3d.nn import fused; assert torch.version.cuda and not torch.version.hip; ok, why = fused.check(torch.device("cuda")); print(ok, why); raise SystemExit(int(not ok))'
```
