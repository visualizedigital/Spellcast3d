# Pixal3D loose fragments on ROCm

Seed 42, 1536, staged launcher, 300,000-face target. The archived barn runs took different branches of the joined-shell classifier. The logs establish that decision, but the exported meshes alone cannot identify the stage that created the extra components.

| Archived prop | Pieces (AMD / 4090) | Remesh faces removed (AMD / 4090) | Mean surface distance (% of diagonal) |
|---|---:|---:|---:|
| Barn | 85 / 2 | 1,384,208 / 12,394 | 0.213 |
| Silos | 59 / 10 | 1,117,688 / 1,144,709 | 0.187 |
| Bunker | 217 / 178 | 1,211,008 / 1,291,004 | 0.189 |

Counts and distances above come from `rocm-tests/parity/parity.json`. Its count includes isolated vertex labels. An independent count restricted to face-bearing components is needed at each stage.

- In the AMD barn, 24,848 of the removed faces were on separate inward-facing shells. The other 1,359,360 came from the joined-shell pass. On NVIDIA all 12,394 removed faces were on separate shells. It explicitly spared a hollow with 896,009 faces. See `projects/rocm-test/barn-1536/launcher.log:64` and `rocm-tests/nvidia/barn-1536/launcher.log:51`.
- The archived AMD barn and silos both logged the int8 compilation fallback. Their geometry reflects both the different attention arithmetic and the fallback. The original logs omit the actual sample fractions. They do not establish proximity to the 70% cutoff.
- The decoder uses a zero sign test for both subdivision and edge intersection in `sparse_unet_vae.py` and `fdg_vae.py`. No NVIDIA decoded arrays are present in the archive. A final textured GLB has already been remeshed, cut, repaired and simplified.

## Capture

Set `PIXAL3D_FRAGMENT_DUMP` to a scratch directory. Each geometry call gets a separate `geometry-*` folder, including retries. `_Glb._geometry` in `pixal3d_glb.py` captures decoded rows and the shell cut, simplify, non-manifold repair, small-component filter and final pre-UV stages. The installed remesh wrapper in `pixal3d_server.py` captures raw dual-contouring output before the cut. `shell-mask.npz` is indexed in that raw face order.

The classifier records each tested shell's face count, full-precision fraction of points seeing out, keep decision, overall removal plan and any joined-shell fallback in `classifier.json`. A whole-classifier fallback writes `classifier-error.txt`. The corresponding `rays-<piece>.npz` holds the sampled origins, shared directions and hit/miss results. Small candidate components bypass the cavity vote, as do shells judged by signed volume alone. A point sees out if at least one of its 1,024 rays escapes. A shell is classified as a hollow if at least 70% of its sampled points see out.

Capture sites are `pixal3d_glb.py:692` (decoded through pre-UV), `pixal3d_server.py:1011` (raw remesh), `pixal3d_server.py:779` (individual rays) and `pixal3d_server.py:897` (shell votes). Failed diagnostic writes are logged separately so a full disk cannot trigger the classifier's fallback and change which faces it removes. The host runner flags incomplete captures.

## CPU findings

The pinned CuMesh intersection predicate can report a hit on the wrong side of a small triangle's diagonal. I compiled the original `Triangle::ray_intersect` and `safe_divide` functions as C++ on CPU from the wheel build checkout. Both headers match the pinned upstream revision `189950a5`. This gives a concrete reason that a discrepancy between geometric ray tracing and the ROCm kernel would need further attribution.

The synthetic right triangle has vertices `(0,0,0), (s,0,0), (0,s,0)`. The ray starts at `(0.8s,0.8s,-0.1)` and travels along positive Z. Its true intersection with the plane is outside the triangle at both scales.

| Leg length | CuMesh predicate on CPU | Embree 4.4 on CPU | Analytic |
|---:|---|---|---|
| 0.0005 | Hit at distance 0.025 | Miss | Miss |
| 0.0020 | Miss | Miss | Miss |

On the smaller triangle the ray determinant is `2.5e-7`. The signed `1e-6` denominator floor shrinks both barycentric coordinates, so they pass the in-triangle test. See `third_party/cubvh/include/gpu/triangle.cuh:28` and `gpu/common.h:99` under the pinned CuMesh checkout. This tests the leaf predicate only. Whether enough real rays change a barn shell's vote depends on the actual triangles and BVH traversal. The microcase source and executable are under `projects/gpu-jobs/fragments/triangle-ref.*`.

## Replay and measurement

- `frag_replay.py replay` uses the launcher's remesher, visibility/ray classifier, simplifier, repairs and filter. It exits before charting. `--fixed-remesh` supplies the exact captured remesh while building the BVH from the original decoded triangles. The standalone `--joined-control` tests the effect of overriding the cavity vote, with the signed-volume pass and overall removal guard active.
- `frag_replay.py stats` reads GLBs or stage arrays. It rounds positions in float64 to six decimal places, connects faces sharing any welded corner and counts labels referenced by faces. Per-component areas use the original triangle coordinates. It records individual areas, face counts, array hashes and the area outside the largest component. CuMesh's own filter uses manifold face adjacency and a `1e-5` area cutoff, so its internal piece IDs have different semantics.
- For the shell cut, the tool also applies the recorded mask on the CPU and tracks which raw remesh components split or disappeared. This distinguishes real splits from a net count change caused by simultaneously removing entire shells. Hashes test row-for-row identity. Area and topology measurements remain necessary when native operations reorder rows.
- `frag_replay.py cpu-rays` traces the recorded rays in Embree against the decoded triangles. It reports disagreements separately for individual rays, point votes and each shell's 70% decision. The reference covers the hollow vote. It does not reproduce the remesher, visibility rasterizer or earlier candidate selection.

| CPU check | Result |
|---|---|
| Launcher geometry suite, `code/tests/test_pixal3d_glb.py` | 30 passed with the GPU hidden |
| Capture and replay with the launcher's CPU stand-ins | 2 passed, identical GLB with dump on/off, all seven snapshots identical on replay |
| `rocm-tests/tools/frag_test.py` | 5 passed, including a split with no net change in piece count and a failed probe write that preserves the ray vote |

Embree was installed in `projects/gpu-jobs/fragments/cpu-deps` with `code/venvs/pixal3d/bin/python -m pip install --no-deps --target projects/gpu-jobs/fragments/cpu-deps embreex==4.4.0.post1`. The integration test and its log are in the same scratch root. The production venv and wheels have received no installs from this task.

## Host measurements pending

Run in order from any directory on the workstation. Each attempt gets its own output folder under `projects/gpu-jobs/fragments/`. `barn.latest` points to the capture and its `replays.path` points to the comparison. The capture preserves both the batch driver's log and the launcher's log. Inspect the latter for an int8 fallback before attributing a result to the current arithmetic.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/frag_job.sh capture barn
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/frag_job.sh replay barn
/home/ryan/spellcast3d-rocm/rocm-tests/tools/frag_job.sh measure barn
```

| Phase | Output | Estimated time |
|---|---|---|
| `capture` | Current 1536 barn, seed 42, all stages and classifier probes | 3–6 min |
| `replay` | Two decoded-input runs, two fixed-remesh runs, opposite joined-shell vote, `parity_compare.py` against the 4090 | 3–8 min |
| `measure` (CPU only) | Stage counts, areas, split counts, Embree votes and archived-vs-current GLB counts | 2–8 min |

The replay, parity and full-mesh CPU analyses each run under `MemoryMax=8G` and `MemorySwapMax=0`. The full launcher uses the standard batch driver and its normal memory budget. The sandbox lacks the GPU and its user systemd bus rejects scope creation (`Failed to connect to bus: No data available`), so these host numbers are pending.

The first decision is whether applying the cut actually splits a parent into faces that survive filtering. Compare the fixed-remesh masks and CPU point votes next. A repeatable GPU vote that agrees with the independent CPU vote is evidence about the captured geometry. If the score sits near 70%, a possible opt-in experiment is to resample borderline shells before dropping them. A repeatable discrepancy requires examining the shared intersection predicate as well as the HIP kernels. A CUDA replay of the same arrays would directly test the platform difference. No HIP-specific defect or post-fix barn/silos result has been established.
