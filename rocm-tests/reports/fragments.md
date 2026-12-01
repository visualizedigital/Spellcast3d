# Pixal3D loose fragments on ROCm

The **joined inner-shell cut** creates the current AMD barn's fragments. It split one remesh component into 28,139 face-bearing pieces. Normal cleanup left 185 pieces in the GLB. On the same decoded and remeshed arrays, preserving the two joined shells while still removing separate inner shells left **2 pieces** before UVs. The RTX 4090 GLB also has 2. Seed 42, resolution 1536, staged launcher, 300,000-face target.

## Barn results, 2026-12-01

| Stage | AMD pieces | Keep joined shells | AMD area outside largest (%) |
|---|---:|---:|---:|
| Decoded | 26 | 26 | 0.0077 |
| Dual contouring | 128 | 128 | 0.3605 |
| Inner-shell cut | 28,171 | 35 | 4.6187 |
| Simplify | 264 | 2 | 1.9743 |
| Deduplicate and repair | 264 | 2 | 1.9742 |
| Small-component filter | 185 | 2 | 1.9602 |
| Fill and remove degenerates, before UVs | 185 | 2 | 2.2665 |
| Exported GLB | 185 | Geometry-only replay | 2.2665 |

- The launcher removed 22,032 faces on separate inward shells and 1,301,267 faces joined to the visible surface. Applying its Boolean face mask on CPU reproduced the observed piece and face counts. The 3,019,232-face parent alone produced 28,139 children. Of the 28,138 smaller children, 20,682 were single triangles. The visible-face protection and size gate leave portions of the surface behind when the surrounding candidate faces go.
- Two complete geometry replays from the decoded array and two more from the frozen remesh reproduced both the raw remesh and the post-cut arrays byte for byte. All four and the launcher also had the same face-mask SHA-256 (`6b8ddcbb…`) and shell scores. **Simplification was the first varying stage**. The four replays finished with 184, 189, 186 and 179 pieces respectively. This variation changes the surviving count by ten, far below the effect of the cut.
- Keeping the joined shells removed the same 22,032 separate-shell faces. The final surface area was 4.09865 square model units, within 0.42% of NVIDIA's 4.08184. The normal AMD GLB has area 2.26370. The close exterior shape is compatible with a large difference in wall area.
- The current launcher logged int8 GEMMs for HR shape and texture (lines 40–44). It produced 185 pieces versus 85 in the archived pre-fix AMD run and 2 on the 4090. Its mean symmetric sampled surface distance to NVIDIA is **0.212%** of the AMD bounding-box diagonal (p95 **0.405%**), compared with 0.213% in the archive. One generation per arithmetic configuration cannot isolate int8's contribution.

### Did false ray hits decide the hollow?

**Neither sampled shell crosses the 70% keep threshold with independent Embree rays.** Each row uses the same 1,024 original points and 1,024 directions per point. At least 717 points must see out to keep a shell.

| Tested shell (faces) | CuMesh points seeing out | Embree points seeing out | Extra CuMesh hits / rays |
|---:|---:|---:|---:|
| 1,214,857 | 329 (32.13%) | 620 (60.55%) | 975 / 1,048,576 |
| 86,410 | 524 (51.17%) | 647 (63.18%) | 789 / 1,048,576 |

All 1,764 ray disagreements were in the same direction. The geometric reference changed 291 and 123 point votes, but still fell 97 and 70 votes short. The shared CuMesh determinant floor can produce this kind of false hit (CPU fixture below). The direct vote check holds candidate faces fixed. The earlier inside test uses the same triangle predicate to form candidates, so changing it can also change their connectivity and which points get sampled. This indirect effect has yet to be measured.

### What differs before cleanup?

The two launchers already had different sparse conditioning sizes in the high-resolution shape pass. The 30 projection blocks released 2,327 MiB on AMD and 2,321 MiB on the 4090. These numbers sum the actual output tensor bytes, rounded to MiB (`code/pixal3d/pixal3d/staged/parts.py:847`). For the same 30 blocks of 1,536 two-byte channels, this implies about 26,471–26,481 versus 26,403–26,413 sparse rows. The remesh face counts also differ (3,036,952 versus 3,018,016). The NVIDIA classifier spared a single 896,009-face hollow. The archive contains only its final GLB and log, so it cannot identify a particular opening or separate attention, decoding, candidate selection and platform arithmetic on common inputs.

An opt-in option supported by the barn control is to preserve joined shells on request while continuing to remove separate inward shells. A more selective option would roll back a proposed joined cut when the mask splits a previously connected parent into many surviving pieces. Keeping the walls costs surface area and uses part of the simplification budget for the interior. The upstream 70% default and the installed ROCm wheel are unchanged.

**Evidence.** Host run `projects/gpu-jobs/fragments/barn.JVWTb5/` (`launcher.log:53`, 204 s). The `replays.bQ5pGl/measure/` folder contains `launcher.json`, the four repeat measurements, `control.json`, per-shell ray results and `glbs.json`. `replays.bQ5pGl/parity/parity.json` contains the fresh surface-distance result.

## Archived comparisons

| Archived prop | Pieces (AMD / 4090) | Remesh faces removed (AMD / 4090) | Mean surface distance (% of diagonal) |
|---|---:|---:|---:|
| Barn | 85 / 2 | 1,384,208 / 12,394 | 0.213 |
| Silos | 59 / 10 | 1,117,688 / 1,144,709 | 0.187 |
| Bunker | 217 / 178 | 1,211,008 / 1,291,004 | 0.189 |

Distances above come from `rocm-tests/parity/parity.json`. The new CPU counts of face-bearing components confirmed every piece count in this table. None of these GLBs had an isolated welded label. For silos, the loose area was 1.4231% on AMD versus 0.0619% on NVIDIA even though the meshes had similar total area (2.48422 versus 2.48035). The silos stage of origin remains unmeasured.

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

On the smaller triangle the ray determinant is `2.5e-7`. The signed `1e-6` denominator floor shrinks both barycentric coordinates, so they pass the in-triangle test. See `third_party/cubvh/include/gpu/triangle.cuh:28` and `gpu/common.h:99` under the pinned CuMesh checkout. This tests the leaf predicate only. The same-input Embree comparison above measures its possible impact on the final vote. The microcase source and executable are under `projects/gpu-jobs/fragments/triangle-ref.*`.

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

## Reproduction

The manager ran `frag_job.sh capture barn`, `frag_job.sh replay barn` and `frag_job.sh measure barn` on the host under the shared GPU lock. The launcher needs the full-prop memory budget. Replay and mesh analysis use `MemoryMax=8G` and `MemorySwapMax=0`. All three exited 0. No NVIDIA intermediate dump is available for a same-input cross-vendor replay.

### Next host probe

One replay tests whether the denominator floor affects the earlier candidate selection. It starts at the captured AMD remesh, uses the decoded triangles for the BVH, and leaves the 70% rule active. First it retraces the exact original rays. Then it recomputes which faces are inside, retests the resulting shells, and runs normal cleanup through the pre-UV mesh. One short GPU pass and capped CPU checks, approximately 30–60 s total. Diffusion and texture baking are unnecessary here.

```bash
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/frag_job.sh predicate barn
```

The script puts the run in `projects/gpu-jobs/fragments/barn.JVWTb5/predicate.*/` and records the successful directory in `predicate.path`. `original-votes.json` compares individual stock and experimental rays to Embree at the original samples. `replay/geometry-*/classifier.json` contains the **new** candidate sizes, votes and actual removal plan. `new-votes.json` checks those newly sampled rays against Embree. `pieces.json` records the post-cut and final counts and areas. This fixes the remesh and decoded geometry, so any change in candidate membership or the cut mask belongs to post-processing.

`frag_build_predicate.py` built `projects/gpu-jobs/fragments/unclamped-v1/` offline from the installed wheel's retained HIP build. Only the leaf's clamped reciprocal is replaced with division by the actual determinant, with an exact-zero determinant treated as a miss. The bounding-box test, BVH builder, RNG and ray directions retain their original code. A control recompile reproduced the installed host and gfx1201 executable code sections. Comparing the control with the experiment, only the BVH GPU code object's executable section differed. The replay verifies both extension files against the build manifest and loads the private extension in its own process. No wheel was installed. All 37 CPU tests passed, including the original-versus-retraced ray comparison. The host result will determine whether joining different candidates changes the barn's hollow decision.
