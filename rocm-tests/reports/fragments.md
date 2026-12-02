# Pixal3D loose fragments on ROCm

The **joined inner-shell cut** creates most of the loose pieces on the captured AMD barn and silos. It split one connected remesh component into 28,139 pieces on the barn and 16,341 on the silos. Both captures used seed 42, resolution 1536, the staged launcher and a 300,000-face target.

| Prop | Current GLB pieces (AMD / RTX 4090) | AMD pieces with joined walls kept (pre-UV) | Current mean distance to RTX (% of diagonal) |
|---|---:|---:|---:|
| Barn | 185 / 2 | 2 | 0.212 |
| Silos | 53 / 10 | 3 | 0.188 |

**Recommendation.** Keep the upstream cleanup default and the installed ROCm wheel. For user consideration, propose an off-by-default **Preserve joined interior walls** setting that skips the joined cut and continues removing separate inward shells. The replay controls tested this behavior on fixed geometry. It preserved nearly the same total area as NVIDIA on the barn, but retained 41.8% more area than NVIDIA on the silos. Retained interior faces share the simplification and texture budgets. The option remains a proposal.

CuMesh's shared ray–triangle predicate produces false hits. Embree agreed with every original shell decision on both props. On the barn, correcting the denominator and recomputing candidate walls increased the final count to 357. These results support reporting the intersection error upstream. They give no basis for changing the HIP wheel or a global 70% cutoff.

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

Removing the shared determinant floor resolved **all 1,764 original ray disagreements** on these exact samples. It introduced three new disagreements. The private build matched Embree on every point vote and fell 97 and 70 points short of keeping the shells. This establishes a real geometric error in the shared predicate and rules it out as the deciding vote for either original shell.

The same private build then repeated the *entire* classifier on the frozen remesh, including the earlier inside test that forms the candidates. Both paths probed 1,408,273 faces, found 1,409,744 visible faces and removed 22,032 faces on separate inward shells.

| On the same barn remesh | Installed CuMesh | Private denominator change |
|---|---:|---:|
| Unseen faces classified inside | 1,326,842 | 1,254,934 |
| Joined faces cut | 1,301,267 | 1,216,449 |
| Pieces immediately after cut | 28,171 | 44,250 |
| Pieces before UVs | 185 (179–189 across four replays) | 357 |
| Area outside the largest piece before UVs (%) | 2.2665 | 3.4890 |

The newly formed candidates had 1,136,208 and 80,241 faces. The private build and Embree agreed on **634 and 595 points seeing out** (61.91% and 58.11%). Five individual rays disagreed out of 2,097,152. Neither shell reached the 717-point keep threshold. The denominator changed *which faces were cut* and increased fragmentation even though it removed 84,818 fewer faces. It did not change the hollow decision, directly or through candidate selection on this remesh.

### What differs before cleanup?

The two launchers already had different sparse conditioning sizes in the high-resolution shape pass. The 30 projection blocks released 2,327 MiB on AMD and 2,321 MiB on the 4090. These numbers sum the actual output tensor bytes, rounded to MiB (`code/pixal3d/pixal3d/staged/parts.py:847`). For the same 30 blocks of 1,536 two-byte channels, this implies about 26,471–26,481 versus 26,403–26,413 sparse rows. The remesh face counts also differ (3,036,952 versus 3,018,016). The NVIDIA classifier spared a single 896,009-face hollow. The archive contains only its final GLB and log, so it cannot identify a particular opening or separate attention, decoding, candidate selection and platform arithmetic on common inputs.

**Evidence.** Host run `projects/gpu-jobs/fragments/barn.JVWTb5/` (`launcher.log:53`, 204 s). The `replays.bQ5pGl/measure/` folder contains `launcher.json`, the four repeat measurements, `control.json`, per-shell ray results and `glbs.json`. `replays.bQ5pGl/parity/parity.json` contains the fresh surface-distance result.

## Silos results, 2026-12-01

The current int8 run had 81 face-bearing pieces at decode and 44 after remesh. The shell cut removed 420,398 faces on separate inward shells and 696,261 faces joined to the visible surface. Reapplying the exact removal mask on CPU reproduced the launcher counts. It removed 37 entire components and split one 2,540,092-face component into **16,341 children**, including 12,234 single triangles. The six other surviving components stayed connected.

| Stage | AMD pieces | AMD area outside largest (%) | AMD pieces with joined walls kept |
|---|---:|---:|---:|
| Decoded | 81 | 0.5007 | Same input |
| Dual contouring | 44 | 14.3546 | Same input |
| Inner-shell cut | 16,347 | 2.9198 | 7 |
| Simplify | 53 | 1.2024 | — |
| Deduplicate and repair | 53 | 1.2025 | — |
| Small-component filter | 53 | 1.2025 | — |
| Fill and remove degenerates, before UVs | 53 | 1.2831 | 3 |
| Exported GLB | 53 | 1.2831 | Geometry-only replay |

Simplification reduced the count to 53. Repair, small-component filtering and export each retained that count. On the frozen remesh, the control reproduced the stock candidate sizes and votes, then kept both joined walls while removing the same 420,398 separate-shell faces. Only 0.0072% of its final area lay outside the largest piece. Dashes denote unmeasured control stages.

| Tested silos shell (faces) | CuMesh points seeing out (of 1,024) | Embree points seeing out (of 1,024) | Extra CuMesh hits (of 1,048,576 rays) |
|---:|---:|---:|---:|
| 380,286 | 333 | 446 | 406 |
| 315,975 | 431 | 566 | 417 |

CuMesh and Embree both fell below the 717-point keep threshold on each shell. NVIDIA also cut joined faces (724,949) and removed a similar fraction of the remesh overall (38.73% versus AMD's 37.76%). The AMD mask shows how a cut leaves thousands of disconnected islands. The NVIDIA archive lacks intermediate arrays, so the location of its cuts and how many islands survived each later stage are unknown.

The current GLB had 53 pieces (archived AMD 59, RTX 4090 10). Its mean symmetric sampled distance to the 4090 GLB was **0.188% of the diagonal** (p95 0.383%). Its total area was 2.48289 square model units, within 0.11% of NVIDIA's 2.48035. Preserving the walls raised it to 3.51647 while lowering the piece count. Fewer pieces alone would therefore give a misleading picture of silos parity.

**Evidence.** Host run `projects/gpu-jobs/fragments/silos.OQ3w3r/`. The launcher logged active int8 GEMMs at `launcher.log:40`, the cut at `launcher.log:53` and completion in 172 s at `launcher.log:58`. The stage and parent/child measurements are in `origin/pieces.json`, the same-ray comparison in `origin/rays.json` and the GLB comparison in `origin/parity/parity.json`. The control's `classifier.json` records its forced keep decisions.

## Archived comparisons

| Archived prop | Pieces (AMD / 4090) | Remesh faces removed (AMD / 4090) | Mean surface distance (% of diagonal) |
|---|---:|---:|---:|
| Barn | 85 / 2 | 1,384,208 / 12,394 | 0.213 |
| Silos | 59 / 10 | 1,117,688 / 1,144,709 | 0.187 |
| Bunker | 217 / 178 | 1,211,008 / 1,291,004 | 0.189 |

Distances above come from `rocm-tests/parity/parity.json`. The new CPU counts of face-bearing components confirmed every piece count in this table. None of these GLBs had an isolated welded label. For silos, the loose area was 1.4231% on AMD versus 0.0619% on NVIDIA even though the meshes had similar total area (2.48422 versus 2.48035). The logs show both classifiers cut joined faces (695,196 AMD, 724,949 NVIDIA) in addition to separate shells (422,492 and 419,760 faces). Neither log reports keeping a hollow. The archives contain only the final meshes and logs. They cannot establish whether the silos already had loose parts before the cut.

- In the AMD barn, 24,848 of the removed faces were on separate inward-facing shells. The other 1,359,360 came from the joined-shell pass. On NVIDIA all 12,394 removed faces were on separate shells. It explicitly spared a hollow with 896,009 faces. See `projects/rocm-test/barn-1536/launcher.log:64` and `rocm-tests/nvidia/barn-1536/launcher.log:51`.
- The archived AMD barn and silos both logged the int8 compilation fallback. Their geometry reflects both the different attention arithmetic and the fallback. The original logs omit the actual sample fractions. They do not establish proximity to the 70% cutoff.
- The decoder uses a zero sign test for both subdivision and edge intersection in `sparse_unet_vae.py` and `fdg_vae.py`. No NVIDIA decoded arrays are present in the archive. A final textured GLB has already been remeshed, cut, repaired and simplified.

## Capture

Set `PIXAL3D_FRAGMENT_DUMP` to a scratch directory. Each geometry call gets a separate `geometry-*` folder, including retries. `_Glb._geometry` in `pixal3d_glb.py` captures decoded rows and the shell cut, simplify, non-manifold repair, small-component filter and final pre-UV stages. The installed remesh wrapper in `pixal3d_server.py` captures raw dual-contouring output before the cut. `shell-mask.npz` is indexed in that raw face order.

The classifier records each tested shell's face count, full-precision fraction of points seeing out, keep decision, overall removal plan and any joined-shell fallback in `classifier.json`. A whole-classifier fallback writes `classifier-error.txt`. The corresponding `rays-<piece>.npz` holds the sampled origins, shared directions and hit/miss results. Small candidate components bypass the cavity vote, as do shells judged by signed volume alone. A point sees out if at least one of its 1,024 rays escapes. A shell is classified as a hollow if at least 70% of its sampled points see out.

Capture sites are `pixal3d_glb.py:692` (decoded through pre-UV), `pixal3d_server.py:1011` (raw remesh), `pixal3d_server.py:779` (individual rays) and `pixal3d_server.py:897` (shell votes). Failed diagnostic writes are logged separately so a full disk cannot trigger the classifier's fallback and change which faces it removes. The host runner flags incomplete captures.

## CPU findings

The pinned CuMesh intersection predicate can report a hit on the wrong side of a small triangle's diagonal. I compiled the original `Triangle::ray_intersect` and `safe_divide` functions as C++ on CPU from the wheel build checkout. Both headers match the pinned upstream revision `189950a5`.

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

### Completed barn predicate replay

The manager ran the following command on the host under a 12 GB outer cap. It completed in 30 seconds, including the capped CPU checks. It used the decoded triangles for the BVH, the captured AMD remesh and the normal 70% rule.

```bash
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/frag_job.sh predicate barn
```

Outputs are in `projects/gpu-jobs/fragments/barn.JVWTb5/predicate.3vdfN9/`. `original-votes.json` compares individual stock and experimental rays to Embree at the original samples. `replay/geometry-jogcfdod/classifier.json` contains the new candidate sizes, votes and removal plan. `new-votes.json` checks the newly sampled rays against Embree. `pieces.json` records the post-cut and final counts and areas.

`frag_build_predicate.py` built `projects/gpu-jobs/fragments/unclamped-v1/` offline from the installed wheel's retained HIP build. The leaf's clamped reciprocal was replaced with division by the actual determinant, with an exact-zero determinant treated as a miss. A control recompile reproduced the installed host and gfx1201 executable code sections. Comparing the control with the experiment, only the BVH GPU code object's executable section differed. The replay verified both extension files against the build manifest and loaded the private extension in its own process. All 37 CPU tests passed, including the original-versus-retraced ray comparison.

### Completed silos capture and control

The manager ran one capture, one fixed-remesh control and the measurements under the shared GPU lock from 16:04 to 16:07. The batch exited 0 under a 25 GB outer cap.

```bash
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/rocm-tests/tools/frag_job.sh origin silos
```

The script limited capture with `MemoryMax=24G` and replay, parity and mesh analysis with `MemoryMax=8G`. All scopes used `MemorySwapMax=0`.
