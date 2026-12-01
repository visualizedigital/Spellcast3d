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

The classifier records each tested shell's face count, full-precision fraction of points seeing out, keep decision, overall removal plan and any classifier fallback in `classifier.json`. The corresponding `rays-<piece>.npz` holds the sampled origins, shared directions and hit/miss results. Shells discarded by the size gate or judged by signed volume alone receive no cavity rays. A point sees out if at least one of its 1,024 rays escapes. A shell is classified as a hollow if at least 70% of its sampled points see out.

CPU launcher geometry tests with the card hidden passed (30 tests in `code/tests/test_pixal3d_glb.py`). The current-int8 GPU capture and same-array replay are pending. A HIP-specific defect has not been established.
