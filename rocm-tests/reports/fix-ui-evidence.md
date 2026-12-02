# ROCm review fixes — runner, parity evidence, hub UI and licences

Updated December 1, 2026. The RX 9070 XT completed multi-view, a two-item wave, interrupt/resume and forced spill through the hub. The CPU re-score covers all 20 archived pairs. The TriFlow packet matches the integrated gitlink and awaits owner delivery.

## Round 2

Finding 8 is closed locally. Six JSON records under `rocm-tests/evidence/` carry the cited measurements, source revisions and SHA-256 digests. Both reports link to these files. The records include the failed controls preceding the two successful host reruns.

| Run | Result available in a recursive checkout |
|---|---|
| Hi3D `verify.aLnKbM` | All six product controls passed, both budget partitions produced identical fields, and the drone took 147.6 s in one piece. The hashes for both complete field files agree. [Final verification](../evidence/hi3d-verify.json) |
| Earlier Hi3D runs | Bunker capture, first failed replay, fixed-budget repeat, earlier drone, full-row bisection and six isolated controls. [Diagnostic results](../evidence/hi3d-diagnostics.json) |
| Pixal3D hub modes | The original wave and resume passed, the first spill probe failed, and corrected spill job `j_aae03d52` passed in 82 s. All four GLBs matched their recorded hashes. [Hub results](../evidence/pixal3d-modes.json) |
| CPU geometry and materials | All 20 pairs retain both input hashes and the complete directional metrics. Serializing the results reproduces the original host JSON digest. [Parity results](../evidence/glb-parity.json) |
| Installer calibration | The archived version 3 cold run took 177.58 s. The warm run took 9.03 s, with 90 Triton hits and zero misses for the families it exercised. [Calibration results](../evidence/installer-calibration.json) |
| Installer provisioning | The two independent source-model manifests match, five wheels passed the cold and offline transfer checks, and the strict staging run produced a 2,717-entry Linux ZIP. [Provisioning results](../evidence/installer-provisioning.json) |

The hub records preserve each parent and Pixal3D revision reported at execution. The first hub's parent hash predates the history cleanup. Its driver revision in the current branch identifies the same scratch probe bytes. For Hi3D, the executed source hashes were checked against the listed child commits. The parity record identifies the scoring code and archived GLBs. Historical RTX weight identity remains unverified.

The public TriFlow test now rebuilds its 132,483,891-byte attachment from the pinned recursive Git source into a temporary directory and checks its digest, member bytes and file modes. A test run with only tracked delivery files, no payload and no private bundle passed. The owner can still verify the local bundle separately. [Delivery audit](../tools/test_delivery_evidence.py) · [Owner instructions](../triflow-delivery/README.md)

| CPU verification | Result |
|---|---|
| `code/venvs/hub/bin/python -m pytest -q rocm-tests/tools/test_public_evidence.py rocm-tests/tools/test_batch_evidence.py rocm-tests/tools/test_delivery_evidence.py` | 15 passed |
| Archive audit in an isolated copy of the public delivery files | 1 passed, all 449 members and four nested pins checked |
| Local evidence verification | 42 raw result-file hashes checked, 20 AMD/RTX GLB pairs rehashed, all local links in both reports resolved |

Round 2 changed the six linked JSONs, `rocm-tests/reports/{fix-hi3d,fix-ui-evidence}.md`, `rocm-tests/tools/{test_delivery_evidence,test_public_evidence}.py` and `rocm-tests/triflow-delivery/README.md`. The parent index is read-only in this sandbox. The owner retains contributor delivery and release publication.

## RX host results

The manager ran the scratch hub on gfx1201 from 20:17 to 20:21 PST with a 25 GiB memory limit. The first two attempts stopped during setup because the main checkout lacked the install state and model receipts. The manager installed the tools and wrote the receipts before this run. The pinned weights were already on disk. The hub used seed 42, resolution 1024 and texture size 2048. The recorded parent is `c58504de9f3d22d8e5d9b708e6e84fcf09923b45` and Pixal3D is `2741796f8e49a7187c83fbddf33f619c290150f2`. [Attempt results](../evidence/pixal3d-modes.json)

| Hub job | Result | Wall time (s) | Evidence |
|---|---|---:|---|
| `j_1effff48` | Multi-view and two-item wave passed | 140 | Both IDs appear in `ss` wave 1 of 1. The two-view prop reported `multi` and the one-view prop reported `single`. |
| `j_50e6e540` | Interrupt and resume passed | 73 | The new launcher PID resumed the same work directory at `finish`. |
| `j_d593ac99` | Probe error | 7 | The allocator rejected the unindexed `cuda` argument before the forced allocation. The overall batch exited 1. |
| `j_aae03d52` | Forced spill rerun passed | 82 | Normal and tight allocator OOMs at `ss`, then `prop_spilled` and completion. |

The driver parsed each completed GLB and compared the file served by the hub to the local file. All four saved GLBs matched their recorded SHA-256 on re-read. [Per-job results and GLB digests](../evidence/pixal3d-modes.json)

| Prop | Views | GLB bytes | SHA-256 |
|---|---:|---:|---|
| `p_f2c040`, wave | 2 | 10,221,752 | `83fa95e31512ed243bf0aa950f481073c0a26c559cf518fb15f4a8d18e1ae96a` |
| `p_20f849`, wave | 1 | 10,653,280 | `ed48ca0230425b89b9123d161094dbc3e7c5657d7e208aa2156d16e358d19476` |
| `p_722703`, spill rerun | 1 | 10,692,972 | `f8969229f712447077a921c9ebe070030c0619a01f2de658a37ed0ad74b28f79` |
| `p_53c715`, resumed | 1 | 10,718,752 | `55acf9296f4c324dfe95dc06fd63b375082ab1657476325b20bda2eae399b522` |

The multi-view and single-view wave props reported **73.1 s** and **50.3 s** respectively. During the resume case, PID `3898944` verified the **2,934,916-byte** checkpoint after `tex`, recorded SHA-256 `8476354ac52b3d6176b392adf70f8b065f2abc8fb7addba346814fca08a37c9f` and exited. PID `3915467` emitted `prop_resumed`, executed only `finish`, and skipped `cutout`, `camera`, `features`, `ss`, `cond_lr`, `lr`, `upsample`, `cond_hr`, `hr` and `tex`. [Event trace](../evidence/pixal3d-modes.json)

### Forced spill rerun

On parent `feb0c87` and Pixal3D `2741796`, the manager ran `--case spill` in `modes-osunllkv`. The scratch probe capped device 0. Both `normal` and `tight` allocations raised OOM at `ss`. The engine emitted `prop_spilled` and finished the single-view prop in **61.7 s**. The hub completed the job in 82 s and served the verified GLB. This establishes allocator retry and uncapped completion. Physical shared-memory consumption under WSL was unmeasured. [Retry events and output digest](../evidence/pixal3d-modes.json)

## Evidence by finding

| Finding | Implementation | CPU verification |
|---|---|---|
| P1 #7 · runner | `run_pixal3d_batch.py:24` parses GLB headers and triangle geometry. `submit()` refuses previous output, checks HTTP status and `validate_result()` checks every requested ID. Attempts have separate work and mesh paths. `amd_runs.sh` propagates errors. | Six process-level negative tests passed, including partial batch success, cancellation, stale output, malformed geometry, HTTP 503 and the shell exit code. Scratch hub setup and both image-upload paths passed on CPU. |
| P2 old-9 · metrics | `parity_compare.py` uses area-weighted sampling with seeds 42 and 43. libigl finds the closest point on an actual target triangle. It reports both directed and pooled mean/p95, total area, welded face-bearing components and largest face share. `--metrics-only` imports no GPU modules. | Three CPU fixtures passed. An identical mesh had p95 below 1e-14. A 0.25-unit sheet separation gave 0.25/√2 in both directions. Independently changing alpha, metallic or roughness produced unit MAE in that channel and zero in the other two. |
| P2 old-10 · Qwen | `adapters/qwen.py:355` owns the backend capability. `server.py` exposes it with the status. Both stage switches, active-speed text and the pending-change handler consult it. The Images panel responds to later status changes. | AMD stayed on MMQ for both stages, including old saved fast settings. Mocked UI changes produced zero writes and zero restarts. CUDA's existing confirmation test still records one stop/start per accepted change on a running engine. |
| P2 old-14 · nvdiffrast | Restored all six missing notice lines in the copied `Util.inl`. `LICENSE.txt` beside the patch is the pinned licence. `check_notices.py:10` validates the 15 copied files against the original notices and the complete wheel licence against Git. The build runs it before moving the wheel. | Patch applied to `933724c7d81c58f0231cb5d5e8bc70024ac01b29`. All 15 notices and all 4,445 licence bytes passed. Test copies with a truncated notice or licence failed. |
| P2 old-15 · source | `shell/header.js:42` displays “Source code”. `server.py` derives the pinned fork tree URL from the deployed Git HEAD at startup. For a gitless export, set `SPELLCAST_SOURCE_REVISION` to its exact 40-digit parent commit. | A headless Chromium client opened the remote-enabled hub at `artist.test` and found the visible link to the checkout SHA. Fresh local clones resolved the parent’s recursive gitlinks. Verification of external access to the final revision awaits publication. |
| P1 #2 · TriFlow | `code/triflow/CHANGES.md:11` identifies Visualize Digital’s fork and dates this edit, preserving the earlier Spellcast3D entries and release notice. The release fallback in `code/tests/test_triflow_launcher.py:39` matches the parent’s integrated pin. | The existing recursive byte audit on the integrated checkout returned no differences and verified all four nested pins. An independent test compared archive members with their Git blob IDs and modes, plus the attached supplement and archive digest. |

The PBR metrics compare each sample with its nearest point on the other mesh. They interpolate UVs barycentrically and read base-colour alpha, metallic–roughness blue for metallic, and green for roughness, including scalar factors. Each direction reports channel means and MAE on a 0–1 scale, alpha mode and cutoff. Distances use the AMD bounding-box diagonal in both directions. Area is in squared model units. The exporter produces one textured mesh instance per prop. The tool rejects an ambiguous multi-instance scene. CPU dependency `libigl==2.6.1` was installed to the ignored job directory.

## CPU re-score of archived GLBs

The host ran `rescore_glbs.sh` under an 8 GiB CPU scope with swap disabled. It completed **20 pairs** at 200,000 surface points per direction, or **8,000,000** point-to-triangle queries. Seeds were 42 for AMD→RTX and 43 for RTX→AMD. The JSON records the reference ID, both GLB hashes, scores for each direction, PBR means, and largest-component face shares. [Full results](../evidence/glb-parity.json)

The current barn (`barn-frag`) measured **44.542% less surface area** than its archived RTX reference, 2.263704 versus 4.081844 square model units. It had **185 versus 2** components. Mean distance was 0.06572% of the AMD diagonal from AMD to RTX and 0.17750% in reverse. The pooled **0.12161%** mean and **0.36368%** p95 measure surface proximity. Area and fragmentation remain material geometry differences.

| AMD asset | Pooled mean / p95 (% AMD diagonal) | Area change vs RTX (%) | Components AMD / RTX |
|---|---:|---:|---:|
| `barn-frag` | 0.12161 / 0.36368 | -44.542 | 185 / 2 |
| `silos-frag` | 0.11301 / 0.34239 | 0.102 | 53 / 10 |
| `barn-1536` | 0.12449 / 0.37023 | -45.856 | 85 / 2 |
| `bunker-1536` | 0.11730 / 0.39158 | 2.962 | 217 / 178 |
| `heavy-1536` | 0.20216 / 0.64255 | 4.637 | 87 / 59 |
| `silos-1536` | 0.11276 / 0.34144 | 0.156 | 59 / 10 |
| `barn-hi3d` | 0.07710 / 0.24274 | 0.053 | 1 / 1 |
| `bunker-hi3d` | 0.09541 / 0.29380 | 0.917 | 1 / 1 |
| `heavy-hi3d` | 0.29588 / 0.70836 | 1.531 | 1 / 1 |
| `silos-hi3d` | 0.10506 / 0.29944 | -0.597 | 1 / 2 |
| `heavy-hi3d-warm` | 0.29657 / 0.70890 | 1.525 | 1 / 1 |
| `barn-hi3d-int8` | 0.07418 / 0.23460 | 0.067 | 1 / 1 |
| `heavy-hi3d-fused` | 0.29615 / 0.70137 | 1.979 | 1 / 1 |
| `heavy-hi3d-int8` | 0.29810 / 0.69568 | 2.386 | 1 / 1 |
| `heavy-hi3d-prof` | 0.29631 / 0.70855 | 1.527 | 1 / 1 |
| `heavy-hi3d-prof2` | 0.29640 / 0.70878 | 1.528 | 1 / 1 |
| `attn-barn-after-KvAtN2` | 0.10817 / 0.28260 | -0.707 | 1 / 1 |
| `attn-barn-before-oWGlK3` | 0.07410 / 0.23483 | 0.060 | 1 / 1 |
| `attn-drone-after-16P6tY` | 0.29468 / 0.69996 | 1.981 | 1 / 1 |
| `attn-drone-before-HD1xMK` | 0.29546 / 0.69478 | 1.499 | 2 / 1 |

Every stored material used `OPAQUE` with cutoff 0.5. The largest pooled channel errors were **0.17313** for bunker Hi3D alpha, **0.14717** for fused heavy Hi3D metallic, and **0.05050** for barn-1536 roughness. Alpha MAE here measures the stored channel even when the material renders opaque. The RTX files are historical, and weight identity between runs remains unverified.

| AMD asset | Alpha MAE (0–1) | Metallic MAE (0–1) | Roughness MAE (0–1) |
|---|---:|---:|---:|
| `barn-frag` | 0.00100 | 0.00195 | 0.04846 |
| `silos-frag` | 0.00091 | 0.00004 | 0.00404 |
| `barn-1536` | 0.00100 | 0.00007 | 0.05050 |
| `bunker-1536` | 0.00108 | 0.00335 | 0.01890 |
| `heavy-1536` | 0.00134 | 0.01949 | 0.01363 |
| `silos-1536` | 0.00091 | 0.00005 | 0.00385 |
| `barn-hi3d` | 0.00125 | 0.00015 | 0.00015 |
| `bunker-hi3d` | 0.17313 | 0.00054 | 0.00043 |
| `heavy-hi3d` | 0.00196 | 0.03902 | 0.01122 |
| `silos-hi3d` | 0.00104 | 0.00018 | 0.00014 |
| `heavy-hi3d-warm` | 0.00192 | 0.01668 | 0.01619 |
| `barn-hi3d-int8` | 0.00111 | 0.00017 | 0.00017 |
| `heavy-hi3d-fused` | 0.00192 | 0.14717 | 0.00781 |
| `heavy-hi3d-int8` | 0.00189 | 0.06378 | 0.02951 |
| `heavy-hi3d-prof` | 0.00195 | 0.05370 | 0.01994 |
| `heavy-hi3d-prof2` | 0.00186 | 0.04551 | 0.01231 |
| `attn-barn-after-KvAtN2` | 0.00114 | 0.00015 | 0.00016 |
| `attn-barn-before-oWGlK3` | 0.00111 | 0.00018 | 0.00016 |
| `attn-drone-after-16P6tY` | 0.00192 | 0.07565 | 0.00946 |
| `attn-drone-before-HD1xMK` | 0.00199 | 0.04860 | 0.02573 |

## Distribution and delivery

The existing wheel SHA-256 is `a2d0e3980e94352f886870c8f7b66606ae5dc9f6fadf4d120514d2745ad0547f`. Its native binary, packaged Python, metadata and licence already match the installation. The complete licence SHA-256 is `ce20436c2730611757d3c7ed2b4d9bef8315a8a0af0540ff8baa5dce7a94f5da`. The notice correction changes a comment in distributed source. This required neither a wheel rebuild nor a venv reinstall. Ship the licence beside the corrected source patch and retain the verified licence in the wheel.

The local contributor packet is under `rocm-tests/triflow-delivery/`. The owner sends the **132,483,891-byte** archive and `CHANGES.md` to the Exhibit A contributor through an accepted channel. `cover-note.md` is a draft. The owner records the sent revision, digest, recipient, date, channel and delivery record. Transmission is outstanding.

| TriFlow identifier | Value |
|---|---|
| TriFlow gitlink in the parent project | `643d8dcbc56f637d5ea00b36ea7135b63688c2a4` |
| Prerequisite TriFlow commit | `cfd3fdb62118b0d7795ee638d611df55f198cc38` |
| Recursive source archive SHA-256 | `df4be7ce2cc4c99ab205047cc088c2f67f093be3f48d246039c89d913f8c0341` |
| Verified documentation bundle | `rocm-tests/triflow-delivery/documentation.bundle` |

The manager integrated the re-authored TriFlow commit. The regenerated archive has the same SHA-256 because the source tree is byte-identical. The checkout audit passed with both the integrated gitlink and the gitless release fallback. The archive audit verified all **449 members**, their modes and blob bytes, all four nested gitlinks, the supplement, archive length and SHA-256. The bundle advertises exactly the integrated revision at `refs/heads/rocm`, and `git bundle verify` passed against its prerequisite.

The owner retains the bundle locally. The current parent branch excludes it. The packet uses the noreply revision.

For the public source offer, publish all needed child commits before making the final parent available and verify access from a clean external client at the final header URL. A gitless deployment needs its source revision supplied. The historical RTX outputs remain upstream measurements with unverified weight identity. The LATO.2 dense FP64 oracle tests the AMD convolution. A same-input cross-vendor LATO.2 bunker and matched Forge/Omni-Texture output remain outstanding. Full Qwen, FLUX.3 and a genuine HIP fast matmul mode also remain unverified. The manager owns these handoff updates in `PORTING-ROCM.md`.

## Follow-up checks and changed files

| CPU check | Outcome |
|---|---|
| `code/venvs/hub/bin/python -m pytest -q rocm-tests/tools/test_batch_evidence.py` | 8 passed. A simulated current device index of 2 reached the cap setter on the normal and tight attempts. The uncapped call reached the original stage. |
| `PYTHONPATH=code code/venvs/hub/bin/python -m pytest -q rocm-tests/tools/test_delivery_evidence.py::test_triflow_attachment_matches_git_blobs_and_four_nested_pins code/tests/test_triflow_launcher.py::test_triflows_checkout_is_byte_identical_to_its_commit` | 2 passed. The archive, bundle ref, draft note, README filename and recursive checkout matched the parent gitlink. |
| Same checkout audit with `paths.ROOT` set to a fresh gitless directory | Passed against release fallback `643d8dc` and all four nested revisions. |
| Offline scratch-hub setup and archived event checks | The current launcher accepted the corrected probe. The wave and resume traces passed the driver's evidence checks again. |

| Follow-up paths in the parent project | Files |
|---|---|
| `code/tests/` | `test_triflow_launcher.py` |
| `rocm-tests/tools/` | `pixal3d_mode_job.py`, `pixal3d_mode_probe.py`, `test_batch_evidence.py`, `test_delivery_evidence.py` |
| `rocm-tests/triflow-delivery/` | `README.md`, `cover-note.md`, `documentation.bundle`, `manifest.json`, `pack.py` |
| `rocm-tests/triflow-delivery/payload/` (ignored) | Regenerated `triflow-643d8dcbc56f637d5ea00b36ea7135b63688c2a4.tar.gz`. Removed the superseded archive after a byte comparison. |
| `rocm-tests/reports/` | `fix-ui-evidence.md` |

Parent `468cc5a` integrated the spill probe and packet follow-up. The TriFlow child commit and parent gitlink are integrated.

## Original checkpoint checks and changed files

- Tests under `rocm-tests/tools/` use the hub interpreter for `test_batch_evidence.py`, `test_delivery_evidence.py` and `test_hub_evidence.py`. Use the Pixal3D interpreter with the scratch libigl target for `test_parity_compare.py`. The remote-browser test uses scratch Playwright and Chromium with GPU disabled.
- `node --test code/tests/web/batch.test.mjs` passed **28/28**. All **45** Images subtests passed. Running the entire Images file reports one asynchronous `el.remove` error from its pre-existing Smart Mask fixture after its test ends. The unmodified HEAD copy reproduced the same failure with its 44 original subtests.
- Outside the assigned path list, `code/spellcast/server.py` passes the source revision and Qwen capability to the UI. `code/tests/web/{batch,images}.test.mjs` updates the existing status fixtures and exercises their actual DOM events. The overlapping wheel-builder architecture check belongs to the installer worker.

| Repository or directory | Changed files |
|---|---|
| TriFlow submodule | `CHANGES.md` |
| `code/spellcast/` | `server.py`, `adapters/qwen.py`, `static/js/shell/header.js`, `static/js/stages/faster.js`, `static/js/stages/images.js` |
| `code/tests/` | `test_triflow_launcher.py`, `web/batch.test.mjs`, `web/images.test.mjs` |
| `code/release/wheels-rocm/nvdiffrast/` | `LICENSE.txt`, `nvdiffrast-rocm.patch`, `check_notices.py`, `build_nvdiffrast_rocm.sh` |
| `rocm-tests/tools/` | `amd_runs.sh`, `attn_hi3d_job.sh`, `frag_job.sh`, `run_pixal3d_batch.py`, `parity_compare.py`, `rescore_glbs.sh`, `pixal3d_mode_job.py`, `pixal3d_mode_probe.py`, `test_batch_evidence.py`, `test_parity_compare.py`, `test_delivery_evidence.py`, `test_hub_evidence.py` |
| `rocm-tests/triflow-delivery/` | `.gitignore`, `CHANGES.md`, `README.md`, `cover-note.md`, `documentation.bundle`, `manifest.json`, `pack.py`, ignored `payload/triflow-643d8dcbc56f637d5ea00b36ea7135b63688c2a4.tar.gz` |
| `rocm-tests/reports/` | `fix-ui-evidence.md` |
