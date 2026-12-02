# ROCm review fixes — runner, parity evidence, hub UI and licences

Prepared December 1, 2026. CPU regressions passed for all six assigned findings. The four AMD coverage modes, the full-asset CPU re-score, and owner delivery are pending.

## Host runs

From any directory, run the GPU batch under the shared lock. Budget roughly **10–40 minutes** depending on multi-view first-use compilation. The pinned nine multi-view files are already cached at `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f`. All nine lengths matched, **22,000,319,480 bytes** in total. The batch starts offline and uses a fresh scratch hub, projects, settings and launcher log. It reuses installed venvs and weights.

```bash
flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/code/venvs/hub/bin/python -u /home/ryan/spellcast3d-rocm/rocm-tests/tools/pixal3d_mode_job.py >> /home/ryan/spellcast3d-rocm/projects/gpu-jobs/fix-ui-evidence/gpu-batch.log 2>&1
```

| Case | Required evidence under `projects/gpu-jobs/fix-ui-evidence/modes-*/` |
|---|---|
| Multi-view and two-item wave | One multi-view bunker from the archived front/back render pair and one single-view bunker. Both complete in one wave. Hub mesh stats report two views and multi mode for the first prop. |
| Forced spill | A small allocator cap in the scratch launcher causes real allocation failures in the normal and tight `ss` attempts. The engine emits `prop_spilled` and finishes the stage uncapped. This exercises retry behavior. Physical WSL shared-memory consumption is unmeasured. |
| Interruption and resume | After texture sampling, the scratch launcher checks the checkpoint hash and size, confirms the on-card marker is clear, and exits. The hub restarts it. A second PID uses the same work directory, reports `prop_resumed`, and executes only `finish`. The report names every skipped stage. |

Every successful item must have a parsed GLB. The served SHA-256 must match the disk file. Job status, per-case results, event traces, launcher and hub logs stay in the attempt. An error produces a nonzero batch exit. Implementation in `rocm-tests/tools/pixal3d_mode_job.py` and `pixal3d_mode_probe.py`. Only the disposable launcher copy is instrumented.

The CPU re-score also needs a host run. The sandbox's `systemd-run --user --scope` exits with “Failed to connect to bus: No data available.” The requested 8 GiB limit and zero swap are retained in this command. Budget **2–10 minutes** for 20 pairs. The script writes hashes and metrics to a unique `rescore-*/parity.json` and prints that path.

```bash
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/rocm-tests/tools/rescore_glbs.sh >> /home/ryan/spellcast3d-rocm/projects/gpu-jobs/fix-ui-evidence/rescore.log 2>&1
```

## Evidence by finding

| Finding | Implementation | CPU verification |
|---|---|---|
| P1 #7 · runner | `run_pixal3d_batch.py:24` parses GLB headers and triangle geometry. `submit()` refuses previous output, checks HTTP status and `validate_result()` checks every requested ID. Attempts have separate work and mesh paths. `amd_runs.sh` propagates errors. | Six process-level negative tests passed, including partial batch success, cancellation, stale output, malformed geometry, HTTP 503 and the shell exit code. Scratch hub setup and both image-upload paths passed on CPU. |
| P2 old-9 · metrics | `parity_compare.py` uses area-weighted sampling with seeds 42 and 43. libigl finds the closest point on an actual target triangle. It reports both directed and pooled mean/p95, total area, welded face-bearing components and largest face share. `--metrics-only` imports no GPU modules. | Three CPU fixtures passed. An identical mesh had p95 below 1e-14. A 0.25-unit sheet separation gave 0.25/√2 in both directions. Independently changing alpha, metallic or roughness produced unit MAE in that channel and zero in the other two. |
| P2 old-10 · Qwen | `adapters/qwen.py:355` owns the backend capability. `server.py` exposes it with the status. Both stage switches, active-speed text and the pending-change handler consult it. The Images panel responds to later status changes. | AMD stayed on MMQ for both stages, including old saved fast settings. Mocked UI changes produced zero writes and zero restarts. CUDA's existing confirmation test still records one stop/start per accepted change on a running engine. |
| P2 old-14 · nvdiffrast | Restored all six missing notice lines in the copied `Util.inl`. `LICENSE.txt` beside the patch is the pinned licence. `check_notices.py:10` validates the 15 copied files against the original notices and the complete wheel licence against Git. The build runs it before moving the wheel. | Patch applied to `933724c7d81c58f0231cb5d5e8bc70024ac01b29`. All 15 notices and all 4,445 licence bytes passed. Test copies with a truncated notice or licence failed. |
| P2 old-15 · source | `shell/header.js:42` displays “Source code”. `server.py` derives the pinned fork tree URL from the deployed Git HEAD at startup. For a gitless export, set `SPELLCAST_SOURCE_REVISION` to its exact 40-digit parent commit. | A headless Chromium client opened the remote-enabled hub at `artist.test` and found the visible link to the checkout SHA. Fresh local clones resolved the parent’s recursive gitlinks. Verification of external access to the final revision awaits publication. |
| P1 #2 · TriFlow | `code/triflow/CHANGES.md:11` identifies Visualize Digital’s fork and dates this edit, preserving the earlier Spellcast3D entries and release notice. The release fallback in `code/tests/test_triflow_launcher.py:39` matches the staged source. | The existing recursive byte audit on the exact private checkout returned no differences and verified all four nested pins. An independent test compared archive members with their Git blob IDs and modes, plus the attached supplement and archive digest. |

The PBR metrics compare each sample with its nearest point on the other mesh. They interpolate UVs barycentrically and read base-colour alpha, metallic–roughness blue for metallic, and green for roughness, including scalar factors. Each direction reports channel means and MAE on a 0–1 scale, alpha mode and cutoff. Distances use the AMD bounding-box diagonal in both directions. Area is in squared model units. The exporter produces one textured mesh instance per prop. The tool rejects an ambiguous multi-instance scene. CPU dependency `libigl==2.6.1` was installed to the ignored job directory.

**Barn reference for the re-score.** The earlier fragment audit recorded AMD area **2.263704** versus **4.081844** on RTX, a **44.542% loss**, and **185** components versus **2**. Its 0.212% distance used nearest sampled points. The replacement point-to-triangle number is pending. Original geometry cleanup and historical scores are preserved. Source measurements are in `projects/gpu-jobs/fragments/barn.JVWTb5/replays.bQ5pGl/measure/glbs.json`.

## Distribution and delivery

The existing wheel SHA-256 is `a2d0e3980e94352f886870c8f7b66606ae5dc9f6fadf4d120514d2745ad0547f`. Its native binary, packaged Python, metadata and licence already match the installation. The complete licence SHA-256 is `ce20436c2730611757d3c7ed2b4d9bef8315a8a0af0540ff8baa5dce7a94f5da`. The notice correction changes a comment in distributed source. This required neither a wheel rebuild nor a venv reinstall. Ship the licence beside the corrected source patch and retain the verified licence in the wheel.

The local contributor packet is under `rocm-tests/triflow-delivery/`. The owner sends the **132,483,891-byte** archive and `CHANGES.md` to the Exhibit A contributor through an accepted channel. `cover-note.md` is a draft. The owner records the sent revision, digest, recipient, date, channel and delivery record. Transmission is outstanding.

| TriFlow identifier | Value |
|---|---|
| Prepared documentation commit | `6ff913142504fd3928aeaf876c761083408db056` |
| Parent in the shared checkout | `cfd3fdb62118b0d7795ee638d611df55f198cc38` |
| Recursive source archive SHA-256 | `df4be7ce2cc4c99ab205047cc088c2f67f093be3f48d246039c89d913f8c0341` |
| Exact-commit transfer for manager | `rocm-tests/triflow-delivery/documentation.bundle` |

The child commit was created in the private delivery checkout. The shared child and parent Git indexes both rejected writes to `index.lock` on a read-only filesystem. The manager should integrate the exact bundled child commit, then advance the parent gitlink and commit the worker files. The parent byte-audit fixture uses the parent gitlink when present. It can pass against this revision in the shared checkout after integration. The release fallback was verified separately.

For the public source offer, publish all needed child commits before making the final parent available and verify access from a clean external client at the final header URL. A gitless deployment needs its source revision supplied. The historical RTX outputs remain upstream measurements with unverified weight identity. The LATO.2 dense FP64 oracle tests the AMD convolution. A same-input cross-vendor LATO.2 bunker and matched Forge/Omni-Texture output remain outstanding. Full Qwen, FLUX.3 and a genuine HIP fast matmul mode also remain unverified. The manager owns these handoff updates in `PORTING-ROCM.md`.

## Checks and changed files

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
| `rocm-tests/triflow-delivery/` | `.gitignore`, `CHANGES.md`, `README.md`, `cover-note.md`, `documentation.bundle`, `manifest.json`, `pack.py`, ignored `payload/triflow-6ff913142504fd3928aeaf876c761083408db056.tar.gz` |
| `rocm-tests/reports/` | `fix-ui-evidence.md` |
