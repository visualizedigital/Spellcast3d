# ROCm installer and release fix round

Reviewed 2026-12-01. The five release assets passed cold and offline reuse tests. Independent upstream and ROCm model installations agreed on **34 files totaling 49,450,409,980 bytes**, plus the NAF source tree. The RX cold/warm calibration passed with **90 warm Triton hits and zero misses**.

## Changes and verification

| Finding | Implementation | Evidence |
|---|---|---|
| P1 #4 · HIP wheels | `code/spellcast/install/wheels.py:67` uses the existing resumable downloader. `components.py:246` checks the selected architecture and runs the validator with the component's own Python before pip installs the wheel. Pixal3D and both retopology tools call it. | All 5 shipped wheel files matched their manifest. With the local wheel directory empty, loopback served **5 requests / 37,280,615 bytes**. A subsequent install with the server stopped made **0 requests**. Same-size corrupt local, cached and downloaded wheel cases are covered. |
| P1 #4 · Target and bootstrap | `code/spellcast/install/rocm_wheel.py:13` checks Linux x86-64, CPython 3.11, HIP torch `2.11.0+rocm7.13.0a20260425`, the C++11 ABI and `gfx1201`. Each of the five builders runs the validator on its actual wheel. The host's `rocminfo` bootstrap is in `HOW TO USE - INSTRUCTIONS.txt:92`, linked from `README.md:70`. `preflight.py:232` checks for `cmake` when Qwen needs a HIP runtime build. | All five real wheels passed in the installed Pixal3D venv. Tests reject an incorrect torch build, an incorrect card, a wrong ELF target and a mislabeled bundle whose ELF target disagrees. Qwen alone is blocked when its build requires a missing `cmake`. |
| P1 #5 · Packaging | `code/spellcast/install/layout.py:28` excludes the handoff and `rocm-tests/`. `prepare_release.py:1486` recognizes excluded root directories. Artist instructions and pin files ship. The fork URL/gitlink check moved from the Windows-only module to `code/tests/test_release_contents.py:71`. Launcher and updater tests use the target platform. | Root decisions returned `[]` in both the working and pinned checkouts. Strict Linux staging passed on the installer candidate over local recursive gitlinks at parent `c28c5d8`. ZIP CRC and POSIX launcher mode `100755` passed. Archive **2,717 entries / 347,533,209 bytes**. |
| P1 #6 · Models | `code/spellcast/install/pixal3d-models.json` pins the files the original installer resolved. `pixal_models.ensure()` hashes existing weights, repairs against immutable pins, verifies repaired bytes and atomically publishes the offline refs and verification receipt. `code/pixal3d/install.py:587` selects it for the ROCm model install. `code/spellcast/multiview.py:80` uses the same pins and checks for the optional download. | The two independent manifests match byte-for-byte. Both single-view and multi-view CPU regressions reject changed bytes under the original filename. The multi-view test also restores the original mtime. Changes to file identity, size or mtime trigger local verification. The receipt follow-up below covers shared blobs. |
| P2 old-5 · GPU selection | `code/spellcast/gpu.py:153` enumerates both vendors, keeps NVIDIA display indices and tracks the ROCm ordinal separately. `pick()` ranks actual support first, respects explicit indices and UUIDs, and retains the NVIDIA ordering. `tools_env()` carries a selected AMD device into child processes using its HIP ordinal. | CPU inventories cover GTX 980 + RX 9070 XT, larger unsupported gfx1100 + gfx1201, and two NVIDIA cards. A child reconstructs the selected display card from its vendor-specific environment. Mixed-host hardware binding remains unmeasured. |
| P2 old-11 · Calibration | `code/pixal3d/pixal3d/calibrate.py:601` records successful checks and positive call counts per enabled family, with disabled families named separately. Triton's compiler listener records the actual group files, metadata and HIP binaries. The convolution step records the measured tuner keys and choices. `code/spellcast/install/components.py:859` validates both sections before accepting an installed record. | CPU tests cover zero calls, failed int8, intentionally disabled int8, an unrelated surviving binary, a missing tile and selective repair. Lost or truncated groups can compile again and changed tile choices can retune. The RX host confirmed reuse across two processes in the isolated caches. |

The validator reads AMDGPU ELF64 code objects inside Clang's offload bundles, including the machine and architecture flags. CuMesh's CPU-only xatlas binding is exempt. The pinned nvdiffrast wheel also passed the separate notice check against the corrected source, including all 15 copied headers and the full 4,445-byte licence. Its existing SHA-256 is suitable for the manifest. The corresponding builder change is already in parent commit `47274b0` with the notice worker's edits.

## Model identity

| Install selection | Files | Bytes | Pinned identity |
|---|---:|---:|---|
| Pixal3D single-view, MoGe, DINOv3, RMBG and NAF checkpoint | 25 | 27,450,090,500 | All loaded source model files, config and RMBG model code |
| Optional Pixal3D multi-view | 9 | 22,000,319,480 | Pipeline JSON, four JSON/weight pairs |
| NAF source | Whole tree | — | Commit `37f2dfc180f2de53d98bd601109c0da0dd6b0f43` |

- Pixal3D resolved to `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f`. MoGe resolved to `39c4d5e957afe587e04eec59dc2bcc3be5ecd968`. The DINOv3 and RMBG release archives and their extracted model files have independent size and SHA-256 pins.
- NAF tree SHA-256 is `d5615e1f87c3c2013f9511bb01e6a2c4111ee3352ade3a5ac0e123b3ae601015`. Checkpoint SHA-256 is `c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f`.
- In a separate empty scratch cache the upstream Pixal3D installer at `e883514` fetched its own archives, NAF, and both HF selections. The venv's torch 2.11 needed a wrapper dropping the retired `calling_fn` argument to its private torch.hub helper. The requested repo, revision and files followed the upstream code. The installed ROCm cache and independently downloaded HF blobs were hashed before identical scratch blobs were hard-linked to save space.
- The independent manifest files `upstream-identity.json` and `rocm-identity.json` both hash to `cc047230a2acc1184a72bf1b2a3ce76fa316e5b0d057008e2b727c94a8a0211d`. Running the new provisioner offline on scratch took **23.37 s** for the single-view set and **20.69 s** for multi-view. It wrote the receipts in scratch. A second scratch install started with just the verified HF files. It downloaded the 1.95 GB of DINOv3 and RMBG archives plus the pinned NAF source and checkpoint through the production installer. All 25 single-view files passed verification in 79.87 s.
- Historical RTX comparison — **weight identity unverified**. This attestation covers installations resolved on this machine and sources pinned for future runs.

## Installed status with shared model blobs

The manager ran the artist installer on the main checkout for the first time with `install.py --only pixal3d,imesh,lato2,triflow --yes`. All four components reached `installed`. TriFlow completed on retry after the disk filled. This was an existing WSL environment with previously provisioned models. Deleting a hard-linked scratch cache changed eight blobs' ctimes and invalidated the original receipt. The manager's offline re-verification took 52 seconds.

The follow-up changes `code/spellcast/install/pixal_models.py`, `code/spellcast/adapters/pixal3d.py`, `code/tests/test_rocm_provisioning.py` and this report. The adapter owns the hub's installed status and job-admission check. The installer and optional multi-view download use the same local verification function.

| Operation | Hub and installer result |
|---|---|
| Create or remove a hard link, or change permissions | File device, inode, size and mtime stay stable. Zero large weights rehashed. Legacy receipts with ctime are accepted. |
| Change mtime or replace a blob with identical bytes | Hash the affected weight, refresh the receipt atomically and admit the job. A subsequent process can reuse the receipt. |
| Replace a blob with different bytes at the same size and mtime, or write different bytes with a new mtime | Block the job on its digest. Restoring the correct file restores availability. A replacement during hashing cannot receive a valid receipt. |
| Missing or unreadable receipt | Check the local files against their pinned digests and rebuild the receipt. The underlying tool must still have an installed state and a venv. |

CPU regressions exercised both hub job admission and multi-view availability. On the real installed files with receipts copied into a temporary directory, the original receipts passed with **zero large-weight reads**. For a separate test, changing only the recorded MoGe mtime triggered exactly one **1,305,030,700-byte** hash. The job gate passed in **0.696 s**. After clearing the in-process digest cache, a second check passed in **0.0029 s** with zero weight hashes. Both tests used the hub venv and the ROCm selector without starting a launcher, downloading a model or changing the main checkout's files or receipts.

Small files up to 64 KiB carry a content hash in their status signature. For larger files, an in-place edit that preserves device, inode, size and restores the exact original mtime can evade the fast receipt check. Installer provisioning still hashes the full file.

## Reproduction and remaining work

Scratch evidence paths below are relative to `projects/gpu-jobs/fix-installer/`. The original upstream download tree was removed after hashing to recover disk space. CPU regressions against the pinned checkout passed **82 tests**. The one skip checks Windows' Hidden flag. An earlier shared-tree run saw an intermittent Linux child-lifeline test failure. That test passed on retry. The live retopology pin check also detected TriFlow advancing ahead of its parent gitlink during concurrent work. Strict staging and the passing suite used the pinned gitlinks.

| Check | Evidence |
|---|---|
| Receipt follow-up | `cpu-receipts.log`; 90 passed, one Windows-only skip on Linux |
| Original CPU suite | `cpu-pinned.log`; six installer, release, graphics-card and Linux test modules, using inert discovery binaries on PATH |
| Real wheel cold/warm transfer | `wheel_transfer.py`, `wheel-transfer.log` |
| Real wheel ABI and target | `code/venvs/pixal3d/bin/python code/spellcast/install/rocm_wheel.py gfx1201 code/whl-rocm/*.whl` from the project root |
| Strict staging and ZIP | `stage.py`, `stage.log`, `release.9ilfxfb5/linux-test.zip` |
| Independent weights | `compare_downloads.py`, `attestation.log`, `offline-models.log`, `fresh-aux.log`, both identity JSONs |
| Convolution acceptance predicate | `archived-tile-check.log`; read-only replay on the previous RX cache found 64 measured tuner entries for 23 FP16 shapes and 10 FP32 VAE shapes |

The manager ran the isolated RX calibration in two fresh processes. Cold calibration took **177.6 s** with 156 Triton misses. Warm calibration took **9.0 s** with 90 hits and zero misses. Both records passed the installer check and retained 64 required tile choices. Evidence is in `calibration.TS1pxRLV/{host.log,cold.log,warm.log,cold.json,warm.json}`.

```bash
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /home/ryan/spellcast3d-rocm/projects/gpu-jobs/fix-installer/run-calibration.sh
```

**Publication remains with the owner.** The prospective `visualizedigital/Spellcast3d` tag is `rocm-wheels-1`. Publish the exact five assets named in `rocm-wheels.json` only after approval, and ship the installer, corrected notices and AMD artist instructions. A rebuilt asset needs a fresh size, SHA-256 and target check. This round made no uploads or pushes.

**Clean WSL acceptance is deferred as requested.** After publication, use a separate Ubuntu 24.04 WSL2 distribution on the RX with empty home and project caches. Install the matching host Radeon driver and AMD's WSL user-space runtime, confirm `/opt/rocm/bin/rocminfo` lists `gfx1201`, then install the listed host tools and start the fork's Linux launcher. Use no copied wheels, models or venvs. Save the install log, card and torch build, five wheel hashes and model receipts. In a new hub project import a reference PNG, enqueue the textured mesh job via `POST /api/jobs` and wait for success. Export the prop via `POST /api/projects/{project}/props/{prop_id}/export` with `{"stage":"mesh","format":"glb"}`. Confirm the GLB version and declared size, parse its mesh and material, and compare its digest with the generated GLB. Record timings and bytes. The existing artist installation stays separate.

## Changed files

| Repository | Files |
|---|---|
| Parent, installer | `code/spellcast/install/{components.py,layout.py,preflight.py,wheels.py,rocm_wheel.py,rocm-wheels.json,pixal_models.py,pixal3d-models.json}` |
| Parent, selection and optional models | `code/spellcast/gpu.py`, `code/spellcast/multiview.py` |
| Parent, release and docs | `prepare_release.py`, `README.md`, `HOW TO USE - INSTRUCTIONS.txt`, `rocm-tests/reports/fix-installer.md` |
| Parent, build-time verification | `code/release/wheels-rocm/cumesh/build_cumesh_rocm.sh`, `flex_gemm/build_flex_gemm_rocm.sh`, `nvdiffrast/build_nvdiffrast_rocm.sh`, `nvdiffrec_render/build_nvdiffrec_render_rocm.sh`, `o_voxel/build_o_voxel_rocm.sh` under the same wheel-builder directory |
| Parent, tests | `code/tests/{test_linux.py,test_release_contents.py,test_retopo_install.py,test_rocm_install.py,test_rocm_retopo.py,test_rocm_provisioning.py}` |
| Pixal3D submodule | `install.py`, `pixal3d/calibrate.py` |

The five build hooks implement the required build-time checks. The multi-view entry point owns the optional model download, and the plain-text instructions are included in the artist release. These paths extend the nominal installer directory scope. The manager committed the original changes in parent `f1758e1` and Pixal3D `2741796`. Parent commit `d31b45a` integrated the child gitlink.

## Round 2

The six assigned Round 3 findings passed their CPU regressions. The version 4 calibration and the fresh-process product replay still need the RX. The earlier 177.6 s cold and 9.0 s warm measurements belong to version 3.

| Finding | Change | Verification |
|---|---|---|
| 1 · Visibility | `gpu.py:213` matches each visibility setting against its vendor inventory before using the configured card. | With an RTX 4090 at index 0, GTX 1080 at index 1, `CUDA_VISIBLE_DEVICES=1` and `HIP_VISIBLE_DEVICES=0`, the hub selected the GTX. The child retained CUDA ordinal 1, PCI bus order, `PIXAL3D_CARD_SM=61` and `DISABLE_ADDMM_CUDA_LT=1`. |
| 2 · Snapshot repair | `install/pixal_models.py:246` downloads an independent replacement on the snapshot filesystem, verifies size and SHA-256, then exchanges the snapshot entry with `os.replace` under the group lock. | Actual hard link and ordinary file. A wrong same-size download left the old entry intact. The correct download replaced the inode. Each subsequent offline retry made zero transport calls. |
| 4 · Full repair | `install/pixal_models.py:225` locks both model groups, discards the regenerable copies, hashes every included source and rebuilds the dtype and int8 copies with the production CPU builder. The README gives the command. | A valid safetensors header survived an altered payload byte in each derived format. The test restored mtimes, ran full repair, and checked every regenerated tensor against the independent CPU references. It also damaged a source over 64 KiB in place, restored mtime and verified that full repair restored its exact pinned bytes. |
| 5 · Hub responsiveness | `install/pixal_models.py:142`, `adapters/pixal3d.py:137` and `procman.py:489` share a background verifier across polls and admission. Multi-view shares the same worker and can await its group's result before choosing views. | With the base verifier deliberately paused, two real `GET /api/status` calls returned `verifying`, `GET /api/projects` returned 200 and a mesh submission to `POST /api/jobs` returned 409 with the queue still empty. One verifier ran. Releasing it restored admission. |
| 6 · ROCm calibration | `pixal3d/modules/int8.py:154` supplies the Hi3D linear switch for runtime and HIP calibration. `pixal3d/calibrate.py:405` calls worker G's `warm_row_products(device)`. The version 4 receipt includes the switch, positive product calls and recorded `_row_product.hsaco` binaries. CUDA retains calibration version 3. | CPU tests cover the runtime veto, active flow int8, the product call, receipt invalidation on switch changes, missing binaries and zero calls. G's helper enumerates 16 shipped shape/dtype combinations and exercises two address ranges. [Hi3D Round 2](fix-hi3d.md#round-2) |
| 7 · Lazy manifests | `install/rocm_manifests.py:54` validates model and wheel pins on ROCm access. The original pin names remain available to the fork installer and attestation scripts. | Two fresh Python processes independently withheld each manifest while importing the CUDA hub and calculating the Pixal3D fingerprint. Neither touched the withheld file. ROCm access then reported the filename and recovery action. Malformed and incomplete manifests were rejected. |

### CPU evidence

All model files, download fixtures, receipts and install-state fixtures used for these checks lived in temporary directories. The main checkout still has the manager's installed Pixal3D, Instant Meshes, LATO.2 and TriFlow entries. The suite used inert GPU discovery commands and the copy builder ran with both device visibility settings disabled. External downloads and uploads totaled **0 bytes**.

| Run | Results |
|---|---|
| Hub venv · graphics card, ROCm provisioning, ROCm install, ROCm retopology, Linux and retopology install suites | **95 passed**, 41 Windows-only skips, 2.99 s. Log under `projects/gpu-jobs/fix-installer/round2-linux-cpu.log`. |
| Pixal3D venv · full repair and Hi3D linear switch | **2 passed**, 19 deselected, 4.18 s. Log under `projects/gpu-jobs/fix-installer/round2-weights-cpu.log`. |
| Older standalone multi-view suite | Collection on Linux requires Windows' `msvcrt`. The Linux provisioning suite directly exercises multi-view receipt reuse, damage and offline recovery. |

### RX acceptance

Run the following on the host. Allow **4–7 minutes** for the isolated cold calibration, warm calibration and 8,192 MiB frozen-bunker replay. The script reads the existing model and latent, uses a private Triton cache and writes its logs and JSON to `projects/gpu-jobs/fix-installer/round2.*/`. It keeps the decoded field in memory.

```sh
/usr/bin/flock /home/ryan/spellcast3d-rocm/.gpu.lock /usr/bin/systemd-run --user --scope -q -p MemoryMax=25G -p MemorySwapMax=0 /home/ryan/spellcast3d-rocm/rocm-tests/tools/installer_calibration_job.sh
```

Acceptance requires a current version 4 receipt with `PIXAL3D_HI3D_INT8=off`, positive flow-int8 and RowProduct calls, zero warm misses, and 6,602,160 replay rows with positive receipt-backed product hits and zero product compilations. The Hi3D worker's separate 12,288 MiB replay can use this receipt.

### Changed files and integration

| Repository | Round 2 files |
|---|---|
| Parent · device selection | `code/spellcast/gpu.py`, `code/tests/test_graphics_card.py` (commit `54011fe`) |
| Parent · installer | `code/spellcast/install/{components,pixal_models,rocm_manifests,state,wheels}.py` |
| Parent · hub | `code/spellcast/adapters/pixal3d.py`, `code/spellcast/{multiview,procman}.py` |
| Parent · tests and RX job | `code/tests/{test_pixal3d_weights,test_rocm_install,test_rocm_provisioning}.py`, `rocm-tests/tools/installer_calibration_job.sh`, `rocm-tests/tools/installer_calibration_probe.py` |
| Parent · docs | `README.md` (AMD section), `rocm-tests/reports/fix-installer.md` |
| Pixal3D | `pixal3d/calibrate.py`, `pixal3d/modules/int8.py`, `pixal3d/staged/hi3d.py` |

The parent and Pixal3D Git indices both returned a read-only filesystem error while staging the remaining changes. The manager can commit the listed files and advance the Pixal3D gitlink. Release still requires the owner's approval to publish the five wheel assets, the matching source revisions and the documented empty-WSL acceptance run.
