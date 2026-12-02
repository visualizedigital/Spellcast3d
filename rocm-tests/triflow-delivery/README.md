# TriFlow contributor delivery

Prepared December 1, 2026. Owner transmission and acknowledgment are pending.

| Attachment | Content |
|---|---|
| `payload/triflow-6ff913142504fd3928aeaf876c761083408db056.tar.gz` | **132,483,891 bytes** of compressed source, including all four nested revisions and their notices |
| `CHANGES.md` | Dated supplement, byte-identical to the copy inside the archive |
| `manifest.json` | Archive size, SHA-256 and full revision IDs |

The owner sends the attachments with the draft in `cover-note.md` to the Exhibit A contributor using an accepted channel. If email cannot carry the archive, agree a transfer mechanism with the recipient. Retain the recipient, channel, UTC date, sent revision and digest, message or transfer ID, and any acknowledgment in the owner's delivery record.

The large attachment is gitignored. To reproduce it from the integrated revision with populated submodules, run `python rocm-tests/triflow-delivery/pack.py code/triflow` with Python 3.11 and compare the printed manifest to `manifest.json`. The archive is built from Git blobs and contains the recursive tracked source tree. Model downloads and repository metadata are excluded.

For the manager, `documentation.bundle` carries the one documentation commit on top of `cfd3fdb62118b0d7795ee638d611df55f198cc38`. Its tree includes the supplement in this directory. The shared child checkout still has the same pending file edit until integration. Retain the bundle's exact commit ID when updating the child branch and parent gitlink so they match the archive and release-test fallback.
