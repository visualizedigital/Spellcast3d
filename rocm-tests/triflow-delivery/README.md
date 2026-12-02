# TriFlow contributor delivery

Prepared December 1, 2026. Owner transmission and acknowledgment are pending.

| Attachment | Content |
|---|---|
| `payload/triflow-643d8dcbc56f637d5ea00b36ea7135b63688c2a4.tar.gz` | **132,483,891 bytes** of compressed source, including all four nested revisions and their notices |
| `CHANGES.md` | Dated supplement, byte-identical to the copy inside the archive |
| `manifest.json` | Archive size, SHA-256 and full revision IDs |

The owner sends the attachments with the draft in `cover-note.md` to the Exhibit A contributor using an accepted channel. If email cannot carry the archive, agree a transfer mechanism with the recipient. Retain the recipient, channel, UTC date, sent revision and digest, message or transfer ID, and any acknowledgment in the owner's delivery record.

The large attachment is gitignored. To reproduce it from the integrated revision with populated submodules, run `python rocm-tests/triflow-delivery/pack.py code/triflow` with Python 3.11 and compare the printed manifest to `manifest.json`. The archive is built from Git blobs and contains the recursive tracked source tree. Model downloads and repository metadata are excluded.

From a recursive checkout, run `code/venvs/hub/bin/python -m pytest -q rocm-tests/tools/test_delivery_evidence.py::test_triflow_attachment_matches_git_blobs_and_four_nested_pins`. The test builds the archive in a temporary directory, verifies the manifest and compares every member to its pinned Git blob. If the owner's attachment is present, the test checks its digest too.

The owner retains the private `documentation.bundle` with the delivery record. To check it locally, run `git -C code/triflow bundle verify "$PWD/rocm-tests/triflow-delivery/documentation.bundle"` from the parent project root. Its `refs/heads/rocm` entry should be `643d8dcbc56f637d5ea00b36ea7135b63688c2a4` on top of `cfd3fdb62118b0d7795ee638d611df55f198cc38`.
