"""Check the archived acceptance results from a checkout with no host job directory."""
import hashlib
import json
from pathlib import Path
import re


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    return json.loads((EVIDENCE / name).read_bytes())


def test_hi3d_replay_and_drone():
    verify = read("hi3d-verify.json")
    assert verify["exit_codes"] == {"products": 0, "replay": 0, "drone": 0}
    controls = verify["products"]["controls"]
    assert len(controls) == 6
    assert all(c["blas"]["reproduces_both"] and c["fixed"]["different_channels"] == 0
               and c["fixed"]["within_roundoff_bound"] for c in controls)
    replay = verify["replay"]
    hi, lo = (replay["decodes"][budget] for budget in ("12288", "8192"))
    assert hi["latent_sha256"] == lo["latent_sha256"]
    assert hi["large_windows"] != lo["large_windows"]
    assert set(hi["output_npy_sha256"]) == {"coords", "values", "matrix"}
    assert hi["output_npy_sha256"] == lo["output_npy_sha256"]
    for key in hi["output_npy_sha256"]:
        assert replay[key]["different_elements"] == replay[key]["nonfinite_pairs"] == 0
    assert replay["values"]["shapes"] == [[6602160, 40]] * 2
    drone = verify["drone"]
    assert drone["batch_state"] == drone["item_state"] == "done"
    assert drone["welded_components"] == 1 and drone["faces"] == 294420
    assert drone["after"]["item_s"] == 147.6
    assert re.fullmatch("[0-9a-f]{64}", drone["glb"]["sha256"])
    previous = read("hi3d-diagnostics.json")["projection_retry"]
    assert previous["exit_codes"] == {"replay": 1, "drone": 0}
    assert previous["replay"]["same_budget_repeat"]["pass"]


def test_hub_jobs_keep_the_failed_attempt_and_spill_recovery():
    first, rerun = read("pixal3d-modes.json")["attempts"]
    assert first["cases"]["spill"]["status"] == "error"
    wave = first["cases"]["wave"]
    assert wave["status"] == "done"
    assert wave["ss"] == {"props": [i["id"] for i in wave["items"]], "wave": 1, "waves": 1}
    assert [i["views"] for i in wave["items"]] == [2, 1]
    resume = first["cases"]["resume"]
    assert resume["same_work_directory"] and resume["different_launcher_pid"]
    assert len(resume["skipped_on_resume"]) == 10 and resume["executed_on_resume"] == ["finish"]
    assert resume["checkpoint"]["bytes"] == 2934916
    spill = rerun["cases"]["spill"]
    assert spill["status"] == "done"
    assert [(e["kind"], e.get("mode", e.get("part"))) for e in spill["retry_events"]] == [
        ("allocator_probe", "normal"), ("allocator_oom", "normal"), ("allocator_probe", "tight"),
        ("allocator_oom", "tight"), ("prop_spilled", "ss"), ("prop_done", "finish"),
    ]
    items = wave["items"] + resume["items"] + spill["items"]
    assert len({i["sha256"] for i in items}) == 4
    assert all(i["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", i["sha256"]) for i in items)


def test_parity_table_reproduces_host_result_digest():
    result = read("glb-parity.json")
    pairs = result["pairs"]
    assert len(pairs) == 20
    original = (json.dumps(pairs, indent=2, allow_nan=False) + "\n").encode()
    digest, = result["raw_sha256"].values()
    assert hashlib.sha256(original).hexdigest() == digest
    assert pairs["barn-frag"]["amd"]["pieces"] == 185
    assert pairs["barn-frag"]["nvidia"]["pieces"] == 2


def test_installer_calibration_and_model_identity():
    run = read("installer-calibration.json")
    for phase in ("cold", "warm"):
        result = run[phase]
        assert result["status"] == 0 and result["complete"] and result["cache_ready"]
        assert result["required_tiles"] == 64
        assert all(kernel["calls"] > 0 for kernel in result["warmed"].values())
    assert (run["cold"]["triton_misses"], run["warm"]["triton_hits"], run["warm"]["triton_misses"]) == (156, 90, 0)
    result = read("installer-provisioning.json")
    digests = result["raw_sha256"]
    assert digests["fix-installer/upstream-identity.json"] == digests["fix-installer/rocm-identity.json"]
    assert result["model_identity"]["files"] == 34


def test_public_results_omit_host_paths_and_contact_details():
    for path in EVIDENCE.glob("*.json"):
        text = path.read_text()
        assert not re.search(r'"/(?!home/ryan(?:/|"))|/home/(?!ryan(?:/|"))|/Users/|[A-Za-z]:\\|GPU-[0-9a-f]{8}', text), path.name
        emails = re.findall(r'[\w.+-]+@[\w.-]+', text)
        assert all(e == "noreply@github.com" or e.endswith("@users.noreply.github.com") for e in emails), path.name
        assert not re.search(r'"(?:project|work_dir|working_tree_changes|glb_path)"\s*:', text), path.name
