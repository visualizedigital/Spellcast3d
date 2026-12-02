"""Host acceptance probe. installer_calibration_job.sh supplies the disposable venv and caches."""
import json
import os
from pathlib import Path
import sys
import time

import torch
from triton import knobs

from spellcast import paths
from spellcast.install import components


def main(mode, latent):
    attempt = Path.cwd()
    cache = attempt / "venv/triton-cache"
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1201"
    assert Path(sys.prefix) == attempt / "venv" and Path(os.environ["TRITON_CACHE_DIR"]) == cache
    if mode == "cold":
        assert not list(cache.glob("*/*.hsaco")) and not (attempt / "calibration.json").exists()
    else:
        assert (attempt / "cold.json").exists()
    events = []

    def observed(*, cache_hit, metadata_group, **kwargs):
        for name, location in metadata_group.items():
            if name.endswith(".hsaco"):
                events.append((str(Path(location).relative_to(cache)), cache_hit))

    knobs.compilation.listener = observed
    start = time.monotonic()
    if mode == "replay":
        from hi3d_field_replay import load_decoder

        decoder, frozen, digest, _ = load_decoder(latent, 8192)
        field = decoder(frozen["coords"].to(decoder.device), frozen["feats"].to(decoder.device), frozen["structure"])
        try:
            torch.cuda.synchronize()
            result = {"latent_sha256": digest, "field_rows": field.n, "budget_mib": 8192}
        finally:
            field.free()
    else:
        from pixal3d import calibrate

        torch.cuda.set_per_process_memory_fraction(0.4)
        status = calibrate.main(["--version", str(components.PIXAL3D_ROCM_CALIBRATION)])
        record = json.loads((attempt / "calibration.json").read_text())
        paths.PIXAL3D_DIR = attempt
        paths.venv_dir = lambda _: attempt / "venv"
        triton = record["triton"]
        result = dict(status=status, complete=record["complete"], cache_ready=components._rocm_cache_ready(record),
                      switches=record["switches"], warmed=triton.get("warmed"), disabled=triton.get("disabled"))
    products = [(name, hit) for name, hit in events if Path(name).name == "_row_product.hsaco"]
    result.update(seconds=round(time.monotonic() - start, 2), hits=sum(hit for _, hit in events),
                  misses=sum(not hit for _, hit in events), product_hits=sum(hit for _, hit in products),
                  product_misses=sum(not hit for _, hit in products), products=[name for name, _ in products])
    (attempt / f"{mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    assert products, "no production RowProduct events"
    if mode == "replay":
        receipt = json.loads((attempt / "calibration.json").read_text())
        assert all(name in receipt["triton"]["cache_files"] for name, _ in products)
        assert result["field_rows"] == 6602160 and result["product_misses"] == 0
    else:
        assert not status and result["complete"] and result["cache_ready"]
        assert result["disabled"]["hi3d_int8"] == "PIXAL3D_HI3D_INT8"
        assert result["warmed"]["int8_layers"]["calls"] > 0 and result["warmed"]["hi3d_row_product"]["calls"] > 0
        if mode == "warm":
            assert result["misses"] == 0


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
