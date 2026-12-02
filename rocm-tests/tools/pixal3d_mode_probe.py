"""Imported only by a scratch copy of the launcher built by pixal3d_mode_job.py."""
import hashlib
import json
import os
from pathlib import Path
import time

JOB = Path(os.environ["SPELLCAST_MODE_JOB"])


def record(kind, **fields):
    with (JOB / "events.jsonl").open("a") as log:
        log.write(json.dumps(dict(kind=kind, pid=os.getpid(), **fields)) + "\n")


def begin(batch_id, work_dir, plans, resume, spill, wave_size):
    from pixal3d.staged import parts
    control = json.loads((JOB / "case.json").read_text())
    record("batch", batch=batch_id, work=str(work_dir), ids=list(plans), resume=resume, spill=spill, wave=wave_size)
    current = parts.TABLE["ss"]
    original = getattr(current, "unlimited", current)

    def limited(ctx, prop, mode):
        import torch
        if control["case"] == "spill" and prop.id in control["ids"] and mode in ("normal", "tight"):
            # Real allocator rejection under a small per-process cap. No other GPU
            # process, physical VRAM exhaustion or synthetic engine event is needed.
            torch.cuda.empty_cache()
            device_index = torch.cuda.current_device()
            torch.cuda.set_per_process_memory_fraction(0.001, device_index)
            record("allocator_probe", prop=prop.id, mode=mode, device_index=device_index)
            try:
                torch.empty(64 << 20, dtype=torch.uint8, device=ctx.device)
            except torch.OutOfMemoryError:
                record("allocator_oom", prop=prop.id, mode=mode)
                raise
            raise RuntimeError("64 MiB allocation unexpectedly fit the forced cap")
        return original(ctx, prop, mode)

    limited.unlimited = original
    parts.TABLE["ss"] = limited if control["case"] == "spill" else original
    return control


def observed(event, batch, work_dir, control, resume):
    kind, part, prop = event.kind, event.part, event.prop_id
    if kind not in ("part_start", "prop_start", "prop_rest", "prop_spilled", "prop_resumed", "prop_done", "prop_failed"):
        return
    record(kind, batch=batch.batch_id, prop=prop, part=part, detail=event.detail)
    if control["case"] != "resume" or resume or kind != "prop_rest" or part != "tex":
        return
    # The engine just marked the prop resting. The hub's normal restart policy
    # retries this prop. Wait for the store's atomic final.json before exiting.
    meta = work_dir / prop / "final.json"
    until = time.monotonic() + 90
    while not meta.is_file() and time.monotonic() < until:
        time.sleep(0.05)
    checkpoint = json.loads(meta.read_text())
    tensor = meta.with_suffix(".safetensors")
    with tensor.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != checkpoint["sha256"] or checkpoint["bytes"] != tensor.stat().st_size:
        raise RuntimeError("Checkpoint integrity failed before interruption")
    if json.loads(batch.marker.read_text())["current"] is not None:
        raise RuntimeError("A prop is still marked on-card")
    record("interrupt", batch=batch.batch_id, prop=prop, work=str(work_dir), checkpoint=checkpoint)
    os._exit(73)
