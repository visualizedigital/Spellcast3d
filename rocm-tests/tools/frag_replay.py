"""Replay Pixal3D geometry on a GPU, count welded components, or verify the saved rays on CPU.

Run "replay" under the GPU lock. Run all three commands in the memory-limited scope described
in PORTING-ROCM.md. Only "cpu-rays" needs embreex (tested with 4.4.0.post1 in a scratch target).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


STAGES = ("01-decoded", "02-remeshed", "03-inner-shell", "04-simplified", "05-repaired",
          "06-small-filter", "07-pre-uv")
ROOT = Path(__file__).resolve().parents[2]


def mesh_rows(path):
    if path.suffix == ".glb":
        import trimesh
        scene = trimesh.load_scene(path, process=False, skip_materials=True)
        mesh = scene.to_geometry()
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)
    with np.load(path, allow_pickle=False) as data:
        return data["vertices"], data["faces"]


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def face_labels(vertices, faces):
    """One graph label per face. Isolated vertex labels can occur in the graph's count."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # GLB readers expose float64 but stage dumps are float32. Round both in float64.
    positions, weld = np.unique(np.round(vertices.astype(np.float64), 6), axis=0, return_inverse=True)
    size = (len(positions), len(positions))
    del positions
    welded = weld.reshape(-1)[faces].astype(np.int32)
    del weld
    # Two edges connect all three vertices in an undirected triangle, including degenerate faces.
    a, b, c = welded.T
    rows = np.concatenate((a, b))
    cols = np.concatenate((b, c))
    graph = coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=size)
    count, label = connected_components(graph, directed=False)
    return count, label[a]


def components(vertices, faces):
    """Connected by any shared welded corner, like parity_compare. Areas use the original coordinates."""
    if faces.ndim != 2 or faces.shape[1] != 3 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("expected triangular faces and xyz positions")
    if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("face index out of bounds")
    result = {"vertices": len(vertices), "faces": len(faces), "vertices_sha256": array_hash(vertices),
              "faces_sha256": array_hash(faces)}
    count, face_label = face_labels(vertices, faces)
    face_counts = np.bincount(face_label, minlength=count)
    areas = np.zeros(count, dtype=np.float64)
    for start in range(0, len(faces), 100_000):
        sl = slice(start, start + 100_000)
        tri = vertices[faces[sl]].astype(np.float64, copy=False)
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
        areas += np.bincount(face_label[sl], weights=area, minlength=count)

    occupied = np.flatnonzero(face_counts)
    by_area = occupied[np.argsort(-areas[occupied], kind="stable")]
    parts = [{"faces": int(face_counts[i]), "area": float(areas[i])} for i in by_area]
    total = float(areas.sum())
    return dict(result, pieces=len(parts), total_area=total, vertex_only_labels=count - len(parts),
                loose_area_share=float(areas[by_area[1:]].sum() / total) if total else 0.0, components=parts)


def cut_splits(vertices, faces, removed):
    """Which connected remesh pieces split when the exact face mask was applied, even if total pieces fell."""
    if removed.dtype != np.bool_ or removed.shape != (len(faces),):
        raise ValueError("shell mask must contain one Boolean per raw remesh face")
    count, before = face_labels(vertices, faces)
    _, after = face_labels(vertices, faces[~removed])
    children, first, sizes = np.unique(after, return_index=True, return_counts=True)
    parents = before[~removed][first]     # removing faces can split a parent, never join two parents
    original_sizes = np.bincount(before, minlength=count)
    child_counts = np.bincount(parents, minlength=count)
    splits = [{"parent_faces": int(original_sizes[i]), "child_faces": sorted(sizes[parents == i].tolist(), reverse=True)}
              for i in np.flatnonzero(child_counts > 1)]
    return {"kept_pieces": len(children), "parents_removed_entirely": int(((original_sizes > 0) & (child_counts == 0)).sum()),
            "extra_pieces_from_splits": int(np.maximum(child_counts - 1, 0).sum()), "splits": splits}


def stats(inputs, out):
    result = {}
    for source in inputs:
        files = [source / f"{name}.npz" for name in STAGES] if source.is_dir() else [source]
        for path in files:
            stage = components(*mesh_rows(path))
            result[str(path)] = stage
            print(f"{path}: {stage['faces']:,} faces, {stage['pieces']:,} pieces, "
                  f"{stage['loose_area_share']:.4%} of area outside the largest", flush=True)
        if source.is_dir():
            with np.load(source / "shell-mask.npz") as data:
                mask = data["removed"]
            cut = cut_splits(*mesh_rows(source / "02-remeshed.npz"), mask)
            observed = result[str(source / "03-inner-shell.npz")]
            cut["matches_observed_counts"] = (cut["kept_pieces"] == observed["pieces"]
                                              and np.count_nonzero(~mask) == observed["faces"])
            result[str(source / "shell-mask.npz")] = dict(cut, removed=int(mask.sum()), sha256=array_hash(mask))
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def cpu_rays(folder, out, retraced=None):
    """Check identical float32 origins and directions against independent, two-sided Embree triangles."""
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh

    info = json.loads((folder / "classifier.json").read_text())
    if info.get("joined_error") or (folder / "classifier-error.txt").exists():
        raise RuntimeError(f"classifier fallback in {folder}")
    rows = []
    shells = info.get("tested_shells", [])
    if shells:
        v, f = mesh_rows(folder / "01-decoded.npz")
        scene = rtcore_scene.EmbreeScene()
        TriangleMesh(scene=scene, vertices=np.ascontiguousarray(v, dtype=np.float32),
                     indices=np.ascontiguousarray(f, dtype=np.int32))
        del v, f
    for shell in shells:
        with np.load(folder / f"rays-{shell['piece']}.npz") as data:
            points, directions, gpu = data["points"], data["directions"], data["escaped"]
        cpu = np.empty_like(gpu)
        for start in range(0, len(points), 32):
            group = points[start:start + 32]
            origins = np.repeat(group, len(directions), axis=0)
            towards = np.tile(directions, (len(group), 1))
            cpu[start:start + len(group)] = (scene.run(origins, towards) < 0).reshape(len(group), -1)
        cpu_points = cpu.mean(axis=1) >= info["point_threshold"]
        gpu_points = gpu.mean(axis=1) >= info["point_threshold"]
        if gpu_points.mean(dtype=np.float32) != shell["seeing_out"]:
            raise ValueError("saved rays do not reproduce the recorded GPU shell score")
        rows.append({"piece": shell["piece"], "faces": shell["faces"], "rays": cpu.size,
                     "gpu_escape_cpu_hit": int(np.count_nonzero(gpu & ~cpu)),
                     "cpu_escape_gpu_hit": int(np.count_nonzero(cpu & ~gpu)),
                     "point_disagreements": int(np.count_nonzero(cpu_points != gpu_points)),
                     "gpu_seeing_out": float(gpu_points.mean()), "cpu_seeing_out": float(cpu_points.mean()),
                     "cpu_hollow": bool(cpu_points.mean() >= info["shell_threshold"]),
                     "gpu_hollow": shell["hollow"]})
        if retraced is not None:
            with np.load(retraced / f"rays-{shell['piece']}.npz") as other:
                if not np.array_equal(points, other["points"]) or not np.array_equal(directions, other["directions"]):
                    raise ValueError("retrace must use the same origins and directions")
                alt = other["escaped"]
            if alt.dtype != np.bool_ or alt.shape != gpu.shape:
                raise ValueError("invalid retraced ray flags")
            alt_points = alt.mean(axis=1) >= info["point_threshold"]
            rows[-1].update(original_errors_resolved=int(((cpu != gpu) & (cpu == alt)).sum()),
                            new_ray_errors=int(((cpu == gpu) & (cpu != alt)).sum()),
                            retraced_point_disagreements=int((alt_points != cpu_points).sum()),
                            retraced_seeing_out=float(alt_points.mean()))
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"{folder}: Embree checked {sum(r['rays'] for r in rows):,} rays over {len(rows)} tested shells")


def retrace_source_rays(bvh, source, out):
    """Query the original hollow samples with the experimental BVH, before recalculating any candidates."""
    import torch

    out.mkdir()
    info = json.loads((source / "classifier.json").read_text())
    if info.get("joined_error") or (source / "classifier-error.txt").exists():
        raise ValueError("source classifier failed")
    for shell in info.get("tested_shells", []):
        name = f"rays-{shell['piece']}.npz"
        with np.load(source / name) as data:
            points, directions = data["points"], data["directions"]
        gpu_directions = torch.from_numpy(directions).cuda()
        escaped = []
        for batch in torch.from_numpy(points).cuda().split(32):
            origins = batch.repeat_interleave(len(directions), dim=0)
            hits = bvh.ray_hits(origins, gpu_directions.repeat(len(batch), 1))
            escaped.append((~hits).reshape(len(batch), -1).cpu().numpy())
        np.savez(out / name, points=points, directions=directions, escaped=np.concatenate(escaped))


def replay(args):
    import torch
    probe = getattr(args, "predicate_build", None)
    if probe is not None:
        sys.path.insert(0, str(probe.resolve()))
    import cumesh
    sys.path.insert(0, str(ROOT / "code" / "spellcast" / "launchers"))
    import pixal3d_glb as glb
    import pixal3d_server as server

    settings = json.loads((args.dump / "settings.json").read_text())
    if probe is not None:
        from frag_build_predicate import PACKAGE, digest
        lib = Path(cumesh.bvh._backend.__file__).resolve()
        manifest = json.loads((probe / "build.json").read_text())
        if lib.parent != probe.resolve() / "cumesh":
            raise RuntimeError(f"unexpected CuMesh ray backend: {lib}")
        if digest(lib) != manifest["experiment"] or digest(PACKAGE / lib.name) != manifest["stock"]:
            raise RuntimeError("private ray probe or installed baseline does not match build.json")
    decoded = [torch.from_numpy(arr) for arr in mesh_rows(args.dump / "01-decoded.npz")]
    if args.fixed_remesh:
        # Install the real classifier around an identity replacement for dual contouring. Its BVH
        # is still built from the original decoded triangles. Only the remesh input to the cut is frozen.
        def restore_remesh(*_args, **_kwargs):
            return tuple(torch.from_numpy(a).cuda() for a in mesh_rows(args.dump / "02-remeshed.npz"))
        cumesh.remeshing.remesh_narrow_band_dc = restore_remesh
    server.drop_inner_shells()
    if not getattr(cumesh.remeshing.remesh_narrow_band_dc, "_spellcast_outer_only", False):
        raise RuntimeError("the shell classifier was not installed")
    if args.joined_control:
        # This process only. Keep signed-volume removal and the launcher's global removal limit.
        server.pixal3d_guard.is_cavity = lambda share: args.joined_control == "keep"

    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["PIXAL3D_FRAGMENT_DUMP"] = str(args.out)
    os.environ["PIXAL3D_FILL_AFTER_REMESH"] = str(settings["fill_perimeter"])
    driver = glb._Glb(px=SimpleNamespace(_update_progress=lambda *a: None), attr_layout={},
                      resolution=settings["resolution"], decimation_target=settings["decimation_target"],
                      texture_size=0, out_path="geometry replay", multi=False, views=1, ss_retries=0,
                      blocked=False, rotation=None, streak_warning=None, inline=False, types=None)
    with torch.inference_mode():
        bvh = None
        if probe is not None:
            bvh = cumesh.cuBVH(*decoded)
            retrace_source_rays(bvh, args.dump, args.out / "source-rays")
        driver._geometry(*decoded, bvh=bvh, host=glb.host_trees(), cleanup_only=True)
    folder, = args.out.glob("geometry-*")
    (folder / "replay.json").write_text(json.dumps({
        "source": str(args.dump.resolve()), "fixed_remesh": args.fixed_remesh, "joined_control": args.joined_control,
        "predicate_build": str(probe.resolve()) if probe else None,
    }, indent=2), encoding="utf-8")
    print(folder, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    measure = sub.add_parser("stats", help="CPU component counts and areas for stage folders, NPZs or GLBs")
    measure.add_argument("inputs", type=Path, nargs="+")
    measure.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("cpu-rays", help="CPU Embree reference using exactly the recorded classifier rays")
    check.add_argument("dump", type=Path)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--retraced", type=Path, help="also compare another BVH on these exact rays")
    run = sub.add_parser("replay", help="GPU cleanup only, from a geometry-* folder")
    run.add_argument("dump", type=Path)
    run.add_argument("--out", type=Path, required=True, help="new directory for the resulting dump")
    run.add_argument("--fixed-remesh", action="store_true", help="also hold the raw remeshed triangles fixed")
    run.add_argument("--joined-control", choices=("keep", "drop"), help="override only the cavity vote in this replay")
    run.add_argument("--predicate-build", type=Path, help="load a private determinant-floor experiment and retrace the source rays")
    args = parser.parse_args()
    if args.command == "stats":
        stats(args.inputs, args.out)
    elif args.command == "cpu-rays":
        cpu_rays(args.dump, args.out, args.retraced)
    else:
        replay(args)


if __name__ == "__main__":
    main()
