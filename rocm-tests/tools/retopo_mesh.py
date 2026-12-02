"""Measure polygon topology before triangulation and render a neutral orthographic view.

Use under a systemd user scope with MemoryMax=8G and MemorySwapMax=0 on real meshes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def read_mesh(path):
    if path.suffix.lower() == ".obj":
        vertices, widths, corners = [], [], []
        with path.open() as f:
            for line in f:
                fields = line.partition("#")[0].split()
                if not fields:
                    continue
                if fields[0] == "v":
                    vertices.append(tuple(map(float, fields[1:4])))
                if fields[0] == "f":
                    indices = [int(s.partition("/")[0]) for s in fields[1:]]
                    if 0 in indices:
                        raise ValueError("OBJ indices start at one")
                    corners.extend(i - 1 if i > 0 else len(vertices) + i for i in indices)
                    widths.append(len(indices))
        return np.asarray(vertices), np.asarray(widths), np.asarray(corners)

    import trimesh
    mesh = trimesh.load_scene(path, process=False).to_geometry()
    faces = np.asarray(mesh.faces)
    return np.asarray(mesh.vertices), np.full(len(faces), 3), faces.reshape(-1)


def edge_topology(nvertices, corners, following):
    # Each corner owns the directed edge to its successor in the original polygon.
    src, dst = corners, corners[following]
    undirected = np.sort(np.column_stack((src, dst)), axis=1)
    edges, ids, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    ids = ids.reshape(-1)
    pair_starts = np.cumsum(counts)[counts == 2] - 2
    by_edge = np.argsort(ids, kind="stable")
    left, right = by_edge[pair_starts], by_edge[pair_starts + 1]
    same = src[left] == src[right]
    # Join polygon corners across two-sided edges, independently at each endpoint.
    # Multiple resulting fans at one vertex detect bow ties even on watertight edges.
    first = np.r_[left, following[left]]
    second = np.r_[np.where(same, right, following[right]), np.where(same, following[right], right)]
    corner_graph = sparse.coo_matrix((np.ones(len(first), dtype=bool), (first, second)),
                                     shape=(len(corners), len(corners)))
    _, fan = connected_components(corner_graph, directed=False)
    fans = np.unique(np.column_stack((corners, fan)), axis=0)[:, 0]
    bad_fans = np.where(np.bincount(fans, minlength=nvertices) > 1)[0]
    used = np.unique(corners)
    graph = sparse.coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(nvertices, nvertices))
    _, label = connected_components(graph, directed=False)
    bad_edges = edges[(counts > 2) | (edges[:, 0] == edges[:, 1])]
    bad = np.union1d(bad_fans, bad_edges.ravel())
    return dict(used_vertices=len(used), components=len(np.unique(label[used])),
                edges=len(edges), boundary_edges=int((counts == 1).sum()),
                nonmanifold_edges=int((counts > 2).sum()), nonmanifold_vertices=len(bad),
                inconsistent_two_sided_edges=int(same.sum()), zero_length_index_edges=int((src == dst).sum()),
                closed_manifold=bool((counts == 2).all() and len(bad) == 0))


def render(vertices, widths, corners, ends, target, frame):
    # Common camera and scale, using the source's bounding box for all variants.
    forward = np.array([1., .65, 1.27])
    forward /= np.linalg.norm(forward)
    side = np.cross([0, 1., 0], forward)
    side /= np.linalg.norm(side)
    basis = np.array([side, np.cross(forward, side), forward])
    center, diagonal = frame
    projected = (vertices - center) @ basis.T
    projected[:, :2] *= [740 / diagonal, -740 / diagonal]
    projected[:, :2] += 400
    starts = ends - widths
    depth = np.add.reduceat(projected[corners, 2], starts) / widths
    a, b, c = (vertices[corners[starts + k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    light = np.array([.32, .84, .44])
    shades = (88 + 145 * np.abs(normals @ light)).clip(0, 255).astype(int)
    canvas = Image.new("L", (800, 800), 246)
    draw = ImageDraw.Draw(canvas)
    wire = len(widths) <= 15000
    xy = np.rint(projected[:, :2]).astype(int)
    for i in np.argsort(depth):
        points = [tuple(p) for p in xy[corners[starts[i]:ends[i]]].tolist()]
        draw.polygon(points, fill=int(shades[i]), outline=65 if wire else None)
    canvas.save(target)


def inspect(path, stem, frame=None):
    vertices, widths, corners = read_mesh(path)
    if not len(widths) or min(widths) < 3 or not np.isfinite(vertices).all():
        raise ValueError(f"Empty or invalid mesh: {path}")
    if min(corners) < 0 or max(corners) >= len(vertices):
        raise ValueError(f"Invalid vertex index: {path}")
    ends = np.cumsum(widths)
    following = np.arange(1, len(corners) + 1)
    following[ends - 1] = ends - widths
    unique, welded = np.unique(vertices, axis=0, return_inverse=True)
    indexed = edge_topology(len(vertices), corners, following)
    topology = indexed if len(unique) == len(vertices) else edge_topology(len(unique), welded.reshape(-1)[corners], following)
    if frame is None:
        lo, hi = vertices.min(0), vertices.max(0)
        frame = ((lo + hi) / 2, max(float(np.linalg.norm(hi - lo)), 1e-10))
    render(vertices, widths, corners, ends, stem.with_suffix(".png"), frame)
    summary = dict(path=str(path), vertices=len(vertices), faces=len(widths), triangles=int((widths == 3).sum()),
                   quads=int((widths == 4).sum()), ngons=int((widths > 4).sum()),
                   indexed=indexed, exact_position_welded=topology)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("outdir", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("runs", type=Path, nargs="*")
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    frame = inspect(args.source, args.outdir / "source")
    for run in args.runs:
        record = json.loads(run.read_text())
        for kind in ("direct", "hub"):
            if path := record.get(kind + "_obj"):
                inspect(Path(path), args.outdir / (record["tool"] + "-" + kind), frame)


if __name__ == "__main__":
    main()
