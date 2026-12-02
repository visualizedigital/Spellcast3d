"""Compare exported Spellcast prop GLBs in world coordinates.

CPU metrics need numpy, scipy, trimesh, Pillow and libigl (tested with 2.6.1).
--metrics-only omits the optional nvdiffrast renders. A name AMD=RTX compares
different run folders. Both directed scores use the same AMD bounding-box diagonal.
"""
import argparse
import hashlib
import json
from pathlib import Path

import igl
import numpy as np
from PIL import Image, ImageDraw
from frag_replay import face_labels
import trimesh

OUT, SS = 640, 3


def load(path):
    scene = trimesh.load_scene(path, process=False)
    # Spellcast writes a single textured primitive. Reject ambiguous assets rather
    # than silently comparing only their first mesh or losing their UV mapping.
    nodes = list(scene.graph.nodes_geometry)
    if len(nodes) != 1:
        raise ValueError(f"{path}: expected one mesh instance, found {len(nodes)}")
    transform, name = scene.graph[nodes[0]]
    mesh = scene.geometry[name]
    mesh.apply_transform(transform)
    if not len(mesh.faces) or mesh.area <= 0:
        raise ValueError(f"{path}: mesh has no surface")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return mesh, {"sha256": digest, **geometry(mesh)}


def geometry(mesh):
    _, face_components = face_labels(mesh.vertices, mesh.faces)
    counts = np.bincount(face_components)
    return {"faces": len(mesh.faces), "area": float(mesh.area),
            "pieces": int(np.count_nonzero(counts)), "main_share": float(counts.max() / len(mesh.faces))}


def channel(texture, band, uv, factor):
    if texture is None or band not in texture.getbands():
        return np.full(len(uv), factor, dtype=float)
    plane = np.asarray(texture.getchannel(band))
    # trimesh uses bottom-left UVs. At repeat-wrapped nearest texel centres
    # sample the same material channel on the two corresponding surfaces.
    x = np.floor(uv[:, 0] * texture.width).astype(int) % texture.width
    y = np.floor((1 - uv[:, 1]) * texture.height).astype(int) % texture.height
    return plane[y, x] * (factor / 255.0)


def materials(mesh, points, face_ids):
    material = getattr(mesh.visual, "material", None)
    if material is None:
        # A glTF primitive without a material uses glTF's default PBR factors.
        return {k: np.ones(len(points)) for k in ("alpha", "metallic", "roughness")}
    uv = np.zeros((len(points), 2))
    if material.baseColorTexture is not None or material.metallicRoughnessTexture is not None:
        triangles = mesh.triangles[face_ids]
        bary = trimesh.triangles.points_to_barycentric(triangles, points, method="cross")
        uv = np.einsum("ij,ijk->ik", bary, mesh.visual.uv[mesh.faces[face_ids]])
    rgba = material.baseColorFactor
    metal, rough = material.metallicFactor, material.roughnessFactor
    return {
        "alpha": channel(material.baseColorTexture, "A", uv, 1. if rgba is None else rgba[3] / 255.),
        "metallic": channel(material.metallicRoughnessTexture, "B", uv, 1. if metal is None else metal),
        "roughness": channel(material.metallicRoughnessTexture, "G", uv, 1. if rough is None else rough),
    }


def directed(source, target, samples, seed):
    points, src_face = trimesh.sample.sample_surface(source, samples, seed=seed)
    # Zero-area export faces carry no surface or interpolable UVs.
    valid = np.flatnonzero(target.area_faces > 0)
    sq, indices, near = igl.point_mesh_squared_distance(points, target.vertices, target.faces[valid])
    dst_face = valid[indices]
    src = materials(source, points, src_face)
    dst = materials(target, near, dst_face)
    stats = {key: {"mean": float(values.mean()), "mae_to_other": float(np.abs(values - dst[key]).mean())}
             for key, values in src.items()}
    material = getattr(source.visual, "material", None)
    cutoff = getattr(material, "alphaCutoff", None)
    stats.update(alpha_mode=getattr(material, "alphaMode", None) or "OPAQUE",
                 alpha_cutoff=0.5 if cutoff is None else cutoff)
    return np.sqrt(sq), stats


def summary(distances):
    return {"mean": float(np.mean(distances)), "p95": float(np.percentile(distances, 95))}


def compare(a, b, samples, seed):
    diag = float(np.linalg.norm(a.extents))
    da, ma = directed(a, b, samples, seed)
    db, mb = directed(b, a, samples, seed + 1)
    return {"surface_distance": {**summary(np.concatenate((da, db)) / diag),
                                 "amd_to_nvidia": summary(da / diag), "nvidia_to_amd": summary(db / diag),
                                 "amd_diagonal": diag, "samples_per_side": samples, "seed": seed},
            "materials": {"amd": ma, "nvidia": mb},
            "area_change_percent": 100 * (a.area / b.area - 1)}


def shot(g, yaw, pitch, ctx):
    import torch
    import torch.nn.functional as F
    import nvdiffrast.torch as dr

    dev = "cuda"
    v = torch.tensor(g.vertices, dtype=torch.float32, device=dev); v = v - (v.max(0).values + v.min(0).values) / 2; v = v / v.abs().max()
    tri = torch.tensor(g.faces, dtype=torch.int32, device=dev)
    uv = torch.tensor(g.visual.uv, dtype=torch.float32, device=dev); uv[:, 1] = 1 - uv[:, 1]
    tex = torch.tensor(np.asarray(g.visual.material.baseColorTexture.convert("RGB")), dtype=torch.float32, device=dev)[None] / 255
    a, b = np.radians(yaw), np.radians(pitch)
    ry = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32, device=dev)
    rx = torch.tensor([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]], dtype=torch.float32, device=dev)
    m = rx @ ry; p = v @ m.T; R = OUT * SS
    clip = torch.cat([p[:, :1] * .9, p[:, 1:2] * .9, p[:, 2:3] * .5, torch.ones_like(p[:, :1])], 1)[None]
    rast, _ = dr.rasterize(ctx, clip, tri, (R, R)); t, _ = dr.interpolate(uv[None], rast, tri)
    alb = dr.texture(tex, t, filter_mode="linear")
    fn = F.normalize(torch.cross(v[tri[:, 1].long()] - v[tri[:, 0].long()], v[tri[:, 2].long()] - v[tri[:, 0].long()], dim=1), dim=1)
    n = (fn @ m.T)[(rast[..., 3].long() - 1).clamp(min=0)]
    shade = 0.45 + 0.55 * (n @ F.normalize(torch.tensor([.4, .6, -.7], device=dev), dim=0)).abs().unsqueeze(-1)
    col = torch.where(rast[..., 3:] > 0, alb * shade * 1.15, torch.ones_like(alb))
    col = F.avg_pool2d(col[0].permute(2, 0, 1)[None], SS)[0].permute(1, 2, 0)
    return (col.flip(0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def render(a, b, path):
    import nvdiffrast.torch as dr

    ctx = dr.RasterizeCudaContext()
    rows = [np.concatenate([shot(mesh, y, p, ctx) for y, p in ((20, -15), (200, -15))], 1) for mesh in (a, b)]
    img = Image.fromarray(np.concatenate(rows, 0))
    draw = ImageDraw.Draw(img)
    for y, label in ((8, "AMD RX 9070 XT"), (OUT + 8, "NVIDIA RTX 4090")):
        draw.text((10, y), label, fill="black")
    img.save(path, quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amd_dir", type=Path)
    parser.add_argument("nv_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for pair in args.names:
        amd, _, nv = pair.partition("=")
        nv = nv or amd
        a, sa = load(args.amd_dir / amd / "mesh/mesh.glb")
        b, sb = load(args.nv_dir / nv / "mesh.glb")
        report[amd] = {"amd": sa, "nvidia": sb, "reference": nv, **compare(a, b, args.samples, args.seed)}
        if not args.metrics_only:
            render(a, b, args.out_dir / (amd + ".jpg"))
        print(amd, report[amd]["surface_distance"]["mean"], flush=True)
        (args.out_dir / "parity.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
