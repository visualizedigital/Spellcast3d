"""Tiny CPU sheets with known metric distances and glTF PBR channels."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from parity_compare import compare, load


def sheet(z, rgba=(255, 255, 255, 255), mr=(255, 255, 0)):
    v = np.array([[0., 0., z], [1., 0., z], [0., 1., z], [1., 1., z]])
    return trimesh.Trimesh(v, [[0, 1, 2], [2, 1, 3]], process=False, visual=TextureVisuals(uv=v[:, :2],
        material=PBRMaterial(baseColorTexture=Image.new("RGBA", (4, 4), rgba),
                             metallicRoughnessTexture=Image.new("RGB", (4, 4), mr), alphaMode="BLEND")))


class ParityTests(unittest.TestCase):
    def test_self_distance_and_components_on_round_trip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet.glb"
            sheet(0).export(path)
            mesh, stats = load(path)
            report = compare(mesh, mesh, 512, 42)
            self.assertLess(report["surface_distance"]["p95"], 1e-14)
            self.assertEqual(stats["pieces"], 1)
            self.assertAlmostEqual(stats["area"], 1)
            self.assertEqual(report["materials"]["amd"]["alpha"]["mae_to_other"], 0)

    def test_parallel_sheets(self):
        a, b = sheet(0), sheet(.25)
        result = compare(a, b, 512, 42)
        for direction in ("amd_to_nvidia", "nvidia_to_amd"):
            for metric in result["surface_distance"][direction].values():
                self.assertAlmostEqual(metric, .25 / np.sqrt(2))
        self.assertEqual(compare(a, b, 512, 42), result)

    def test_only_changed_channel_mismatches(self):
        a = sheet(0)
        for key, b in [("alpha", sheet(0, rgba=(255, 255, 255, 0))), ("metallic", sheet(0, mr=(255, 255, 255))),
                       ("roughness", sheet(0, mr=(255, 0, 0)))]:
            for side in compare(a, b, 256, 42)["materials"].values():
                for name in ("alpha", "metallic", "roughness"):
                    self.assertEqual(side[name]["mae_to_other"], float(name == key))
