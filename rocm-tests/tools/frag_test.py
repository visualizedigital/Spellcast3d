"""Small CPU regression fixtures for frag_replay, including a two-sided ray check."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from frag_replay import ROOT, components, cpu_rays, cut_splits, retrace_source_rays


class FragmentTests(unittest.TestCase):
    def test_failed_probe_write_preserves_ray_vote(self):
        import torch
        sys.path.insert(0, str(ROOT / "code/spellcast/launchers"))
        from pixal3d_server import escape_share

        class Rays:
            def ray_hits(self, origins, towards):
                return towards[:, 0] > 0

        points = torch.zeros((3, 3))
        baseline = escape_share(Rays(), points, 16, torch.Generator().manual_seed(0))
        with TemporaryDirectory() as tmp, patch("numpy.savez", side_effect=OSError("synthetic disk full")):
            captured = escape_share(Rays(), points, 16, torch.Generator().manual_seed(0), dump=Path(tmp))
        self.assertTrue(torch.equal(captured, baseline))

    def test_welded_seams_and_unused_vertices(self):
        # Two triangles touch only at a corner split by a UV seam. The last vertex has no faces.
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.0000002, 0, 0], [-1, 0, 0], [0, -1, 0],
                    [3, 0, 0], [4, 0, 0], [3, 1, 0], [9, 9, 9]]
        faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)
        for dtype in (np.float32, np.float64):
            result = components(np.array(vertices, dtype=dtype), faces)
            self.assertEqual(result["pieces"], 2)
            self.assertEqual(result["vertex_only_labels"], 1)
            self.assertEqual([c["faces"] for c in result["components"]], [2, 1])
            np.testing.assert_allclose([c["area"] for c in result["components"]], [1, 0.5], rtol=1e-6)
            self.assertAlmostEqual(result["loose_area_share"], 1 / 3, places=6)

    def test_empty_and_zero_area(self):
        vertices = np.zeros((1, 3), dtype=np.float32)
        for n in (0, 1):
            result = components(vertices, np.zeros((n, 3), dtype=np.int32))
            self.assertEqual(result["pieces"], n)
            self.assertEqual(result["total_area"], 0.0)

    def test_cut_splits_even_when_total_piece_count_is_unchanged(self):
        vertices = np.arange(30).reshape(-1, 3)
        faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6], [7, 8, 9]])
        cut = cut_splits(vertices, faces, np.array([False, True, False, True]))
        self.assertEqual(cut["kept_pieces"], 2)
        self.assertEqual(cut["parents_removed_entirely"], 1)
        self.assertEqual(cut["extra_pieces_from_splits"], 1)
        self.assertEqual(cut["splits"], [{"parent_faces": 3, "child_faces": [1, 1]}])

    def test_reference_checks_saved_rays_from_either_side(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "01-decoded.npz", vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
                     faces=np.array([[0, 1, 2]], np.int32))
            points = np.array([[0.25, 0.25, -1], [0.25, 0.25, 1]], np.float32)
            directions = np.array([[0, 0, 1], [0, 0, -1]], np.float32)
            # Inject one simulated false GPU miss. It changes a ray but leaves that point's vote intact.
            escaped = np.array([[True, True], [True, False]])
            np.savez(folder / "rays-3.npz", points=points, directions=directions, escaped=escaped)
            info = {"tested_shells": [{"piece": 3, "faces": 21, "seeing_out": 1.0, "hollow": True}],
                    "point_threshold": 0.5, "shell_threshold": 0.7}
            (folder / "classifier.json").write_text(json.dumps(info))
            # A second backend corrects the first ray. Trace the recorded Cartesian product in order.
            import torch
            class Plane:
                def ray_hits(self, origins, directions):
                    return origins[:, 2] * directions[:, 2] < 0

            with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
                retrace_source_rays(Plane(), folder, folder / "retraced")
            cpu_rays(folder, folder / "checked.json", folder / "retraced")
            row, = json.loads((folder / "checked.json").read_text())
            self.assertEqual(row["gpu_escape_cpu_hit"], 1)
            self.assertEqual(row["cpu_escape_gpu_hit"], 0)
            self.assertEqual(row["point_disagreements"], 0)
            self.assertTrue(row["cpu_hollow"])
            self.assertEqual(row["original_errors_resolved"], 1)
            self.assertEqual(row["new_ray_errors"], 0)
            self.assertEqual(row["retraced_point_disagreements"], 0)


if __name__ == "__main__":
    unittest.main()
