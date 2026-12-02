"""CPU checks for the RX large-convolution bisection and its observed ATen operations."""
import sys
import tempfile
import unittest
import hashlib
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires the Pixal3D venv")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code/hi3d"), str(ROOT / "rocm-tests/tools")]
try:
    import hi3d_bisect as job
    from sparc3d.models.autoencoders import streamed
    from sparc3d.ops import sparse_backend as sparse
finally:
    del sys.path[:2]


class BisectTests(unittest.TestCase):
    def test_prefix_records_first_differing_slab_and_every_input(self):
        # A row-position-dependent surrogate convolution makes only the second low-budget slab differ.
        coords = torch.tensor([[i, 0, 0] for i in range(8)], dtype=torch.int32)
        feat = torch.arange(8, dtype=torch.float16).view(-1, 1)
        level = streamed.Level.build(coords, 8)
        conv = sparse.FlexSubMConv3d(1, 1)

        class Decoder:
            device = torch.device("cpu")
            _latent_level = staticmethod(lambda *args: (level, feat, torch.eye(4)))

            def __init__(self, budget):
                self.sweeps = [dict(sweep="latent", level=0)]
                self.budget = budget

            def _pieces(self, kind, index, level):
                self.sweeps.append(dict(sweep=kind, level=index))
                cuts = [0, 8] if self.budget == 12288 else [0, 4, 8]
                return [streamed.Piece(a, b, 0, 8) for a, b in zip(cuts, cuts[1:])]

            def __call__(self, *args):
                self._latent_level()
                streamed.Moments(1, self.device).add(feat)
                self.sweeps.extend([{}] * 14)
                for p in self._pieces("resnet1", 3, level):
                    ((a, b),), _, _ = streamed.piece_rows(level, p)
                    streamed.sparse_conv(conv, feat[a:b], coords[a:b], 8, True)

        def load(_latent, budget):
            return Decoder(budget), dict(coords=coords, feats=feat, structure=1), "fixture", "cpu"

        def synthetic(_conv, x, *_):
            return x + torch.arange(len(x)).half().view(-1, 1)

        with tempfile.TemporaryDirectory() as tmp, patch.object(job, "load_decoder", load), \
                patch.object(streamed, "sparse_conv", synthetic):
            run = Path(tmp)
            for budget, calls in [(12288, [8]), (8192, [5, 5])]:
                path = run / "baseline" / str(budget)
                path.mkdir(parents=True)
                key = job.TARGET + "/conv-output"
                job.write(path / "decode.json", dict(latent_sha256="fixture", large_windows=[[n] for n in calls],
                          sweeps=[{}]*15 + [dict(slabs=len(calls))],
                          fingerprints={key: hashlib.sha256(bytes(2)).hexdigest()}))
                job.prefix(run, None, budget, run / "baseline")
            r = job.read(run / "bisection.json")
            self.assertTrue(r["matches_archived_windows"] and r["matches_archived_output_sample"])
            self.assertEqual(r["different_prefix_hashes"], [])
            self.assertEqual((r["witnesses"][0]["low_slab"], r["witnesses"][0]["row"]), (1, 4))
            self.assertEqual([s["checks"]["output"]["different_elements"] for s in r["slabs"]], [0, 4])
            self.assertTrue(all(s["checks"]["input"]["different_elements"] == 0 for s in r["slabs"]))

    def test_join_uses_global_owners_and_checks_halo_bits(self):
        values = np.arange(14, dtype=np.float16).reshape(7, 2)
        slabs = [dict(id=0, core=(0, 3), window=(0, 4)), dict(id=1, core=(3, 7), window=(2, 7))]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for slab in slabs:
                path = run / str(slab["id"])
                path.mkdir()
                np.save(path / "input.npy", values[slice(*slab["window"])])
                np.save(path / "output.npy", values[slice(*slab["core"])])
            rows = values[2:6].copy()
            rows[1, 1] += 1
            probes = []
            result = job.compare_rows(torch.from_numpy(rows), 2, slabs, run, "output", probes)
            self.assertEqual(result["different_elements"], 1)
            self.assertEqual((probes[0]["row"], probes[0]["high_slab"], probes[0]["channel"]), (3, 1, 1))
            rows = values[:2].copy()
            rows[0, 0] = -0.
            self.assertEqual(job.compare_rows(rows, 0, slabs, run, "input")["different_elements"], 1)

    @torch.inference_mode()
    @patch.object(torch.version, "hip", "7.13")
    def test_actual_center_mirrors_halo_and_deliberately_missing_neighbor(self):
        coords = torch.cartesian_prod(torch.arange(5), torch.arange(3), torch.arange(3)).int()
        x = torch.arange(len(coords), dtype=torch.float16)[:, None].expand(-1, 2).contiguous()
        conv = sparse.FlexSubMConv3d(2, 2)
        conv.weight.fill_(1.)
        conv.bias.fill_(1.)
        p = dict(row=22, channel=1, high_slab=0, low_slab=0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(conv, "HIP_CHUNK_ROWS", 8):
            run = Path(tmp)
            for budget, side, start in [(12288, "high", 0), (8192, "low", 9)]:
                prefix = dict(resolution=5, slabs=[dict(id=0, window=(start, len(x)))])
                folder = run / str(budget)
                folder.mkdir()
                job.write(folder / "prefix.json", prefix)
                grid, feat = coords[start:], x[start:]
                job.store_slab(folder / "0", grid, feat)
                idx = torch.cat((torch.zeros_like(grid[:, :1]), grid), dim=1)
                full = conv(sparse.FlexSparseTensor(feat, idx, [5]*3, 1), large=True).features
                p[side + "_bits"] = int(job.bits(job.cpu(full[p["row"]-start, 1])))
            a, = job.layer_trace(run, True, [p], conv, "cpu")
            b, = job.layer_trace(run, False, [p], conv, "cpu")
            self.assertTrue(a["matches"] and b["matches"])
            self.assertEqual(job.first_change(a, b, 13)["operation"], "equal")
            self.assertEqual(set(a["offsets"]), set(range(27)))
            for i, records in a["offsets"].items():
                entry, = records
                xyz = coords[p["row"]].numpy() + np.array(np.unravel_index(i, (3, 3, 3))) - 1
                self.assertEqual(entry["source"], xyz.tolist())
                self.assertEqual(entry["gemm_shape"], [8, 2])
            last, = a["offsets"][14]
            total = np.array(last["sum_bits"], dtype=np.uint32).view(np.float32)
            self.assertEqual(a["expected_bits"], int(job.bits(np.array(total + 1, dtype=np.float16))))
            control = dict(high=a["offsets"][13][0], low=b["offsets"][13][0], offset=13)
            result = job.slot_control(run / "12288", job.read(run / "12288/prefix.json"), p, control, conv, "cpu")
            self.assertNotEqual(*result["slots"])
            self.assertTrue(result["reproduces_both"])
            del b["offsets"][26]
            self.assertEqual(job.first_change(a, b, 13)["operation"], "neighbor-count")


if __name__ == "__main__":
    unittest.main()
