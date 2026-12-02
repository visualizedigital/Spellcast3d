"""CPU regression for the accumulation mode announced by the Hi3D launcher."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

code_root = Path(__file__).resolve().parents[2] / "code"
sys.path[:0] = [str(code_root / "pixal3d"), str(code_root / "hi3d")]
from pixal3d.staged import hi3d
from sparc3d.nn import accel
from sparc3d.nn.sparse.attention import int8_attention


class AttentionModeTests(unittest.TestCase):
    def test_launcher_reports_mode_used_by_both_hooks(self):
        x = torch.zeros(1, 64, 1, 96, dtype=torch.float16)
        # Only the device checks and kernel execution are mocked. Install the real hook closures.
        with (patch.object(torch.version, "hip", "cpu-test"), patch.dict(os.environ, PIXAL3D_HI3D_INT8_ATTN="auto"),
              patch.object(hi3d, "_restore_spconv_choices"), patch.dict(int8_attention._state, ok=True),
              patch.object(int8_attention, "usable", return_value=True), patch.object(int8_attention, "attention") as kernel,
              patch.multiple(accel, self_attention=None, cross_attention=None, FUSED=accel.FUSED)):
            for pv_f16, label in [(False, "fp32 accumulation"), (True, "fp16 block sums added in fp32")]:
                with (self.subTest(pv_f16=pv_f16), patch.object(int8_attention, "DEFAULT_PV_F16", pv_f16),
                      patch.object(hi3d, "_kernels_chosen", False), redirect_stdout(StringIO()) as log):
                    hi3d.accelerate("cuda:0")
                    self.assertIn(f"fp16 P and V, {label} (PIXAL3D_HI3D_INT8_ATTN)", log.getvalue())
                    for hook in (accel.self_attention, accel.cross_attention):
                        kernel.reset_mock()
                        hook(x, x, x)
                        kernel.assert_called_once_with(x, x, x, pv_f16=pv_f16)


if __name__ == "__main__":
    unittest.main()
