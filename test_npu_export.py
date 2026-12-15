import unittest
import torch
from npu_check import Heads, prepare_export, relative_error
from utils.config import config
from utils.ssd_model import SSD


class ExportTest(unittest.TestCase):
    def test_export_preserves_raw_heads(self):
        torch.manual_seed(42)
        net = SSD("train", config())
        with self.assertRaises(ValueError):
            prepare_export(net)
        x = torch.randn(1, 3, 300, 300)
        with torch.no_grad():
            ref = Heads(net.eval())(x)
            export = prepare_export(net)
            for actual, expected in zip(export(x), ref):
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            zeros = torch.zeros(1, 512, 1, 1)
            self.assertTrue(torch.equal(net.L2Norm(zeros), zeros))
            with self.assertRaises(ValueError):
                prepare_export(net)

    def test_error_checks_both_devices(self):
        a = torch.tensor([3., 4.])
        self.assertAlmostEqual(relative_error(2 * a, a), 1.)
        for bad in (torch.ones(1), torch.tensor([float("nan"), 0.]),
                    torch.tensor([0., float("inf")])):
            with self.assertRaises(ValueError):
                relative_error(bad, a)
            with self.assertRaises(ValueError):
                relative_error(a, bad)
