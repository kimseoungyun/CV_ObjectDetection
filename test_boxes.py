"""Small deterministic fixtures for SSD postprocessing, without images or weights."""
import unittest

import torch

from utils.ssd_model import decode, nm_suppression


class BoxTest(unittest.TestCase):
    def test_zero_offsets_preserve_anchor_geometry(self):
        anchors = torch.tensor([[0.5, 0.4, 0.6, 0.2], [0.2, 0.7, 0.2, 0.4]])
        actual = decode(torch.zeros_like(anchors), anchors)
        expected = torch.tensor([[0.2, 0.3, 0.8, 0.5], [0.1, 0.5, 0.3, 0.9]])
        torch.testing.assert_close(actual, expected)

    def test_nms_keeps_strongest_and_distant_box(self):
        boxes = torch.tensor([[0., 0., 4., 4.], [0., 0., 4., 3.], [8., 8., 9., 9.]])
        indices, count = nm_suppression(boxes, torch.tensor([0.6, 0.9, 0.7]))
        self.assertEqual(indices[:count].tolist(), [1, 2])

    def test_nms_with_no_candidates(self):
        _, count = nm_suppression(torch.empty(0, 4), torch.empty(0))
        self.assertEqual(count, 0)
