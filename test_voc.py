import unittest
import tempfile
from pathlib import Path

import torch
import numpy as np
from utils.config import config
from utils.ssd_model import DBox, SSD, MultiBoxLoss, Detect, Anno_xml2list
from voc_eval import best_overlap, evaluate, read_voc


class VOCTest(unittest.TestCase):
    def test_difficult_duplicate_and_missing_classes(self):
        b = np.array([0., 0., .1, .1])
        rows = [('a','cat',0,b), ('b','cat',0,b), ('c','cat',1,b), ('d','dog',0,b)]
        pred = [[k,'cat',s,*b] for k,s in zip('caab',[1,.9,.8,.7])]
        r = evaluate(list('abcd'), rows, pred)
        self.assertAlmostEqual(r['mAP50'], 5 / 12)
        self.assertAlmostEqual(r['small_recall'], 2 / 3)
        self.assertEqual(r['classes']['cat']['fp'], 1)

    def test_bad_detection(self):
        with self.assertRaises(ValueError):
            evaluate(['a'], [], [['other', 'dog', 1, 0, 0, 1, 1]])

    def test_anchor_geometry(self):
        for scale in [15, 30]:
            priors = DBox(config(scale)).make_dbox_list()
            self.assertEqual(priors.shape, (8732, 4))
            center, side = priors[200, :2], priors[200, 2:]
            box = torch.cat([center-side/2, center+side/2]).numpy()
            self.assertAlmostEqual(best_overlap(box[None], scale)[0], 1, places=5)

    def test_first_square_only_preserves_others(self):
        base = DBox(config()).make_dbox_list()
        alt = DBox(config(18, square_only=True)).make_dbox_list()
        changed = (base != alt).any(dim=1).nonzero().flatten()
        torch.testing.assert_close(changed, torch.arange(0, 38*38*4, 4))
        torch.testing.assert_close(base[:, :2], alt[:, :2])

    def test_empty_xml(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'Annotations').mkdir()
            (root/'ImageSets/Main').mkdir(parents=True)
            (root/'ImageSets/Main/val.txt').write_text('a\n')
            xml = root/'Annotations/a.xml'
            xml.write_text('<annotation><size><width>30</width><height>20</height></size></annotation>')
            self.assertEqual(read_voc(root,'val'), (['a'], []))
            self.assertEqual(Anno_xml2list(['cat'])(xml,30,20).shape,(0,5))

    def test_model_forward_loss_and_postprocess(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model = SSD('train', config()).eval()
        with torch.no_grad():
            pred = model(torch.zeros(1, 3, 300, 300))
        self.assertEqual(pred[0].shape, (1, 8732, 4))
        self.assertEqual(pred[1].shape, (1, 8732, 21))
        loss = MultiBoxLoss()
        for boxes in [torch.empty(0, 5), torch.tensor([[.1, .2, .5, .6, 1.]])]:
            values = tuple(x.clone().requires_grad_(i < 2) for i,x in enumerate(pred))
            total = sum(loss(values, [boxes]))
            self.assertTrue(torch.isfinite(total))
            total.backward()
            self.assertTrue(torch.isfinite(values[1].grad).all())
        scores = torch.zeros_like(pred[1])
        scores[:,:,0] = 20
        scores[0,0,1] = 40
        out = Detect.apply(torch.zeros_like(pred[0]), scores, pred[2])
        self.assertGreater(out[0,1,0,0].item(), .99)
