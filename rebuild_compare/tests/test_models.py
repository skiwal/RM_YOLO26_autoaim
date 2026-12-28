"""Small CPU forward checks of all four routes, independent of archived checkpoints."""
import unittest

import torch

from rebuild_compare.deployment.export import BPort
from rebuild_compare.routes.armornet.train import Bnet, center_box
from rebuild_compare.routes.cascade.train import Spatial
from rebuild_compare.routes.cascade.u_train import build
from rebuild_compare.routes.independent.model import Dnet, Dport
from rebuild_compare.routes.yolo26.train import Thin4, Thin5


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(26)
        torch.set_num_threads(2)

    @torch.no_grad()
    def test_a_preserves_neck_shapes(self):
        p3 = torch.zeros(1, 96, 60, 80)
        p4 = Thin4().eval()(p3)
        p5 = Thin5().eval()(p4)
        self.assertEqual(tuple(p4.shape), (1, 96, 30, 40))
        self.assertEqual(tuple(p5.shape), (1, 192, 15, 20))

    @torch.no_grad()
    def test_b_targets_and_output(self):
        q = torch.tensor([[[[3.0, 7.0], [3.0, 17.0], [17.0, 17.0], [17.0, 7.0]]]])
        center, wh = center_box(q)
        torch.testing.assert_close(center, torch.tensor([[[10.0, 12.0]]]))
        torch.testing.assert_close(wh, torch.tensor([[[14.0, 10.0]]]))
        y = BPort(Bnet("fixed"), 320, 320, fill=True).eval()(torch.zeros(1, 3, 320, 320))
        self.assertEqual(tuple(y.shape), (1, 25200, 22))
        self.assertTrue((y[:, 1600:, 8] == -80).all())

    @torch.no_grad()
    def test_c_proposals_and_spatial_expectation(self):
        y = build(transfer=False).eval()(torch.zeros(1, 3, 240, 320))
        self.assertEqual(tuple(y.shape), (1, 5, 60, 80))
        xy = Spatial().eval().convert(torch.zeros(1, 4, 256)).reshape(4, 2)
        torch.testing.assert_close(xy, torch.full((4, 2), 0.5))

    @torch.no_grad()
    def test_d_natural_and_padded_output(self):
        net = Dnet().eval()
        self.assertEqual(sum(t.numel() for t in net.parameters()), 50978)
        for h, w in [(480, 640), (240, 320)]:
            out = Dport(net, h, w, pad=True)(torch.zeros(1, 3, h, w))
            self.assertEqual(tuple(out.shape), (1, 25200, 22))
            self.assertTrue(torch.isfinite(out).all())
            if w == 320:
                self.assertTrue((out[:, 6300:, 8] == -80).all())
