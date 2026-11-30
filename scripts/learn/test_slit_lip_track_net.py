import unittest

import torch

import slit_lip_track_net as net


class SlitLipTrackNetTests(unittest.TestCase):
    def test_cpu_forward_shapes_and_finite_outputs(self):
        torch.manual_seed(0)
        model = net.SlitLipTrackNet().eval()
        reference = torch.randn(1, 4, 32, 32)
        current = torch.randn(1, 4, 32, 32)
        k = torch.rand(1, 4)
        with torch.no_grad():
            pred = model(reference, current, k)
        self.assertEqual(set(pred), {'mask', 'heat', 'log_var', 'visibility', 'forward', 'backward'})
        self.assertEqual(pred['mask'].shape, (1, 5, 32, 32))
        self.assertEqual(pred['heat'].shape, (1, 3, 32, 32))
        self.assertEqual(pred['log_var'].shape, (1, 3, 32, 32))
        self.assertEqual(pred['visibility'].shape, (1, 3))
        self.assertEqual(pred['forward'].shape, (1, 2, 8, 8))
        self.assertEqual(pred['backward'].shape, (1, 2, 8, 8))
        for value in pred.values():
            self.assertTrue(torch.isfinite(value).all())

    def interface_fixture(self):
        pred = {
            'mask': torch.zeros(1, 5, 32, 32),
            'heat': torch.randn(1, 3, 32, 32),
            'log_var': torch.zeros(1, 3, 32, 32),
            'visibility': torch.zeros(1, 3),
            'forward': torch.zeros(1, 2, 8, 8),
            'backward': torch.zeros(1, 2, 8, 8),
        }
        target = {
            'mask': torch.zeros(1, 32, 32, dtype=torch.long),
            'points': torch.tensor([[[4., 5.], [10., 11.], [20., 21.]]]),
            'point_ok': torch.tensor([[True, False, False]]),
            'from_xy': torch.tensor([[[4., 5.], [10., 11.]]]),
            'to_xy': torch.tensor([[[6., 4.], [9., 12.]]]),
            'track_ok': torch.tensor([[True, False]]),
        }
        return pred, target

    def test_wrong_interface_keys_are_not_accepted(self):
        pred, target = self.interface_fixture()
        with self.assertRaises(ValueError):
            net.losses(pred, target | {'extra': 0})
        with self.assertRaises(ValueError):
            net.losses(pred | {'extra': 0}, target)
        missing = dict(target)
        del missing['track_ok']
        with self.assertRaises(ValueError):
            net.losses(pred, missing)

    def test_unknown_only_semantic_labels_give_zero_finite_losses(self):
        pred, target = self.interface_fixture()
        target['mask'].fill_(255)
        target['point_ok'].fill_(False)
        target['track_ok'].fill_(False)
        out = net.losses(pred, target)
        for value in out.values():
            self.assertTrue(torch.isfinite(value))
            self.assertEqual(float(value), 0.)

    def test_point_loss_applies_only_to_true_point_masks(self):
        pred, target = self.interface_fixture()
        first = net.losses(pred, target)['heat']
        changed = dict(target)
        changed['points'] = target['points'].clone()
        changed['points'][0, 1] = torch.tensor([25., 26.])
        second = net.losses(pred, changed)['heat']
        self.assertTrue(torch.allclose(first, second))

    def test_sample_flow_reads_constant_field_at_interior_pixels(self):
        flow = torch.zeros(1, 2, 8, 8)
        flow[:, 0] = 2.
        flow[:, 1] = -1.
        xy = torch.tensor([[[4., 5.], [20., 21.]]])
        sampled = net.sample_flow(flow, xy, (32, 32))
        expected = torch.tensor([[[2., -1.], [2., -1.]]])
        torch.testing.assert_close(sampled, expected)


if __name__ == '__main__':
    unittest.main()
