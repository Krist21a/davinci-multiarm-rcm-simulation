"""Exercise the full path with the real cropped review format active outside the field reader."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_full_packet as full
from test_phase4_full_field import Camera
from test_phase4_view_shutter import Sim,FIRST,proof


class Combined(Camera,Sim):
    stamp = FIRST.stamp

    def getVisionSensorImg(self,h):
        if tuple(self.size)!=full.camera.SIZE:
            raise RuntimeError('wrong physical field')
        return super().getVisionSensorImg(h)


class Decoder(unittest.TestCase):
    def test_both_formats(self):
        sim = Combined()
        view = full.camera.packet.VIEWS
        original = view.copy()
        review = full.s.resident.VIEWS['wide']
        with patch.dict(view,wide=review):
            full.check_render(sim,42)
            self.assertEqual(view['wide'],review)
            with full.full(sim,42,{}),full.format_wide(),patch.object(
                    full.camera,'witness',return_value=proof()):
                frames,item = full.camera.Wide(sim,42,lambda:FIRST,271).expose(FIRST)
                self.assertEqual(frames[0].shape,(960,1280,3))
                self.assertEqual(item['serial'],0)
            self.assertEqual(view['wide'],review)
            self.assertEqual(full.base.lens(sim,42),full.REVIEW)
            self.assertEqual(sim.renders,2)
        self.assertEqual(original,view)

    def test_incomplete_render(self):
        sim = Combined()
        with patch.dict(full.camera.packet.VIEWS,wide=full.s.resident.VIEWS['wide']),patch.object(
                sim,'getVisionSensorDepth',return_value=(bytes(4),(1,1))):
            with self.assertRaisesRegex(ValueError,'short full-field image'):
                full.check_render(sim,42)
            self.assertEqual(full.base.lens(sim,42),full.REVIEW)
            self.assertEqual(full.camera.packet.VIEWS['wide'],full.s.resident.VIEWS['wide'])
