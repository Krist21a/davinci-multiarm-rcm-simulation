"""A bright sheet must not disappear when chroma products exceed signed int16."""
import unittest

import numpy as np

from s2a2_outer_wide import observe


class ProductWidth(unittest.TestCase):
    def test_colour_predicate_above_int16_range(self):
        rgb=np.full((480,640,3),[50,60,68],np.uint8)
        z=np.full(rgb.shape[:2],.15,np.float32)
        rgb[210:270,260:380]=[172,94,110]
        z[210:270,260:380]=.1
        got=observe(rgb,z,[640,480,500,1])
        self.assertIsNone(got['reason'])
        np.testing.assert_allclose(got['widths_mm'],24.,atol=.25)
