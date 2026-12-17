"""The offline evidence viewer must not silently substitute a different exposure."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import phase4_chain_gallery as gallery


class Gallery(unittest.TestCase):
    def test_source_is_bound(self):
        data = BytesIO()
        np.savez(data,rgb=np.array([[[0,1,2],[255,254,253]]],dtype=np.uint8))
        packet = data.getvalue()
        pin = sha256(packet).hexdigest()
        with patch.object(Path,'read_bytes',return_value=packet):
            img = gallery.image(Path('unused.npz'),pin,'<wide>')
            self.assertIn('data:image/png;base64,',img)
            self.assertIn('alt="&lt;wide&gt;"',img)
            with self.assertRaises(ValueError):
                gallery.image(Path('unused.npz'),'0'*64,'wide')

    def test_bad_shutter(self):
        log = dict(pair=dict(stamp=1.),observations=dict(arrival=dict(stamp=2.)))
        with self.assertRaises(ValueError):
            gallery.frame_set(Path(),{},'probe_0_0',log,0,{})
        for study in ('','phase4_visual_chain_v1/other','../records'):
            with self.assertRaises(ValueError):
                gallery.render(study,'0'*64)
