"""In-memory checks for byte-shuffled depth and the unchanged scoring format."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'data'))
import phase4_camera_archive as store


class Archive(unittest.TestCase):
    def test_sealed_pilot_receipt(self):
        root = Path(__file__).resolve().parents[2]
        proof = root/'validation/task/phase4_open_refresh_v1'
        raw = (proof/'storage.json').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), '2c72a16f040026e8a49797cea1b8060250be6515288da31a87ae6e3d1117fbc7')
        doc = json.loads(raw)
        for key, path in [('source', proof/'summary.json'), ('codec', Path(store.__file__)),
                          ('verifier', root/'scripts/analysis/verify_phase4_camera_archive.py')]:
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), doc[key])
        frames = doc['frames']
        self.assertEqual(set(frames), {f'probe_{b}_{j}/{i:03d}_'+('review' if i%2 else 'work')
                                       for b in range(4) for j in range(2) for i in range(10)})
        for key in ('bytes', 'packed_bytes'):
            self.assertEqual(doc[key], sum(row[key] for row in frames.values()))
        self.assertLess(doc['packed_bytes'], doc['bytes'])

    def setUp(self):
        rng = np.random.default_rng(42)
        self.rgb = rng.integers(0, 256, size=(91, 73, 3), dtype=np.uint8)[::-1]
        self.depth = rng.random((91, 73), dtype=np.float32)[::-1]
        self.depth[::7] = 0
        self.depth[1, :2] = [np.nextafter(np.float32(0), np.float32(1)), np.finfo(np.float32).max]
        self.valid = self.depth > 0
        self.frames = dict(rgb=self.rgb, depth=self.depth, valid=self.valid)

    def test_every_bit_and_original_layout(self):
        output = BytesIO()
        store.SensorArrays().savez_compressed(output, **self.frames)
        data = output.getvalue()
        path = Mock()
        path.open.side_effect = lambda mode: BytesIO(data)
        with self.assertRaises(ValueError):
            store.exposure(path, '0'*64)
        result = store.exposure(path, sha256(data).hexdigest())
        for x, y in zip(self.frames.values(), result, strict=True):
            self.assertEqual(x.dtype, y.dtype)
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(x.tobytes(), y.tobytes())
            self.assertTrue(y.flags.c_contiguous)

    def test_invalid_or_mixed_arrays_rejected(self):
        for changes in (dict(valid=~self.valid), dict(depth=self.depth.astype('f8')),
                        dict(rgb=self.rgb[1:]), dict(nodes=self.depth)):
            with self.assertRaises(ValueError):
                store.SensorArrays().savez_compressed(BytesIO(), **{**self.frames, **changes})
        for invalid in (np.inf, -0., np.nan, -.1):
            self.depth[0, 1] = invalid
            with self.assertRaises(ValueError):
                store.write(BytesIO(), **self.frames)

    def test_sidecar_and_unexpected_channels(self):
        out = BytesIO()
        args = dict(nodes=self.depth, q=np.arange(7), stamp=.5)
        store.SensorArrays().savez_compressed(out, **args)
        native = BytesIO()
        np.savez_compressed(native, **args)
        self.assertEqual(out.getvalue(), native.getvalue())
        for extra in ({}, {'q': np.arange(7)}):
            stream = BytesIO()
            np.savez_compressed(stream, rgb=self.rgb, depth_le_bytes=np.ones((3, 91, 73), 'u1'),
                                valid=self.valid, **extra)
            stream.seek(0)
            with self.assertRaises(ValueError):
                store.decode(stream)


if __name__ == '__main__':
    unittest.main()
