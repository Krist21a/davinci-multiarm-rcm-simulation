"""Round-trip native images and keep camera-only inputs separate from mechanical records."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data'))
import phase4_delta as delta
import phase4_family_archive as archive


def sample(i):
    rng = np.random.default_rng(82+i)
    size = (41,37) if i%2 else (30,29)
    rgb = rng.integers(0,256,size=(*size,3),dtype=np.uint8)
    depth = rng.uniform(.10,.17,size).astype('<f4')
    depth[::3,:5] = 0
    depth[-1,0] = np.nextafter(np.float32(0),np.float32(1))
    return rgb,depth,depth>0


def background():
    return [(sample(i)[0],sample(i)[1].view('u4')) for i in (40,41)]


class Delta(unittest.TestCase):
    def test_lossless_and_bound(self):
        enc = delta.Sequence(background(),715)
        dec = delta.Sequence(background(),715)
        for i,k in enumerate(delta.SHOTS):
            s = BytesIO()
            enc.encode(s,k,*sample(i))
            blob = s.getvalue()
            pin = sha256(blob).hexdigest()
            if i==0:
                for key,seed,digest in [(k,714,pin),(k,715,'0'*64),(delta.SHOTS[1],715,pin)]:
                    with self.assertRaises(ValueError):
                        delta.Sequence(background(),seed).decode(blob,key,digest)
            for actual,expected in zip(dec.decode(blob,k,pin),sample(i),strict=True):
                self.assertEqual(actual.dtype,expected.dtype)
                self.assertEqual(actual.tobytes(),expected.tobytes())

    def test_split_restore_and_integrity(self):
        bg = background()
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            dest = root/'staging/probe_0_0'
            dest.mkdir(parents=True)
            enc = delta.SensorArrays(bg,753)
            for i,key in enumerate(delta.SHOTS):
                with (dest/key).open('xb') as f:
                    enc.savez_compressed(f,**dict(zip(delta.native.NATIVE,sample(i),strict=True)))
            side = dest/'scoring'
            side.mkdir()
            (side/delta.SHOTS[0]).write_bytes(b'structural sidecar')
            record = archive.archive(root,bg,{'probe_0_0':{'seed':753}})
            self.assertEqual(len(record['frames']),10)
            self.assertEqual(list(record['other']),['probe_0_0/scoring/000_work.npz'])
            with self.assertRaises(ValueError):
                archive.release_staging(root,dict(record,camera='wrong'))
            self.assertTrue(dest.exists())
            archive.release_staging(root,record)
            self.assertFalse(dest.exists())
            with archive.restore(root,record) as copy:
                self.assertEqual((copy/'probe_0_0/scoring/000_work.npz').read_bytes(),b'structural sidecar')
            self.assertFalse(copy.exists())
            for bad in ('../case','C:/test','/bad','a/b\\sub','a//b'):
                with self.assertRaises(ValueError):
                    archive.safe(root,bad)


if __name__=='__main__':
    unittest.main()
