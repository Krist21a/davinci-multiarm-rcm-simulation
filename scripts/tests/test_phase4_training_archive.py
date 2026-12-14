"""Cold storage must reproduce the full NPZ file, not only an equivalent image."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/data'))
import phase4_training_archive as cold

KEY = 'family_006/probe_2_0'


def image(seed):
    rng = np.random.default_rng(712+seed)
    shape = (32,43) if seed%2 else (29,35)
    depths = rng.uniform(.10,.17,shape).astype('<f4')
    depths[::2,4:7] = 0
    return rng.integers(0,256,(*shape,3),dtype=np.uint8),depths,depths>0


class TrainingArchive(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.store = root/'cold'
        self.dest = root/'restored'
        self.train = root/'raw'
        (self.store/'episodes').mkdir(parents=True)
        (self.train/KEY).mkdir(parents=True)
        self.bg = [(image(i)[0],image(i)[1].view('<u4')) for i in (12,13)]
        files = {}
        for i,name in enumerate(cold.delta.SHOTS):
            path = self.train/KEY/name
            with path.open('xb') as f:
                cold.camera.write(f,*image(i))
            files[name] = dict(original=cold.hashed(path),size=path.stat().st_size)
        self.metadata = dict(seed=873,files=files)
        self.row = cold.encode(self.train,self.store,self.bg,KEY,self.metadata)

    def restore(self,row):
        return cold.decode(self.store,self.bg,KEY,row,self.train,self.dest)

    def test_whole_file_recovery_and_existing_paths(self):
        self.assertEqual(self.restore(self.row),10)
        self.assertEqual(self.restore(self.row),0)
        for name in cold.delta.SHOTS:
            self.assertEqual((self.train/KEY/name).read_bytes(),(self.dest/KEY/name).read_bytes())
        first = self.dest/KEY/cold.delta.SHOTS[0]
        first.write_bytes(b'existing data')
        with self.assertRaises(ValueError):
            self.restore(self.row)
        self.assertEqual(first.read_bytes(),b'existing data')
        with self.assertRaises(FileExistsError):
            cold.encode(self.train,self.store,self.bg,KEY,self.metadata)

    def test_never_convert_changed_source_into_a_verified_copy(self):
        path = self.train/KEY/cold.delta.SHOTS[0]
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaises(ValueError):
            self.restore(self.row)
        self.assertFalse(self.dest.exists())

    def test_container_hash_is_independent_of_pixel_digest(self):
        for key in ('size','original','delta'):
            row = deepcopy(self.row)
            row['files'][cold.delta.SHOTS[0]][key] = 0
            with self.assertRaises(ValueError):
                self.restore(row)
            self.assertFalse(self.dest.exists())
        with self.assertRaises(ValueError):
            self.restore(dict(self.row,seed=113))
        with self.assertRaises(ValueError):
            self.restore(dict(self.row,files=dict(reversed(self.row['files'].items()))))
        self.assertFalse(self.dest.exists())

    def test_damage_never_writes_an_output(self):
        path = cold.archive_path(self.store,KEY)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.restore(self.row)
        self.assertFalse(self.dest.exists())

    def test_confine_restore_to_known_filenames(self):
        for path in ('','a/../b','/test','C:/test','a\\b','b//d','./x','a/b:ads'):
            with self.assertRaises(ValueError):
                cold.safe(self.train,path)
        for path in ('../probe_0_0','family_001/test','family_001/probe_4_0','family_002/probe_0_0/foo'):
            with self.assertRaises(ValueError):
                cold.archive_path(self.store,path)

    def test_data_scope_and_decoder_sources(self):
        home = ROOT/'validation/task/phase4_narrow_development_v3'
        receipt = cold.read(home/'train-receipt.json',cold.RECEIPT)
        self.assertEqual(receipt['split'],'train')
        self.assertEqual(receipt['schedule'],cold.hashed(home/'schedule.json'))
        self.assertEqual(receipt['mechanical']['episodes'],384)
        for name,pin in cold.CODECS.items():
            self.assertEqual(cold.hashed(ROOT/'scripts/data'/name),pin)

    def test_sealed_training_archive_receipt(self):
        # Offline check of the recorded evidence only. Do not assume the SSD is mounted.
        path = ROOT/'validation/task/phase4_training_archive_v1/receipt.json'
        doc = cold.read(path,'bdb83ce53f2484de07f9ea3a85434b130b6fd94bd0237869fdc173867e1b74d7')
        proof = doc['verified']
        self.assertTrue(proof['exact_npz_bytes'])
        self.assertEqual(proof['manifest'],'54786f34313d667ccf53a2fb4df92edb78f8f33962c33d354830ca576f612283')
        self.assertEqual(proof['sources'],cold.sources())
        self.assertEqual(proof['receipt'],cold.RECEIPT)
        self.assertEqual(proof['policy'],cold.POLICY)
        self.assertEqual(doc['retained'],dict(families=48,episodes=384,clouds=48,sidecars=3840))
        self.assertEqual(doc['original_npz_paths_released'],proof['frames'])
        self.assertEqual(proof['frames'],3840)
        self.assertEqual(doc['sample_restored'],len(cold.delta.SHOTS))
        self.assertEqual(proof['original_bytes'],34946110561)
        self.assertLess(proof['packed_bytes'],doc['archive_size'])
        self.assertLess(doc['archive_size'],proof['original_bytes'])
        self.assertFalse(doc['acquisition'] or doc['online'] or doc['qualification'])


if __name__=='__main__':
    unittest.main()
