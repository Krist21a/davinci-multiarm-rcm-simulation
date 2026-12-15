"""No external storage access needed to check the archived release scope."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/data'))
import phase4_evaluation_archive as archive

RECEIPT = ROOT/'validation/task/phase4_evaluation_archive_v1/receipt.json'


class HistoricalEvaluation(unittest.TestCase):
    def test_original_sources_and_volume(self):
        note = archive.read(RECEIPT,'3f4fc1a809e34943e62f0d4196d9dfe738d7276556e9e190d3762756a12ed67e')
        proof = note['verified']
        self.assertEqual(note['release']['verification'],note['verification'])
        self.assertEqual(proof['manifest'],note['release']['manifest'])
        self.assertEqual(proof['manifest'],'a0a41e85faf529e39ebd60741d4d02273a1e355d03d1400368607535689a6d45')
        self.assertTrue(proof['exact_npz_bytes'])
        self.assertEqual(proof['receipt'],archive.SUMMARY)
        self.assertEqual(archive.hashed(archive.PUBLIC/'finish.json'),archive.FINISH)
        summary = archive.read(archive.PUBLIC/'summary.json',proof['receipt'])
        self.assertTrue(summary['passed'] and not summary['qualification'] and not summary['online'])
        self.assertEqual(note['sources'],archive.plan()['sources'])
        self.assertEqual(note['retained'],dict(families=32,episodes=256,sidecars=2560,clouds=32))
        self.assertEqual(len(archive.FAMILIES)*len(archive.SLOTS),proof['episodes'])
        self.assertEqual((proof['episodes'],proof['frames']),(256,2560))
        self.assertEqual((proof['original_bytes'],proof['packed_bytes']),(23297476194,2245413631))
        self.assertEqual(note['release']['restored_sample'],10)
        self.assertEqual(note['release']['count'],proof['frames'])
        self.assertEqual(note['release']['original_bytes'],proof['original_bytes'])
        self.assertEqual(note['release']['restore_script'],'b7acc6cdc6c79a8902f376f75ae31074466a7e0e3310b8aa38304a221360fdb7')
        self.assertEqual(note['release']['runtime'],'1285203427d2726667238fac73c932336b3f595420c974156953f1a8a3ffc3b0')
        self.assertEqual(note['release']['note'],'be44c2c41aa21b072db6acc008086e20816b4dd720c976224490f48f995979b8')

    def test_missing_episode_wrong_shot_or_unsupported_version(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = archive.plan()
            protocol['sources'] = {}
            pin = archive.save(root/'plan.json',protocol)
            episodes = {k+'/'+s:dict(size=1,files={name:dict(size=1) for name in archive.delta.SHOTS})
                        for k in archive.FAMILIES for s in archive.SLOTS}
            doc = dict(plan=pin,episodes=episodes,original_bytes=2560,packed_bytes=256)
            with patch.object(archive,'plan',return_value=protocol):
                path = root/'manifest.json'
                self.assertEqual(archive.checked(root,archive.save(path,doc)),doc)
                first = next(iter(episodes))
                path.unlink()
                episodes[first]['files']['support.npz'] = episodes[first]['files'].pop('000_work.npz')
                with self.assertRaises(ValueError):
                    archive.checked(root,archive.save(path,doc))
                path.unlink()
                episodes.pop(first)
                with self.assertRaises(ValueError):
                    archive.checked(root,archive.save(path,doc))
            with self.assertRaises(ValueError):
                archive.checked(root,archive.hashed(path))


if __name__ == '__main__':
    unittest.main()
