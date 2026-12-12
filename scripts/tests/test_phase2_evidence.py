"""Verify marked raw-bundle integrity and safe, write-once restoration."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/data'))
import phase2_evidence as evidence


class Archives(unittest.TestCase):
    def test_shared_arrays_restore_independently(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            raw = base/'capture'
            raw.mkdir()
            image = b'sample-image'
            pin = sha256(image).hexdigest()
            files = {'slot/001_work.npz': pin, 'slot/002_work.npz': pin}
            for path in files:
                (raw/path).parent.mkdir(exist_ok=True)
                (raw/path).write_bytes(image)
            out, index = base/'release.zip', base/'index.json'
            with patch.object(evidence, 'panel', return_value=('dev', files)):
                info = evidence.pack([raw], out, index)
            self.assertEqual(info['unique_streams'], 1)
            with ZipFile(out) as bundle:
                self.assertEqual(bundle.namelist(), [pin])
            dst = base/'unpacked'
            self.assertEqual(evidence.restore(out, 'dev', dst, index), 2)
            for path in files:
                self.assertEqual((dst/path).read_bytes(), image)
            with self.assertRaises(FileExistsError):
                evidence.restore(out, 'dev', dst, index)
            with self.assertRaises(ValueError):
                evidence.restore(out, 'other', base/'missing', index)
            out.write_bytes(out.read_bytes()+b'!')
            with self.assertRaises(ValueError):
                evidence.restore(out, 'dev', base/'damaged', index)
            self.assertFalse((base/'damaged').exists())

    def test_wrong_payload_and_unsafe_destinations_are_rejected(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            out, index = base/'bundle.zip', base/'manifest.json'
            pin = '0'*64
            with ZipFile(out, 'x') as bundle:
                bundle.writestr(pin, b'corrupt')
            for i, path in enumerate(('../run.json', 'c:/run.json', 'slot/../run.json', 'slot/run.json')):
                payload = dict(archive_sha256=evidence.sha(out), unique_streams=1, panels={'dev': {path: pin}})
                index.write_text(json.dumps(payload), encoding='utf-8')
                with self.assertRaises(ValueError):
                    evidence.restore(out, 'dev', base/str(i), index)
            self.assertFalse((base/'run.json').exists())
            self.assertFalse((base/'3/slot/run.json').exists())


if __name__ == '__main__':
    unittest.main()
