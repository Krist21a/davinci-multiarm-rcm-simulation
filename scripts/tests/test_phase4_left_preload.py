"""Distinguish retained deep preload from completion of the release sequence."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_left_preload_audit as audit
from phase4_left_preload_audit import initial,read,sha,SLOTS

HOME = initial.HOME/initial.ID


def verify(case,exp,summary,raw):
    root = exp.HOME/exp.ID
    batch = read(root/'registration.json')
    case.assertEqual(sha(exp.SPEC),exp.PIN)
    case.assertEqual(read(exp.SPEC),batch['preload_protocol'])
    for path,pin in batch['acquisition_sources'].items():
        case.assertEqual(sha(exp.ROOT/path),pin,path)
    case.assertEqual(sha(root/'lock.json'),raw)
    files = read(root/'lock.json')
    for n in ('registration.json','outcomes.json'):
        case.assertEqual(sha(root/n),files[n])
    case.assertEqual(files['combined.lua'],batch['shutter'])
    case.assertEqual(sha(root/'summary.json'),summary)
    rows = read(root/'scores.json')
    result = audit.summarize(rows)
    case.assertEqual(read(root/'summary.json'),dict(result,raw=raw,scores=sha(root/'scores.json'),
                                                 audit=sha(Path(audit.__file__))))
    for key,row in rows.items():
        case.assertEqual(row['outcome'],read(root/'outcomes.json')[key])
        case.assertEqual(row['arms']['psm1']['continuous_deep'],[147,171,172,196])
        case.assertGreater(row['arms']['psm1']['depth_mm'],3.65)
        case.assertGreater(row['arms']['psm3']['transfer_mm'],.18)
        for name in ('result.json','support.npz','setup.npz','final.json','uncut.json','run.json'):
            case.assertIn(key+'/'+name,files)
    case.assertEqual(result['loaded'],4)
    case.assertFalse(result['qualification'] or result['cuts'])
    return result


class Preload(unittest.TestCase):
    def test_release_rejection_remains(self):
        result = verify(self,initial,'2e718d1596bf1d4b125b93da109ad0526d03e2029b5f684d891a6326c243f011',
                        '10e613754f7d48cc743ed884a202cacbd634ce72748c51b6f9c8ab9839beb866')
        self.assertEqual(result['refusals'],dict.fromkeys(SLOTS,'lost grasp'))
        self.assertFalse(result['passed'] or result['preload'] or result['released'])

    def test_incomplete_release(self):
        rows = read(HOME/'scores.json')
        rows[SLOTS[0]]['released'] = True
        with self.assertRaises(ValueError):
            audit.summarize(rows)

    def test_invalid_entry(self):
        for p,layer in (([3.45,1.4],.000575),([3.45,1.3375],.00055)):
            with self.assertRaises(ValueError):
                initial.grasp.correction(None,dict(depth_mm=p[0],shift_mm=p[1]),layer,.70)


if __name__=='__main__':
    unittest.main()
