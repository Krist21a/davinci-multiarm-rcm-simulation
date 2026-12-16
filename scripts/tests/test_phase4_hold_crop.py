"""No color change, rebinding or retry in the identity HOLD path."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_hold_crop_replay as study
from phase4_hold_crop_replay import native,offline,ROLES,read,sha


def image(n):
    rgb = np.random.default_rng(n).integers(0,256,(960,1280,3),dtype=np.uint8)
    z = np.full((960,1280),.162,np.float32)
    z[::5,:] = 0.
    result = rgb,z,z>0.
    for a in result:
        a.flags.writeable = False
    return result


class ExactHold(unittest.TestCase):
    def test_packet_and_readonly_origin(self):
        arrays = image(0)
        original,meta = study.visibility.packet((dict(stamp=5.,sha256='a'),arrays[:2]),offline.LENS,False)
        direct = native.crop(*arrays[:2])
        self.assertEqual(meta['digest'],native.digest(direct))
        for a,b in zip(direct,original):
            np.testing.assert_array_equal(a,b)
            with self.assertRaises(ValueError):
                a.flags.writeable = True
        for alternate in (study.offline.color.Response(study.offline.color.SETTINGS[1],.30),
                          study.offline.color.Response(study.offline.color.SETTINGS[0],.15)):
            with self.assertRaises(ValueError):
                native.Session(ROLES,alternate)

    def test_out_of_order_wrong_mask_and_failure_are_terminal(self):
        def issue(session,i,arrays=None):
            def ask(f,packets):
                self.assertEqual(f,offline.host.K[2])
                self.assertEqual(len(packets),2)
                return dict(current=None if i<2 else {},facts={})
            return session.measure(ROLES[i],dict(stamp=i),image(i) if arrays is None else arrays,
                                   ask,offline.host.K[2],lambda *_:None)
        session = native.Session(ROLES,offline.LENS)
        issue(session,0)
        origin = issue(session,1)['ids'][0]
        for i in range(2,len(ROLES)):
            self.assertEqual(issue(session,i)['ids'][0],origin)
        with self.assertRaises(ValueError):
            issue(session,0)
        for kind in ('order','mask','repeat','write'):
            session = native.Session(ROLES,offline.LENS)
            issue(session,0)
            rgb,z,valid = image(0 if kind=='repeat' else 1)
            if kind=='mask':
                valid = np.zeros_like(valid)
                valid.flags.writeable = False
            if kind=='write':
                rgb = rgb.copy()
            with self.assertRaises(ValueError):
                issue(session,2 if kind=='order' else 1,(rgb,z,valid))
            with self.assertRaises(ValueError):
                issue(session,1)

    def test_invalid_and_negative_range(self):
        rgb,z,_ = image(0)
        z = z.copy()
        for bad in (np.nan,np.inf,-.001,.30):
            z[0,0] = bad
            with self.assertRaises(ValueError):
                native.crop(rgb,z)


class SavedComparison(unittest.TestCase):
    def test_both_orderings_and_exact_results(self):
        home = study.HOME/study.ID
        start,lock,results,summary = [read(home/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(home/'start.json'),lock['start'])
        self.assertEqual(sha(home/'lock.json'),summary['lock'])
        self.assertEqual(sha(home/'scores.json'),summary['scores'])
        self.assertEqual(sha(study.OLD/'transport/summary.json'),start['prior'])
        self.assertEqual(list(lock['files']),[n+'.json' for n in study.SLOTS])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in study.summarize(results).items():
            self.assertEqual(summary[k],v,k)
        self.assertEqual(summary['tracking']['count'],24)
        self.assertEqual(summary['all']['count'],32)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['online'])
        reference = read(study.OLD/'transport/scores.json')
        for name,series in results.items():
            for tag,row in series.items():
                self.assertEqual(row['action'],reference[name]['rows'][tag]['action'])
        sample = results[study.SLOTS[1]]['verify']['direct']
        sample['ms'] = 200.001
        self.assertFalse(study.summarize(results)['passed'])
        sample.update(ms=0.,exact=False)
        self.assertFalse(study.summarize(results)['passed'])


if __name__=='__main__':
    unittest.main()
