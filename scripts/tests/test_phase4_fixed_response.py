"""Fixed neutral gain must preserve calibrated pixels, refusals and arrival identity."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
from test_phase4_hold_crop import image
import phase4_fixed_response_replay as study
from phase4_fixed_response_replay import direct,LENS,ROLES,sha,read


class FixedGain(unittest.TestCase):
    def test_all_levels_and_immutable_packets(self):
        rgb = np.arange(512*512*3,dtype=np.uint8).reshape(512,512,3)
        out = direct.mapped(rgb)
        for i in range(3):
            np.testing.assert_array_equal(out[...,i],LENS.lut[rgb[...,i],i])
        with self.assertRaises(ValueError):
            out.flags.writeable = True
        for j in (0,3,7,8,9):
            color = study.offline.color
            with self.assertRaises(ValueError):
                direct.Session(color.Response(color.SETTINGS[j],.30))
        with self.assertRaises(ValueError):
            direct.Session(color.Response(color.SETTINGS[6],.15))

    def test_exact_pair_contents_and_binding(self):
        session = direct.Session(LENS)
        reference = origin = None
        for i,tag in enumerate(ROLES):
            data = image(i)
            expected = study.visibility.packet((dict(stamp=i,sha256=direct.digest(data)),data[:2]),LENS,False)
            full = direct.mapped(data[0])
            np.testing.assert_array_equal(full[224:736,384:896],expected[0][0])

            def ask(focus,pair):
                self.assertEqual(focus,915.)
                for obs,ref in zip(pair,(expected if i<2 else reference,expected),strict=True):
                    for a,b in zip(obs,ref[0],strict=True):
                        self.assertFalse(a.flags.writeable)
                        self.assertEqual(a.tobytes(),b.tobytes())
                return dict(current=None if i<2 else {},facts={})

            value = session.measure(tag,dict(stamp=i),data,ask,915.,lambda *_:None)
            self.assertEqual(value['ids'][-1],expected[1])
            if i==1:
                reference,origin = expected,expected[1].copy()
                value['ids'][0].clear()
            if i>1:
                self.assertEqual(value['ids'][0],origin)

    def test_stop_after_duplicate_stale_missing_or_corrupt(self):
        def issue(session,i,data=None,stamp=None,worker=None):
            def ask(*args):
                return dict(current=None if i<2 else {},facts={})
            return session.measure(ROLES[i],dict(stamp=i if stamp is None else stamp),
                                   image(i) if data is None else data,worker or ask,915.,lambda *_:None)

        for fault in ('replay','stale','order','corrupt','empty','wrong_shape','no_pair'):
            session = direct.Session(LENS)
            issue(session,0)
            issue(session,1)
            with self.assertRaises(ValueError):
                if fault=='replay':
                    issue(session,2,image(0))
                elif fault=='stale':
                    issue(session,2,stamp=1.)
                elif fault=='order':
                    issue(session,3)
                elif fault=='corrupt':
                    session.origin[1]['digest'] = '0'*64
                    issue(session,2)
                elif fault=='empty':
                    rgb,z,valid = image(2)
                    mask = np.zeros_like(valid)
                    mask.flags.writeable = False
                    issue(session,2,(rgb,z,mask))
                elif fault=='wrong_shape':
                    rgb,z,valid = image(2)
                    issue(session,2,(rgb[:800],z,valid))
                else:
                    issue(session,2,worker=lambda *_:dict(current=None))
            with self.assertRaises(ValueError):
                issue(session,2)


class FixedGainArchive(unittest.TestCase):
    def test_provenance_and_reproduced_latencies(self):
        root = study.HOME/study.ID
        start,lock,scores,report = [read(root/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(start['response'],read(study.trial.SPEC)['response'])
        self.assertEqual(start['prior'],sha(study.PRIOR/'observer/summary.json'))
        self.assertEqual(start['motion'],sha(study.PRIOR/'lock.json'))
        self.assertEqual(lock['start'],sha(root/'start.json'))
        self.assertEqual(list(lock['files']),[n+'.json' for n in study.SLOTS])
        self.assertEqual(report['lock'],sha(root/'lock.json'))
        self.assertEqual(report['scores'],sha(root/'scores.json'))
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in study.base.summarize(scores).items():
            self.assertEqual(report[k],v,k)
        source = read(study.PRIOR/'observer/scores.json')
        for name,series in scores.items():
            self.assertEqual(list(series),list(ROLES))
            for tag,row in series.items():
                self.assertEqual(row['action'],source[name]['rows'][tag]['action'])
        self.assertFalse(report['authority'] or report['qualification'] or report['online'] or report['new_families'])


if __name__=='__main__':
    unittest.main()
