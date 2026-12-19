"""Passive third opening, same-instant optical evidence and independently scored refusals."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','tests','learn','build')]
import run_phase4_open_sync_v1 as run
import phase4_open_sync_audit as audit
import phase4_open_witness_screen as screen
from run_phase4_open_sync_v1 import HOME,ROOT,SLOTS,sha,read
from phase4_open_witness_screen import eye,OPEN,END


class SynchronizedOpening(unittest.TestCase):
    def test_photography_only(self):
        plan,base = read(run.SPEC),read(run.control.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(plan['controls'],[run.control.ID]*4)
        self.assertEqual(plan['comparison_ms'],200)
        self.assertEqual(plan['ticks'],list(audit.TICKS))
        self.assertEqual(plan['offsets'],list(audit.OFFSETS))
        self.assertFalse(plan['authority'] or plan['independent_trials'] or plan['qualification'])
        for k in ('calibration','scenarios','origin','radii','uncertainty'):
            self.assertEqual(plan[k],base[k])
        self.assertEqual(plan['physical'],sha(HOME/run.control.ID/'lock.json'))
        for name,h in plan['parents'].items():
            self.assertEqual(h,sha(HOME/name/'summary.json'))
        for name,h in zip(('recovery','dual'),plan['scores'],strict=True):
            self.assertEqual(h,sha(HOME/run.control.ID/name/'summary.json'))

    def test_fixed_control(self):
        p = HOME/run.ID
        d,r = p/'dual',p/'recovery'
        self.assertEqual(sha(d/'summary.json'),screen.PIN)
        self.assertEqual(sha(p/'lock.json'),'7a6b0aa659fc3824d1798a0da3b362d1f2cfe843ed934d889de4627e6183096f')
        self.assertEqual(sha(p/'registration.json'),read(p/'lock.json')['registration.json'])
        for q in (r,d,p/'chain',p/'audit',p/'continuation'):
            self.assertEqual(sha(q/'start.json'),read(q/'lock.json')['start'])
        spec = read(d/'start.json')
        for k,h in spec['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        self.assertEqual(spec['physical'],sha(p/'lock.json'))
        self.assertEqual(spec['chain'],sha(p/'chain/lock.json'))
        self.assertEqual(spec['recovery'],sha(r/'lock.json'))
        self.assertEqual(spec['config'],read(run.SPEC))
        with patch.object(run.bridge,'conditions',run.conditions):
            s = audit.dual.summarize_baseline(read(r/'scores.json'),read(p/'registration.json'))
        self.assertEqual(read(r/'summary.json'),dict(s,physical=spec['physical'],lock=spec['recovery'],
              scores=sha(r/'scores.json'),scorer=sha(Path(run.independent.__file__)),
              timing=sha(Path(run.independent.timing.__file__))))
        self.assertEqual((s['steps'],s['closures'],s['exact'],s['incorrect_requests']),(2015,8,8,0))
        slots = read(d/'scores.json')
        report = audit.summarize(slots)
        self.assertEqual(read(d/'summary.json'),dict(report,lock=sha(d/'lock.json'),
                         scores=sha(d/'scores.json'),recovery_pin=sha(r/'summary.json')))
        self.assertTrue(report['same_control'] and all(all(v['prefix']['flags'].values()) and
                        v['prefix']['additional_steps']==0 and v['lost']==10 for v in slots.values()))
        self.assertEqual([v['steps'] for v in slots.values()],[464,483,534,534])
        self.assertEqual((report['paired_images'],report['synchronized'],report['fresh_repeats'],
                          report['negative_motion_checks']),(166,36,24,144))
        self.assertEqual(report['open_all_bracket'],4)
        self.assertFalse(report['authority'] or report['qualification'] or report['verified'])
        for key,value in (('negatives',0),('images',slots[SLOTS[2]]['rows'][-1]['images'])):
            bad = deepcopy(slots)
            bad[SLOTS[2]]['rows'][-1]['sync'][1][key] = value
            with self.assertRaises(ValueError):
                audit.summarize(bad)

    def test_both_wide_observations_are_required(self):
        a = dict(authority=False,quiet=True,images=list(range(7)))
        b = dict(a,images=[0,1,2,3,4,7,8])
        c = dict(authority=False,usable=True,images=[0,5,7])
        self.assertTrue(eye.corroborated(a,b,c))
        self.assertFalse(eye.corroborated(dict(a,quiet=False),b,c))
        self.assertFalse(eye.corroborated(a,dict(b,quiet=False),c))
        self.assertFalse(eye.corroborated(a,b,dict(c,usable=False)))
        for invalid in (dict(b,images=[0,1,2,3,4,7,6]),dict(b,authority=True),
                        dict(b,images=[0,1,2,3,9,7,8])):
            with self.assertRaises(ValueError):
                eye.corroborated(a,invalid,c)

    def test_every_repeat_is_required(self):
        p = HOME/screen.ID
        self.assertEqual(sha(p/'summary.json'),'740eee1c18ffa4e450bc964e229ecfc93487444bd17a617af10c6dc2ab6a6ada')
        spec = read(p/'start.json')
        self.assertEqual(spec['parent'],screen.PIN)
        self.assertEqual(spec['previous'],sha(HOME/screen.previous.ID/'summary.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        for k,h in spec['inputs'].items():
            self.assertEqual(sha(ROOT/k),h,k)
        rows = read(p/'scores.json')
        report = screen.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(report,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertTrue(report['screen'])
        self.assertEqual([report[k]['physical'] for k in ('primary','repeats')],[2,4])
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        for seq in rows.values():
            for group in seq.values():
                self.assertTrue(all(x['points']==group[0]['points'] and x['columns']==group[0]['columns']
                                    for x in group))
            self.assertTrue(all(q['geometry']['mm']<=.40 for k in (OPEN,END) for q in seq[k]))
            self.assertTrue(all(x['displaced'][0]['row']==6 for x in seq[END]))
        slot = screen.SLOTS[0]
        altered = deepcopy(rows)
        altered[slot][END][2]['verified'] = False
        self.assertFalse(screen.summarize(altered)['screen'])
        altered = deepcopy(rows)
        altered[slot][OPEN][1]['stationary'] = False
        altered[slot][OPEN][1]['quiet'] = False
        self.assertFalse(screen.summarize(altered)['screen'])
        altered[slot][END].pop()
        with self.assertRaises(ValueError):
            screen.summarize(altered)


if __name__=='__main__':
    unittest.main()
