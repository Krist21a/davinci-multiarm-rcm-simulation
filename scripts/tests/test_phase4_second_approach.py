"""Fresh image binding, refusal preservation and independent wall-clock comparison."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_second_approach as exp
import phase4_second_approach_audit as grade
from run_phase4_second_approach import live,HOME,ID,sha,read


class SecondApproach(unittest.TestCase):
    def test_expiry(self):
        decision = dict(encoder_mm=.2,entrance_mm=.3,change_mm=.02)
        digest = 'a'*64
        shot = dict(stamp=11.,serial=10,sensor=7)
        row = dict(consumed=True,decision=decision,ms=208.,stamp=11.,steps=195,shutter=shot,digest=digest,
                   call=dict(result=dict(digest=digest,arrival=True)),q=[0.]*6,jaws=[.5,.5])
        args = (row,11.,195,10,7,row['q'],row['jaws'])
        self.assertFalse(exp.gate.valid(decision,row['ms']))
        self.assertTrue(live.functional(decision,row['ms']))
        self.assertFalse(live.functional(dict(decision,encoder_mm=.4001),1.))
        token = live.Permit(row)
        self.assertEqual(token.spend(*args)['digest'],digest)
        with self.assertRaises(ValueError):
            token.spend(*args)
        for i,bad in enumerate((dict(row,stamp=12.),12.,196,11,8,[1.]*6,[0.,0.])):
            token = live.Permit(row)
            with self.assertRaises(ValueError):
                token.spend(*args[:i],bad,*args[i+1:])
            with self.assertRaises(ValueError):
                token.spend(*args)

    def test_sealed_sources(self):
        folder = HOME/ID
        start,raw = read(folder/'registration.json'),read(folder/'lock.json')
        setup = HOME/(ID+'_install')/'check.json'
        self.assertEqual(sha(setup),'bf2c833c0d83c98260b1a86dd229899174e624a849f5f42fb4921e33c582f0d9')
        self.assertTrue(read(setup)['exited'])
        self.assertEqual(read(setup)['start'],sha(folder/'registration.json'))
        self.assertEqual(read(setup)['script'],raw['combined.lua'])
        self.assertEqual(sha256(live.script()).hexdigest(),raw['combined.lua'])
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(read(exp.SPEC)['seed_base'],4241028)
        for path,pin in start['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for name in ('outcomes','registration'):
            self.assertEqual(raw[name+'.json'],sha(folder/(name+'.json')))
        first,second = folder/'audit',folder/'continuation'
        for sub in (first,second):
            self.assertEqual(read(sub/'lock.json')['start'],sha(sub/'start.json'))
        extra = read(second/'start.json')
        self.assertEqual(extra['script'],sha(Path(grade.replay.__file__)))
        self.assertEqual(extra['legacy'],sha(first/'lock.json'))
        self.assertEqual(extra['physical'],sha(folder/'lock.json'))
        self.assertEqual(read(first/'start.json')['sources'],start['acquisition_sources'])
        self.assertEqual(read(first/'start.json')['lock'],extra['physical'])

    def test_all_stops_and_actual_support(self):
        folder = HOME/ID/'continuation'
        rows,report = [read(folder/(k+'.json')) for k in ('scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'2475ffd94eda274afe0fc8c9fc5364055786827c0e7f5e32430cf31a56c93060')
        self.assertEqual(report,dict(grade.summarize(rows),scores=sha(folder/'scores.json'),
            physical=sha(folder.parent/'lock.json'),lock=sha(folder/'lock.json'),scorer=sha(Path(grade.__file__))))
        self.assertEqual([report[k] for k in ('verified_bites','verified_reviews','confirmed','hold_verified',
                                             'support_steps','near_precise','second_bites')],[4,4,2,44,1028,2,0])
        self.assertEqual(report['visits']['timely_200_ms'],0)
        self.assertEqual(report['visits']['n'],8)
        self.assertEqual(report['extra']['timely_200_ms'],0)
        self.assertGreater(report['minimum_deepest_mm'],2.5)
        self.assertFalse(report['passed'] or report['qualification'] or report['authority'])
        self.assertEqual(list(report['stops']),exp.SLOTS[2:])
        for i,item in enumerate(rows.values()):
            self.assertEqual(list(item['hold']),list(live.ORDER if i<2 else live.source.STEPS))
            self.assertEqual(item['continuation']['confirmed'],i<2)
            self.assertEqual(item['repeat_mm']['parked']<=.05,i<2)
            self.assertEqual(item['closures'],1)
        for field,bad in (('retained',2),('deepest_mm',2.4999),('min_deep_nodes',1)):
            changed = deepcopy(rows)
            changed[exp.SLOTS[0]]['support']['psm1'][field] = bad
            with self.assertRaises(ValueError):
                grade.summarize(changed)
        rows[exp.SLOTS[0]]['hold']['arrival']['timely_200_ms'] = False
        with self.assertRaises(ValueError):
            grade.summarize(rows)


if __name__=='__main__':
    unittest.main()
