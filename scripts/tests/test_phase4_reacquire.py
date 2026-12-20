"""Reproduce the readout and the two-bite audit from small sealed records without images."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_reacquire_physics as audit
from phase4_reacquire_audit import trial,task,source,read,sha,HOME,ROOT,SLOTS,BEFORE,TICKS,eye,bridge

BASE = HOME/trial.ID
REPORT = BASE/'audit'
PIN = 'fe01c62a3eab5129d188a2645c1d25a71d9477d8d2aa61a9aae39141b677c005'


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


class ReacquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = read(BASE/'registration.json')
        cls.cfg = read(REPORT/'start.json')
        cls.rows = read(REPORT/'scores.json')
        cls.summary = read(REPORT/'summary.json')

    def test_provenance(self):
        self.assertEqual(sha(REPORT/'summary.json'),PIN)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(self.cfg['spec'],trial.PIN)
        self.assertEqual(sha(BASE/'lock.json'),self.cfg['physical'])
        self.assertEqual(sha(HOME/BEFORE.ID/'lock.json'),self.cfg['parent'])
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(sha(BASE/name),read(BASE/'lock.json')[name])
        previous = read(HOME/BEFORE.ID/'registration.json')['acquisition_sources']
        files = self.batch['acquisition_sources']
        self.assertTrue(previous.items()<=files.items())
        for f,h in {**{k:v for k,v in files.items() if k not in previous},**self.cfg['inputs']}.items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(read(REPORT/'lock.json'),dict(start=sha(REPORT/'start.json'),
            predictions=digest({n:r['observation'] for n,r in self.rows.items()})))
        self.assertEqual(self.summary,dict(audit.summarize(self.rows,self.cfg),lock=sha(REPORT/'lock.json'),
                         scores=sha(REPORT/'scores.json'),scorer=sha(Path(audit.__file__))))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_bounded_path_and_fixed_timing(self):
        for n in SLOTS:
            data = self.batch['binding']['reacquire'][n]
            self.assertEqual(data['images'],self.rows[n]['observation']['paired'][:7])
            p = data['plan']
            path = task.steps(p)
            self.assertEqual([i for i,delta in path],[*range(415,463,2),*range(464,482,2)])
            self.assertTrue(all(0.<q<=.00005 for i,delta in path for q in delta))
            old = source.sequence(p,task.MODE,'nominal')
            for (i,delta),(tick,x,y) in zip(path,old,strict=True):
                self.assertEqual(tick,i)
                np.testing.assert_allclose(delta,np.array([x,y])*.001,rtol=0.,atol=1.e-16)
            for bad in (dict(p,authority=True),dict(p,mm=[1.6,1.]),dict(p,mm=[1.,.5]),
                        dict(p,mm=[1.,np.nan]),dict(p,moves={'independent':[.7,.7]})):
                with self.assertRaises(ValueError):
                    task.steps(bad)

    def propose(self,pair):
        return eye.propose([x['observation'] for x in pair['shots']],[x['record'] for x in pair['shots']],
            pair['anchor'],self.batch['station'],*bridge.first.reach.constants()[:2],
            self.batch['binding']['settings'])

    def test_optical_reconstruction_without_material(self):
        for row in self.rows.values():
            images = row['observation']
            for pair in (images['control'],*images['observed']):
                self.assertEqual(self.propose(pair),pair['geometry'])
                self.assertFalse(pair['geometry']['authority'])

    def test_negative_controls(self):
        x = self.rows[SLOTS[0]]['observation']['control']
        for field in ('digest','steps'):
            y = deepcopy(x)
            y['shots'][1]['record'][field] = y['shots'][0]['record'][field]
            with self.assertRaises(ValueError):
                audit.validate(y,(354,355))
        y = deepcopy(x)
        y['shots'][0]['hold']['transverse']['action'] = 'missing'
        with self.assertRaises(ValueError):
            audit.validate(y,(354,355))
        for bad in ('anchor','jaw','clock'):
            y = deepcopy(x)
            if bad=='anchor':
                y['anchor']['consumed'] = False
            elif bad=='jaw':
                y['shots'][1]['record']['jaws'] = [1.,1.]
            else:
                y['shots'][1]['record']['steps'] += 1
            result = self.propose(y)
            self.assertIsNone(result['approach'])
            self.assertFalse(result['plans'] or result['authority'])
        y = deepcopy(x)
        y['shots'][1] = y['shots'][0]
        with self.assertRaises(ValueError):
            self.propose(y)
        with self.assertRaises(ValueError):
            audit.validate(x,TICKS[:2])

    def test_exclusions_stay_in_denominator(self):
        rows = deepcopy(self.rows)
        rows[SLOTS[0]]['verified'] = False
        s = audit.summarize(rows,self.cfg)
        self.assertEqual((s['attempts'],s['verified'],s['images']),(4,3,18))
        del rows[SLOTS[0]]
        with self.assertRaises(ValueError):
            audit.summarize(rows,self.cfg)

    def test_actual_readback_guard(self):
        p = self.batch['binding']['reacquire'][SLOTS[0]]['plan']
        tcp = np.tile(np.eye(3,4),(516,2,1,1))
        tcp[:,1,0,3] = .018
        u,travel = np.array([1.,0.,0.]),(0.,0.)
        events = []
        for tick,pair in task.steps(p):
            travel = tuple(x+y for x,y in zip(travel,pair,strict=True))
            tcp[tick:,:,:,3] = task.paired.positions(tcp[414],u,travel)
            proof = task.readback(tcp[414],u,travel,tcp[tick])
            for j,a in enumerate(audit.ARMS):
                events.append(dict(kind=a,closures=2,closed=True,accepted=True,readback=True,start=tick,end=tick+2,
                    step_m=pair[j],q=[0.]*6,net_mm=proof['displacement_mm'][j],residual_mm=proof['distance_mm'][j]))
        rec = dict(playback=dict(initial=tcp[414].tolist(),events=events,terminal=proof))
        self.assertLess(audit.responses(rec,p,tcp,u),1.e-9)
        for t in (415,463,481,500,515):
            altered = tcp.copy()
            altered[t,0,0,3] += .000011
            with self.assertRaises(ValueError):
                audit.responses(rec,p,altered,u)
        events[31]['accepted'] = False
        with self.assertRaises(ValueError):
            audit.responses(rec,p,tcp,u)

    def test_acquisition_results(self):
        s = self.summary
        self.assertEqual([s[k] for k in ('attempts','verified','steps','cuts','trips','images')],
                         [4,4,2064,8,252,24])
        self.assertEqual([s[k] for k in ('support','three_spans','false_normal','false_veto')],[12,18,6,12])
        self.assertEqual(s['first_proposals'],dict.fromkeys(eye.MODES,3))
        self.assertEqual(s['first_support'],1)
        self.assertEqual(s['continued_support'],1)
        self.assertFalse(self.rows[SLOTS[2]]['observation']['observed'][0]['geometry']['plans'])
        for i,r in enumerate(self.rows.values()):
            first = r['observation']['observed'][0]
            self.assertEqual(first['normal'],i==3)
            self.assertEqual(r['spans']['483']['full']['action']=='in_band',i!=3)
            if i==2:
                continue
            self.assertLess(first['geometry']['disagreement']['endpoint_spread_mm'],.05)


if __name__=='__main__':
    unittest.main()
