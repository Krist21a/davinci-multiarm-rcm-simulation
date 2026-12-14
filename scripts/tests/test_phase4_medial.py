"""Independent surface and full lateral-load measurements."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_medial_pilot as m
import phase4_medial_study as development
import phase4_medial_qualification as qualification
from phase4_plain_read import Datum

surface = m.sensor.surface


class Medial(unittest.TestCase):
    def test_qualification_refusal_and_stop(self):
        home = qualification.HOME
        summary = m.read(home/'summary.json')
        self.assertEqual(m.sha(home/'summary.json'),'02ac06c4f86701a3aa60ff9b7738da87e6b555124594bf42e3953d927c292942')
        self.assertEqual(summary['status'],'FAIL')
        self.assertTrue(summary['physical_coverage'] and not summary['passed'])
        self.assertFalse(summary['qualification'] or summary['online'])
        self.assertEqual(summary['schedule'],m.sha(qualification.PLAN))
        self.assertEqual(summary['scoring'],m.sha(home/'audit.json'))
        self.assertEqual(summary['predictions'],m.sha(home/'lock.json'))
        self.assertEqual(summary['model'],m.sha(qualification.MODEL))
        self.assertEqual(summary['acquisition'],m.sha(home/'finish.json'))
        self.assertEqual(m.read(home/'finish.json')['start'],m.sha(home/'start.json'))
        self.assertEqual(len(summary['cases']),1600)
        self.assertEqual(summary['mechanical']['support_steps'],1075200)
        self.assertEqual(summary['mechanical']['pairs'],400)
        self.assertEqual(summary['bands'],[m.previous.scoring.band_result(summary['cases'],j)
                                          for j in range(4)])
        self.assertEqual([r['misses'] for r in summary['bands']],[0,1,0,0])
        self.assertEqual([r['passed'] for r in summary['bands']],[True,False,True,True])
        self.assertEqual([r['all']['confusion']['FULL']['target'] for r in summary['bands']],[98,100,99,98])
        self.assertFalse(any(r['candidate'] for r in summary['cases'] if r['actual']=='PARTIAL'))
        self.assertEqual(m.sha(home/'refusals.json'),'03b8e437874d0c4bebb95378a8982529548e8c6f78a432fa759af9aada467b96')
        report = m.read(home/'refusals.json')
        self.assertEqual(report['summary'],m.sha(home/'summary.json'))
        self.assertEqual(report['source'],m.sha(ROOT/'scripts/analysis/phase4_medial_refusals.py'))
        self.assertAlmostEqual(report['one_miss_in_300_upper_95_if_iid'],.01571455489158)
        miss, = [r for r in report['cases'] if r['actual']=='PARTIAL']
        self.assertEqual(miss['structural']['farthest_partial_row_end'],9)
        self.assertEqual(miss['structural']['prefix_rows'],8)
        self.assertAlmostEqual(miss['difference_mm'],.4870819853434)

    def test_qualification_is_disjoint(self):
        reg = m.read(qualification.PLAN)
        self.assertEqual(m.sha(qualification.PLAN),'f252e13356bbf0e230f140daedce9c335ca9056dc3df41106958d62468775fa0')
        for name,h in reg['sources'].items():
            self.assertEqual(h,m.sha(ROOT/name),name)
        groups = m.read(development.PLAN)['groups']
        rows = qualification.design(m.read(qualification.SPEC),groups)
        self.assertEqual(reg['groups'],dict(qualification=rows))
        self.assertEqual(len(rows),300)
        self.assertEqual(sum(len(row['jobs'])==8 for row in rows),100)
        for band in m.BANDS:
            offsets = [t['offset_mm'] for r in rows for t in r['jobs'].values() if t['band']==band]
            self.assertEqual(sorted(offsets),[.36]*100+[.50]*300)

    def test_development_evidence(self):
        models = []
        for stage,pin,total in zip(development.PARTS,[
                '669bf21d788b26e06aa650d139c015c22f0649c803ec81115f5e830bb78b46a7',
                'a91a15a3ce898aa4816ab220e30034526ec44a3eeae38f0e084e4c3314fce92c',
                '120b71114d1de63cfe1a67603dfec8f0b029e645c06cc3b08401864b6f517131'],[48,16,32],strict=True):
            def doc(kind):
                return development.HOME/(stage+'-'+kind+'.json')
            self.assertEqual(m.sha(doc('summary')),pin)
            report = m.read(doc('summary'))
            self.assertTrue(report['passed'] and report['physical_coverage'] and not report['qualification'])
            self.assertEqual(report['predictions'],m.sha(doc('lock')))
            self.assertEqual(report['scoring'],m.sha(doc('audit')))
            self.assertEqual(report['acquisition'],m.sha(doc('finish')))
            self.assertEqual(m.read(doc('finish'))['start'],m.sha(doc('start')))
            self.assertEqual(report['counts'],dict(PARTIAL=[total]*4,FULL=[total]*4))
            self.assertEqual(report['model'],models[-1] if models else None)
            self.assertEqual(report['mechanical']['pairs'],4*total)
            models.append(pin)
        self.assertEqual(report['selection'],m.read(development.HOME/'calibration-summary.json')['selection'])
        self.assertEqual([r['all']['confusion']['FULL']['target'] for r in report['bands']],[31,30,31,32])
        self.assertTrue(all(c['head']=='partial' and not c['candidate']
                            for c in report['cases'] if c['actual']=='PARTIAL'))

    def test_live_pilot_and_development_roster(self):
        self.assertEqual(m.sha(m.HOME/'summary.json'),'2bd3bfab193613f997307c2ba988043cd5557dab48dec433d7d2cc3f4c50ea9b')
        pilot = m.read(m.HOME/'summary.json')
        self.assertEqual(pilot['scoring'],m.sha(m.HOME/'audit.json'))
        self.assertEqual(pilot['predictions'],m.sha(m.HOME/'lock.json'))
        self.assertTrue(pilot['passed'] and pilot['all_bound'] and not pilot['qualification'])
        self.assertEqual(pilot['mechanical']['support_steps'],21504)
        self.assertEqual(pilot['mechanical']['pairs'],16)
        self.assertEqual(pilot['mechanical']['wall_correct'],160)
        self.assertLess(max(pilot['group_bytes']),136*1024**2)
        self.assertEqual(m.sha(development.PLAN),'0793041aeab885a9fc6916b06ea41aede328e95577b69588c89c9aa73689ccbe')
        reg = m.read(development.PLAN)
        for name,h in reg['sources'].items():
            self.assertEqual(h,m.sha(ROOT/name),name)
        groups = development.design(m.read(development.SPEC))
        self.assertEqual(groups,reg['groups'])
        self.assertEqual([len(g) for g in groups.values()],[48,16,32])
        cases = [r for group in groups.values() for r in group]
        self.assertFalse(m.validate(cases,4201000,768)&development.pilot_points())

    def test_reference_and_coverage(self):
        self.assertEqual(m.sha(m.PLAN),'cfe5cdd1ec323a491166bf5bf0c5e697b9e407558b8cffddbb5019cf2c0486ec')
        reg = m.read(m.PLAN)
        self.assertEqual(m.read(m.SPEC),reg['protocol'])
        for name,h in reg['sources'].items():
            self.assertEqual(h,m.sha(ROOT/name),name)
        rows = reg['groups']['pilot']
        self.assertEqual(len(m.validate(rows,4200000,32)),4)
        self.assertEqual({tuple(r['jobs']['probe_0_0']['along_um'].values()) for r in rows},
                         {(x,y) for x in (-12,12) for y in (-12,12)})

    def test_guard_rejects_old_loading_and_drift(self):
        job = m.read(m.PLAN)['groups']['pilot'][0]['jobs']['probe_0_0']
        u,v = np.eye(3)[:2]
        tcp = np.zeros((672,2,3,4))
        for i,(arm,sign) in enumerate(m.audit.audit.score.cut.SIDES.items()):
            d = -(job['actual_um'][arm]-50)*sign*u+job['along_um'][arm]*v
            tcp[:,i,:,3] = np.minimum(3,np.arange(672)//2)[:,None]*1e-6*d/3.
        def valid(t):
            return all(r['passed'] for r in m.measured(t,u,v,job).values())
        self.assertTrue(valid(tcp))
        for k in [3,5,7,10,671]:
            bad = tcp.copy()
            bad[k,0,2,3] = .00000201
            self.assertFalse(valid(bad))
        tcp[:,:,1,3] *= .5
        self.assertFalse(valid(tcp))

    def test_bank_with_missing_interior_or_lip_is_not_a_measurement(self):
        axis = Datum(1147,1124,.504,54.,.133)
        u,d = np.meshgrid(np.arange(-22,-6),np.arange(360,-1,-1))
        ends = np.full(16,85)
        rng = np.random.default_rng(3912)
        z = .133-.000051*d+rng.normal(0,.0005,d.shape)
        good = np.ones_like(z,bool)
        observation = surface.bank(axis,u,d,ends,good,z)
        self.assertGreater(observation['length_mm'],4.)
        for missing in [(d>=80), (d>=32)&(d<=47), u<-12]:
            with self.assertRaises(surface.Unreadable):
                surface.bank(axis,u,d,ends,~missing,z)
        with self.assertRaises(surface.Unreadable):
            surface.bank(axis,u,d,ends,good,np.full_like(z,.133))


if __name__=='__main__':
    unittest.main()
