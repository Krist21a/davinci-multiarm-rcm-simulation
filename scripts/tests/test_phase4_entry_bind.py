"""Artificial interlock controls independent of the four development records."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_entry_bind as exp
from run_phase4_entry_bind import bind,host,audit
from test_phase4_review_veto import example,MODELS,CFG


def records():
    rows = {}
    for i,(tag,stamp,steps) in enumerate(zip(('reference','stage','arrival'),(1.,1.05,1.8),(128,129,144))):
        key = str(i+4)*64
        obs = dict(length_mm=11.2-.05*i,bound=True,digest=key,jaw='closed',observed=True,samples=31)
        rows[tag] = dict(call=dict(result=obs,late=False,ms=35.),ms=120.,consumed=True,stamp=stamp,
                         shutter=dict(stamp=stamp,serial=i+1,sensor=7),digest=key,steps=steps,
                         jaws=[0.,0.],q=[.1]*6)
    rows['stage']['decision'] = dict(goal_q=[.1]*6)
    rows['arrival']['decision'] = dict(visual_gap_mm=.1,encoder_gap_mm=.18)
    return rows


def pair():
    original = example(0)
    pose = list(host.fsm.REVIEW)
    row = dict(original['row'],epoch=0,tick=4,ecm=pose,R=[[1,0,0],[0,1,0],[0,0,1]],t=[0.,0.,0.],focal=host.K[2])
    return dict(wide=row,narrow=original['call'],work=bind.credential(records()),token=[0,4],
                cam_R=row['R'],cam_t=row['t'],stamp=1.8,sensor=7,pose=pose,processing_ms=180.,
                acquisition_ms=[81.,120.],wide_hash=original['wide_hash'],narrow_hash=original['narrow_hash'])


class EntryBinding(unittest.TestCase):
    def test_current_exposure_only(self):
        a = records()
        work = bind.credential(a)
        self.assertAlmostEqual(work['mm'],13.*.1/11.2)
        for key,value in [('stamp',1.79),('consumed',False),('q',[0.]*6),('ms',200.001),('jaws',[0.,.1]),
                          ('steps',145),('digest',a['reference']['digest'])]:
            bad = deepcopy(a)
            bad['arrival'][key] = value
            with self.assertRaises(bind.fsm.Stop):
                bind.credential(bad)

    def test_optics_and_negative_controls(self):
        entry = pair()
        self.assertEqual(audit.controls(entry,MODELS,CFG),(True,6))
        for key,value in [('pose',[1.,4.5,.088]),('stamp',2.),('token',[0,3]),('sensor',8),
                          ('acquisition_ms',[0.,200.001]),('processing_ms',179.)]:
            with self.assertRaises(bind.fsm.Stop):
                bind.checked(host.Veto(MODELS,CFG),dict(entry,**{key:value}))

    def test_lens_order_and_source(self):
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        lua = exp.script()
        self.assertTrue(lua.startswith(exp.build.WORK.read_bytes()))
        self.assertIn(b'local required = {3,3}',lua)
        self.assertIn(b'stamp==last and stamp==sim.getSimulationTime()',lua)
        self.assertIn(b'seq==2 and detail or wide',lua)
        reader = exp.Reader(None,None)
        reader.stamp,reader.sequence,reader.sensor = 1.8,3,7
        with self.assertRaises(ValueError):
            reader.auxiliary(7,1.8,'arrival',1,'narrow')
        self.assertTrue(reader.failed)
        with self.assertRaises(ValueError):
            reader.auxiliary(7,1.8,'arrival',1,'wide')


class ClosedEntranceEvidence(unittest.TestCase):
    def setUp(self):
        self.home = exp.HOME/exp.ID
        self.report = self.home/'audit'
        self.summary = exp.read(self.report/'summary.json')
        self.scores = exp.read(self.report/'scores.json')

    def test_bound_plan_and_locked_inputs(self):
        reg = exp.read(self.home/'registration.json')
        plan = exp.read(self.report/'start.json')
        self.assertEqual(reg['binding'],exp.read(exp.SPEC))
        self.assertEqual(plan['protocol'],reg['binding'])
        self.assertEqual(plan['registration'],exp.sha(self.home/'registration.json'))
        self.assertEqual(plan['sources'],reg['acquisition_sources'])
        self.assertEqual(plan['lock'],self.summary['physical'])
        self.assertEqual(plan['lock'],exp.sha(self.home/'lock.json'))
        self.assertEqual(self.summary['scores'],exp.sha(self.report/'scores.json'))
        self.assertEqual(self.summary['lock'],exp.sha(self.report/'lock.json'))
        self.assertEqual(exp.read(self.report/'lock.json')['start'],exp.sha(self.report/'start.json'))
        for key,pin in plan['sources'].items():
            self.assertEqual(exp.sha(ROOT/key),pin,key)

    def test_count_every_first_shot_and_stop(self):
        self.assertEqual(list(self.scores),exp.SLOTS)
        self.assertEqual(self.summary['motion'],audit.closed.summarize(self.scores))
        pairs = [s['binding'] for s in self.scores.values() if s['binding']]
        self.assertEqual(len(pairs),self.summary['pairs'])
        for source,key in [('accepted','accepted'),('negatives','negatives'),('matched','replayed')]:
            self.assertEqual(self.summary[key],sum(p[source] for p in pairs))
        self.assertEqual(self.summary['excursion_timely'],sum(p['elapsed_ms']<=200. for p in pairs))
        for result in self.scores.values():
            self.assertFalse(result['closures'])
            ref = result['binding']
            if ref and ref['accepted']:
                self.assertEqual((ref['wide'],ref['narrow']),('UNCUT','UNCUT'))
                self.assertLessEqual(max(*ref['acquisition_ms'],ref['processing_ms']),200.)
                self.assertEqual(ref['negatives'],6)
            elif ref:
                self.assertFalse(result['returned'] or result['confirmed'])
                self.assertEqual(result['support']['steps'],144)
                self.assertEqual(list(result['observations']),list(audit.closed.ORDER[:3]))
                self.assertTrue(ref['refusal'])
        self.assertFalse(self.summary['cut_authority'] or self.summary['qualification'])

    def test_original_wide_disagreement(self):
        report = self.report/'witness'
        self.assertEqual(exp.read(report/'lock.json'),
                         dict(start=exp.sha(report/'start.json'),evidence=exp.sha(report/'evidence.json')))
        plan = exp.read(report/'start.json')
        self.assertEqual(plan['summary'],exp.sha(self.report/'summary.json'))
        for key,pin in plan['sources'].items():
            self.assertEqual(exp.sha(ROOT/key),pin,key)
        records = exp.read(report/'evidence.json')
        self.assertEqual(list(records),exp.SLOTS)
        for k,item in records.items():
            result = self.scores[k]['binding']
            for key in ('accepted','wide','reason'):
                self.assertEqual(item[key],result[key])
            for point in item['witness'].get('bad',[]):
                self.assertAlmostEqual(point['window_mm'][1][1],1000.*point['depth'],delta=.00051)


if __name__=='__main__':
    unittest.main()
