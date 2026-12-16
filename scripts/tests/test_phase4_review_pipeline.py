"""No concurrency on simulator calls, and no use of incomplete or vetoed optical pairs."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from threading import Event,get_ident
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_review_pipeline as live
from run_phase4_review_pipeline import pipeline,grade,bind,read,sha


class Pair(unittest.TestCase):
    def setUp(self):
        self.main = get_ident()
        self.start,self.finish,self.done = Event(),Event(),Event()
        self.events = []
        self.entry = dict(work=dict(post_mm=3.),cam_R=np.eye(3).tolist(),cam_t=[0.]*3)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.finish.set)
        self.gate = SimpleNamespace(phase='review',last=SimpleNamespace(closures=0))
        self.pipe = SimpleNamespace(request=self.commit)
        self.narrow = SimpleNamespace(read=self.detail)
        self.enterContext(patch.object(pipeline,'wide_read',self.wide))
        self.enterContext(patch.object(bind.host,'Veto',lambda *a:self.gate))

    def commit(self,packet):
        self.assertEqual(get_ident(),self.main)
        self.assertTrue(self.done.is_set())
        self.events.append('commit' if packet['commit'] else 'discard')
        return dict(committed=packet['commit'])

    def wide(self,pipe,images,token,ref,pose):
        self.assertNotEqual(get_ident(),self.main)
        self.assertEqual(token,(0,4) if ref else (1,13))
        self.assertTrue(all(not a.flags.writeable for a in images))
        begin = perf_counter_ns()
        self.start.set()
        self.assertTrue(self.finish.wait(5))
        self.done.set()
        return {},'w',begin,perf_counter_ns()

    def expose(self,kind):
        self.assertEqual(get_ident(),self.main)
        self.events.append(kind)
        if kind=='narrow':
            self.assertTrue(self.start.wait(5))
            self.assertFalse(self.done.is_set())
            self.finish.set()
        arrays = [np.ones(2) for _ in range(3)]
        for a in arrays:
            a.flags.writeable = False
        return arrays,dict(parts_ns=[1,2,3000,4000],acquisition_ms=.007003,digest=kind)

    def detail(self,images):
        self.assertEqual(get_ident(),self.main)
        self.events.append('decode')
        return {}

    def guard(self):
        self.assertEqual(get_ident(),self.main)
        if 'decode' in self.events:
            self.assertTrue(self.done.is_set())
        self.events.append('guard')

    def initial(self,guard=None):
        pipeline.first_pair(self.pool,self.pipe,self.narrow,{},None,self.entry,self.expose,guard or self.guard)

    def test_overlap_before_sole_commit(self):
        def reconcile(veto,entry):
            self.assertTrue(self.done.is_set())
            self.events.append('judge')
            veto.phase = 'advance'
            return SimpleNamespace(status='UNCUT')
        with patch.object(bind,'checked',reconcile):
            self.initial()
        self.assertEqual(self.events,['wide','guard','narrow','decode','guard','judge','commit','guard'])
        self.assertTrue(self.entry['accepted'] and self.entry['committed'])
        self.assertEqual(self.gate.phase,'advance')
        times = self.entry['pipeline_ns']
        self.assertGreater(times['wide_end'],times['narrow_start'])
        self.assertAlmostEqual(self.entry['processing_ms'],self.entry['wide']['ready_to_reply_ms']+
                               self.entry['narrow']['ready_ms'])
        self.assertGreaterEqual(self.entry['processing_ms'],.014)

    def test_intervening_guard_failure_drains_then_discards(self):
        def refusal():
            self.assertTrue(self.start.wait(5))
            self.finish.set()
            raise bind.fsm.Stop('changed station')
        self.initial(refusal)
        self.assertEqual(self.events,['wide','discard'])
        self.assertEqual(self.gate.phase,'stopped')
        self.assertFalse(self.entry['accepted'] or self.entry['committed'])

    def test_failed_reconciliation_discards_once(self):
        with patch.object(bind,'checked',side_effect=bind.fsm.Stop('late')):
            self.initial()
        self.assertEqual(self.events,['wide','guard','narrow','decode','guard','discard'])
        self.assertFalse(self.entry['accepted'] or self.entry['committed'])
        self.assertEqual(self.gate.phase,'stopped')

    def test_no_rescue_after_post_bite_veto(self):
        with patch.object(pipeline.review,'reconcile',side_effect=bind.fsm.Stop('missing wide')) as verify:
            for _ in range(2):
                pipeline.second_pair(self.pool,self.pipe,self.narrow,self.gate,self.entry,self.expose,
                                     self.guard,lambda:self.entry['work'])
        self.assertEqual(verify.call_count,1)
        self.assertEqual(self.events,['wide','guard','narrow','decode','guard'])
        self.assertFalse(self.entry['accepted'])
        self.assertEqual(self.gate.phase,'stopped')

    def test_mutable_or_failed_input_no_commit(self):
        def invalid(_):
            return [np.ones(2) for _ in range(3)],{}
        pipeline.first_pair(self.pool,self.pipe,self.narrow,{},None,self.entry,invalid,self.guard)
        self.assertEqual(self.events,[])
        self.assertEqual(self.gate.phase,'stopped')

    def test_clock_arithmetic(self):
        self.assertEqual(grade.overlap(20,90,10,40),20)
        self.assertEqual(grade.overlap(20,30,40,50),0)
        self.assertEqual(grade.overlap(20,30,0,40),10)
        self.assertEqual(grade.overlap(20,30,30,40),0)
        stats = grade.statistics({'slot':dict(binding=None,second=None)},dict(ms=dict(wall=dict(median=100.))))
        self.assertEqual(stats['visits'],0)
        self.assertIsNone(stats['median_change_ms'])


class RecordedPipeline(unittest.TestCase):
    def test_sealed_comparison(self):
        path = live.HOME/live.ID
        batch = read(path/'registration.json')
        lock = read(path/'lock.json')
        audit = path/'audit'
        plan = read(audit/'start.json')
        report = read(audit/'summary.json')
        data = read(audit/'scores.json')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(batch['binding'],read(live.SPEC))
        self.assertEqual(batch['binding'],plan['protocol'])
        self.assertEqual(batch['acquisition_sources'],plan['sources'])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(sha(path/'registration.json'),lock['registration.json'])
        self.assertEqual(sha(path/'outcomes.json'),lock['outcomes.json'])
        self.assertEqual(sha(path/'lock.json'),'4c42ee21870ebf848d4390568fba2a1ccb8ae350e008d639e617e18409e406a3')
        self.assertEqual(report['physical'],sha(path/'lock.json'))
        self.assertEqual(plan['lock'],report['physical'])
        self.assertEqual(sha(audit/'lock.json'),'c15b0fdbdd5291160cba17c967b5f11cedb28cd5902fca6ea21d94859a97ec93')
        self.assertEqual(report['lock'],sha(audit/'lock.json'))
        self.assertEqual(sha(audit/'start.json'),read(audit/'lock.json')['start'])
        self.assertEqual(sha(audit/'scores.json'),report['scores'])
        for k,v in grade.surface.summarize(data).items():
            self.assertEqual(report[k],v,k)
        totals = grade.statistics(data,read(live.CLOCKS/'summary.json'))
        self.assertEqual(totals,report['pipeline'])
        self.assertEqual(totals['visits'],7)
        self.assertEqual(totals['matched'],7)
        self.assertIsNone(totals['median_change_ms'])
        self.assertFalse(report['passed'] or report['review_passed'] or report['cut_authority'])
        for row in data.values():
            for _,k in grade.ROLES:
                if row[k]:
                    profile = row[k]['timing']
                    self.assertAlmostEqual(sum(profile['main_ms'].values()),row[k]['elapsed_ms'])
                    overlap = profile['overlap_ms']
                    self.assertAlmostEqual(overlap['total'],sum(v for n,v in overlap.items() if n!='total'))
                    self.assertLessEqual(overlap['total'],profile['wide_ms']+1.e-6)

    def test_clock_binding_and_tamper(self):
        events = []
        def add(name,n):
            left = events[-1][-1] if events else 0
            events.append([name,left,left+n])
        def guard():
            for name in ('camera','arms','audit_plain','sample'):
                add(name,20)
        guard()
        add('command',10)
        guard()
        for _ in range(2):
            add('expose',40)
            guard()
        add('command',10)
        guard()
        packet = dict(accepted=False,elapsed_ms=.01,visit_ns=events,guards=[dict(sample=dict(ns=10))]*5,
                      pipeline_ns=dict(wide_start=10,wide_end=120,narrow_start=90,narrow_ready=130,
                                       narrow_end=155,joined=160),
                      frames={k:dict(parts_ns=[10]*4) for k in ('wide','narrow')},
                      wide=dict(ready_to_reply_ms=.000140),narrow=dict(ready_ms=.000045))
        measured = grade.timing(packet,'pair')
        self.assertAlmostEqual(measured['overlap_ms']['detail_capture'],.000030)
        for field,bad in (('wide_end',161),('narrow_start',101),('narrow_ready',159),('wide_end',115)):
            example = deepcopy(packet)
            example['pipeline_ns'][field] = bad
            with self.assertRaises(ValueError):
                grade.timing(example,'pair')
        example = deepcopy(packet)
        example['visit_ns'].pop(0)
        with self.assertRaises(ValueError):
            grade.timing(example,'pair')


if __name__=='__main__':
    unittest.main()
