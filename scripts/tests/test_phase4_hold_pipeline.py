"""Concurrent HOLD processing must preserve the shutter, noise, guards and full wall clock."""
from pathlib import Path
import sys
from threading import Event,get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','learn','vision','tests')]
import run_phase4_hold_pipeline as live
from run_phase4_hold_pipeline import packet,offline,AUX,ROLES,read,sha
import phase4_hold_pipeline_audit as audit


class JoinedClock(unittest.TestCase):
    def test_synthetic_overlap_counts_real_time_only_once(self):
        t = dict(guarded=100,captured=300,scheduled=310,checked=410,joined=430,final=440,
                 entered=315,ready=335,end=420)
        row = dict(ns=t,elapsed_ms=440*1.e-6,acquisition_ms=410*1.e-6,live=dict(ms=85*1.e-6))
        profile = audit.clocks(row)
        self.assertAlmostEqual(profile['overlap']*1.e6,95.)
        self.assertAlmostEqual(sum(profile.values())-2*profile['overlap'],row['elapsed_ms'])
        for k,v in (('joined',400),('end',351),('guarded',0),('ready',True),('entered',295),('final',450)):
            with self.assertRaises(ValueError):
                audit.clocks(dict(row,ns=dict(t,**{k:v})))
        with self.assertRaises(ValueError):
            audit.clocks(dict(row,elapsed_ms=200.))

    def trial(self,drift=False):
        main = get_ident()
        begun,observed = Event(),Event()
        rgb = np.random.default_rng(14).integers(0,256,(960,1280,3),dtype=np.uint8).tobytes()
        z = np.full((960,1280),.155,dtype='<f4')
        z[::8] = .3
        raw = rgb,z.tobytes()
        def clock():
            self.assertEqual(get_ident(),main)
            return 2.
        def wide(sensor,stamp,tag):
            self.assertEqual(get_ident(),main)
            self.assertEqual((sensor,stamp,tag),(5,2.,'reference'))
            begun.set()
            return raw
        def position():
            self.assertEqual(get_ident(),main)
            if begun.is_set():
                self.assertTrue(observed.wait(5.))
            return np.ones(6) if drift and begun.is_set() else np.zeros(6)
        def ask(focal,pair):
            self.assertNotEqual(get_ident(),main)
            self.assertTrue(begun.is_set())
            observed.set()
            self.assertEqual(focal,offline.host.K[2])
            self.assertIs(pair[0],pair[1])
            return dict(facts={},measurement={},current=None)
        p = SimpleNamespace(q=position,grip=lambda:np.zeros(2),closed=lambda:True,closures=0,safe=lambda:True)
        receiver = SimpleNamespace(sequence=0,wide=wide,wide_stamp=2.,failed=False,wide_reply={})
        w = SimpleNamespace(sim=SimpleNamespace(getSimulationTime=clock),cam=5,receiver=receiver,view='ecm',
                            audit_plain=lambda:True,markers=False,far=.30,target_of=lambda _:[3,0,.08],
                            camera=lambda:(np.eye(3),np.zeros(3)))
        trial = SimpleNamespace(w=w,port=p,r={'plain':True},raw=[None]*128,aux={},
                                aux_rng=np.random.default_rng(517))
        return trial,ask,raw

    def test_real_normalization_matches_guarded_packet(self):
        trial,ask,raw = self.trial()
        with patch.object(live.visibility,'stage',return_value=None):
            live.capture(trial,ROLES[0],ask)
        row,arrays = trial.aux['reference']
        rng = np.random.default_rng(517)
        with patch.dict(packet.VIEWS,{AUX:(1280,960,70)}):
            expected = packet.packet(AUX,packet.sensor_arrays(AUX,*raw,rng))
        self.assertEqual(rng.bit_generator.state,trial.aux_rng.bit_generator.state)
        self.assertEqual(row['digest'],offline.optics.fingerprint(expected))
        for a,b in zip(arrays,expected,strict=True):
            np.testing.assert_array_equal(a,b)
            self.assertFalse(a.flags.writeable)
        self.assertGreater(audit.clocks(row)['overlap'],0.)
        self.assertNotIn(AUX,packet.VIEWS)

    def test_late_guard_failure_prevents_publication(self):
        trial,ask,_ = self.trial(True)
        with patch.object(live.visibility,'stage',return_value=None):
            with self.assertRaisesRegex(ValueError,'moved during HOLD'):
                live.capture(trial,ROLES[0],ask)
        self.assertFalse(trial.aux)
        self.assertNotIn(AUX,packet.VIEWS)


class PipelineHistory(unittest.TestCase):
    def test_full_joined_control_and_immutable_inputs(self):
        folder = live.HOME/live.ID
        batch = read(folder/'registration.json')
        files = read(folder/'lock.json')
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(cfg,batch['passive_hold'])
        self.assertEqual(cfg['seed_base'],batch['closed_stage']['seed_base'])
        self.assertEqual(cfg['equivalence'],sha(live.PROOF/'summary.json'))
        self.assertEqual(cfg['previous'],sha(live.PREVIOUS/'summary.json'))
        self.assertEqual(files['registration.json'],sha(folder/'registration.json'))
        for k,v in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        start = read(folder/'hold/start.json')
        self.assertEqual(sha(folder/'lock.json'),start['lock'])
        self.assertEqual(files['registration.json'],start['registration'])
        self.assertEqual(sha(folder/'hold/start.json'),read(folder/'hold/lock.json')['start'])
        motion,held,report = [read(folder/d/'summary.json') for d in ('audit','hold','transport')]
        moves,views,scores = [read(folder/d/'scores.json') for d in ('audit','hold','transport')]
        self.assertEqual(motion['lock'],start['lock'])
        self.assertEqual(motion['start'],start['registration'])
        self.assertEqual(held['motion_summary'],sha(folder/'audit/summary.json'))
        self.assertEqual(held['lock'],sha(folder/'hold/lock.json'))
        self.assertEqual(report['replay'],sha(folder/'hold/summary.json'))
        for summary,d in zip((motion,held,report),('audit','hold','transport')):
            self.assertEqual(summary['scores'],sha(folder/d/'scores.json'))
        for summary,grade in ((motion,offline.control.summarize(moves)),
                              (held,offline.summarize(live,views,motion)),
                              (report,audit.summarize(live,scores,held,motion))):
            for k,v in grade.items():
                self.assertEqual(summary[k],v,k)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertFalse(motion['closures'] or motion['cut_authority'] or motion['advance_authority'])
        for name,r in scores.items():
            self.assertEqual(list(r['rows']),list(views[name]['rows']))
            stop = None
            for tag,rec in r['rows'].items():
                self.assertIn(f'{name}/hold_{tag}.npz',files)
                expected = views[name]['rows'][tag]
                self.assertEqual(expected['acquisition_ms'],rec['acquisition_ms'])
                if rec['matched']:
                    self.assertEqual(expected['action'],rec['action'])
                self.assertEqual(rec['timely'],rec['ms']<=200.)
                self.assertGreaterEqual(rec['ms'],max(rec['acquisition_ms'],rec['reader_ms']))
                if tag!='reference' and not (expected['counted'] and rec['matched'] and rec['timely']):
                    stop = stop or tag
                self.assertEqual(rec['counted'],tag!='reference' and stop is None)
            self.assertEqual(stop,r['first_break'])


if __name__=='__main__':
    unittest.main()
