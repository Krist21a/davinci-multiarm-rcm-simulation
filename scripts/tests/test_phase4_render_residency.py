"""Test every status and sensor mapping in the fixed optical render comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_render_residency as study
from run_phase4_render_residency import HOME,ID,SLOTS,ROLES,MODES,read,sha


class Residency(unittest.TestCase):
    def test_sequences(self):
        orders = [study.ordering(k,t) for k in SLOTS for t in ROLES]
        self.assertEqual(len(set(orders)),6)
        self.assertEqual(len(orders),32)
        for order in orders:
            self.assertEqual(set(order),set(MODES))
            self.assertIn(orders.count(order),(5,6))
        with self.assertRaises(ValueError):
            study.ordering('absent',ROLES[0])

    def test_photometric_failure_is_not_a_timing_success(self):
        rows = {}
        for k in SLOTS:
            records = []
            for tag in ROLES:
                order = study.ordering(k,tag)
                for role in study.VIEWS:
                    ms = {mode:dict(total=time,render=time-2.,read=1.)
                          for mode,time in zip(MODES,(11.,7.,5.),strict=True)}
                    records.append(dict(tag=tag,role=role,first=order.index('resident')<order.index('switch'),
                                        ms=ms,changed=dict(resident=[0,0],warm=[0,0])))
            rows[k] = dict(physical=dict(passed=True),samples=records)
        self.assertTrue(study.summary(rows)['passed'])
        for mode in ('resident','warm'):
            for channel in (0,1):
                changed = deepcopy(rows)
                changed[k]['samples'][0]['changed'][mode][channel] = 1
                self.assertFalse(study.summary(changed)['passed'])
        changed = deepcopy(rows)
        changed[k]['physical']['passed'] = False
        self.assertFalse(study.summary(changed)['passed'])
        changed = deepcopy(rows)
        changed[k]['samples'][2]['ms']['resident']['total'] = 100.
        self.assertFalse(study.summary(changed)['passed'])
        changed[k]['samples'].pop()
        with self.assertRaises(ValueError):
            study.summary(changed)

    def test_station_readback(self):
        tag,slot = ROLES[0],SLOTS[0]
        pose = dict(cam_R=np.eye(3).tolist(),cam_t=[0.,0.,0.])
        stop = dict(handles=dict(wide=2,narrow=3),sensor=1,stamp=1.,stations=[pose],frames=[])
        for role,(w,h,deg) in study.VIEWS.items():
            for mode in study.ordering(slot,tag):
                target = stop['handles'][role] if mode=='resident' else 1
                stop['frames'].append(dict(stamp=1.,seq=len(stop['frames'])+1,h=target,role=role,mode=mode,
                    during=[w,h,study.math.radians(deg),True],clock=[1,1,1.01,1.02,1.03],host_ns=31000000,
                    pose=study.IDENTITY.copy(),main=study.IDENTITY.copy()))
        pair = np.arange(6,dtype='u1'),np.arange(8,dtype='u1')
        with patch.object(study,'frame',return_value=pair):
            records = study.samples(slot,{tag:stop})
            self.assertEqual(len(records),2)
            for key,value in [('seq',3),('stamp',0.),('pose',[0.]*12),('h',10),
                              ('clock',[0,1,2,3,4]),('host_ns',1000),('during',[1,2,3,True])]:
                variant = deepcopy(stop)
                variant['frames'][0][key] = value
                with self.assertRaises(ValueError):
                    study.samples(slot,{tag:variant})

    def test_sealed_results(self):
        folder = HOME/ID
        registry,lock,rows,report = [read(folder/(k+'.json')) for k in ('registration','lock','scores','summary')]
        before = HOME/(ID+'_stopped')/'check.json'
        self.assertEqual(sha(before),'0f0d27e79579dd035b0f3db30b8272dbbcb96f1b1704e07ab1587ed44196cb1a')
        self.assertEqual(sha(folder/'summary.json'),'142e509702ad6043806022f2421edf8c46c8272fa7a091596b1063bfb3b27fa3')
        self.assertEqual(sha(folder/'registration.json'),read(before)['start'])
        self.assertTrue(read(before)['exited'])
        for role in study.VIEWS:
            sample = [item for item in read(before)['rows'] if item['role']==role]
            self.assertEqual([s['mode'] for s in sample],list(MODES))
            self.assertEqual(len({(s['rgb_hash'],s['depth_hash']) for s in sample}),1)
        for path,pin in registry['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(report['lock'],sha(folder/'lock.json'))
        self.assertEqual(report['scores'],sha(folder/'scores.json'))
        for path in ('registration.json','outcomes.json'):
            self.assertEqual(lock[path],sha(folder/path))
        self.assertEqual(len([p for p in lock if '/sweep/' in p and p.endswith('.npz')]),192)
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertEqual(report['priming'],64)
        for slot,entry in rows.items():
            for i,s in enumerate(entry['samples']):
                seq = {key:r['seq'] for key,r in s['ms'].items()}
                self.assertEqual(sorted(seq.values()),list(range(i*3+1,i*3+4)))
                self.assertEqual(tuple(sorted(seq,key=seq.get)),study.ordering(slot,s['tag']))
                self.assertEqual(s['first'],seq['resident']<seq['switch'])
                for m,r in s['ms'].items():
                    self.assertGreaterEqual(r['total']+1.e-6,r['read']+r['render'])
                    self.assertGreaterEqual(min(r['read'],r['render']),0.)
        self.assertTrue(report['passed'] and report['faster'] and report['physical'])
        self.assertEqual(report['exact'],dict(resident=64,warm=64))
        for slot in rows.values():
            self.assertTrue(all(r['exact'] for r in slot['physical']['exact'].values()))
            self.assertTrue(all(slot['physical']['matching'].values()))


if __name__=='__main__':
    unittest.main()
