"""Live single-use page ownership and the independent observation audit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_role_borrowed as live
from run_phase4_role_borrowed import audit,camera,direct,first,read,sha,ROLES,SLOTS


class Exposure(unittest.TestCase):
    def setUp(self):
        w,h = 19,13
        config = {k:(w,h,36) for k in ('work','wide','narrow')}
        self.enterContext(patch.dict(camera.packet.VIEWS,config))
        self.enterContext(patch.dict(camera.VIEWS,config))
        with patch.object(first.local,'SIZES',((w,h),)):
            self.page = direct.Borrowed(w,h)
        self.addCleanup(self.page.close)
        self.colors = np.arange(w*h*3,dtype=np.uint8).tobytes()
        self.depth = np.linspace(0,.31,w*h,dtype='<f4').tobytes()

    def issue(self):
        key,nonce = self.page.request()
        self.page.mapping.buf[:64+7*self.page.size] = (nonce+key).encode()+self.colors+self.depth
        return self.page.receive()

    def compare(self,role,arrays,rng):
        reference = camera.packet.sensor_arrays(role,self.colors,self.depth,rng)
        for a,b in zip(arrays,reference,strict=True):
            self.assertEqual(a.tobytes(),b.tobytes())
            self.assertTrue(a.flags.owndata and not a.flags.writeable)

    def test_release_work_after_consumers(self):
        with self.assertRaises(ValueError):
            live.Fields((),self.page)
        raw = self.issue()
        reader = live.Reader.__new__(live.Reader)
        reader.buffers = {'work':self.page}
        with patch.object(camera.Reader,'capture',return_value=(raw,123)):
            fields,reply = reader.capture(2,.1,'work')
        self.assertEqual(reply,123)
        with ThreadPoolExecutor(1) as pool:
            draw = first.host.Draw(pool,np.random.default_rng(791),'work')
            output = live.work(pool,fields,draw)
            self.assertTrue(output[-1].done() and draw.used)
            self.assertIsNone(self.page.active)
            with self.assertRaises(ValueError):
                len(raw[0])
            self.issue()
            arrays,_ = direct.finish('work',output)
            self.compare('work',arrays,np.random.default_rng(791))

    def test_auxiliary_noise_and_shutter(self):
        for kind in ('wide','narrow'):
            raw = self.issue()
            grab = Mock(return_value=(raw,{'serial':9}))
            w = SimpleNamespace(cam=2,receiver=SimpleNamespace(auxiliary=grab,buffers={kind:self.page}))
            arrays,out = live.expose(w,'arrival',2,kind,.7,515)
            grab.assert_called_once_with(2,.7,'arrival',2,kind)
            self.assertEqual(out['shutter'],{'serial':9})
            self.assertAlmostEqual(sum(out['parts_ns'])*1.e-6,out['acquisition_ms'])
            noise = [ROLES.index('arrival'),('wide','narrow').index(kind)]
            self.assertEqual(out['noise'],noise)
            self.compare(kind,arrays,np.random.default_rng(np.random.SeedSequence([515,2],spawn_key=noise)))
            self.assertIsNone(self.page.active)
            with self.assertRaises(ValueError):
                len(raw[1])

    def test_digest_failure_cannot_reissue_work(self):
        raw = live.Fields(self.issue(),self.page)
        with (ThreadPoolExecutor(1) as pool,patch.object(direct,'suffix',side_effect=ValueError('digest'))):
            draw = first.host.Draw(pool,np.random.default_rng(10),'work')
            with self.assertRaisesRegex(ValueError,'digest'):
                live.work(pool,raw,draw)
        with self.assertRaises(ValueError):
            self.page.request()


class SealedObservations(unittest.TestCase):
    def setUp(self):
        self.home = live.HOME/live.ID
        self.plan = read(live.SPEC)
        self.records = read(self.home/'observer/scores.json')
        self.grades = read(self.home/'observer/summary.json')
        self.work = read(self.home/'audit/scores.json')
        self.motion = read(self.home/'audit/summary.json')

    def test_inherited_proof_and_seals(self):
        root = self.home
        reg = read(root/'registration.json')
        files = read(root/'lock.json')
        start = read(root/'observer/start.json')
        seal = read(root/'observer/lock.json')
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(self.plan['stream'],sha(live.HOME/live.live.ID/'observer/summary.json'))
        self.assertEqual(self.plan['decode'],sha(live.PROOF/'summary.json'))
        self.assertEqual(reg['sweep'],self.plan)
        self.assertEqual(start['plan'],self.plan)
        self.assertEqual(start['sources'],reg['acquisition_sources'])
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(files['registration.json'],sha(root/'registration.json'))
        self.assertEqual(start['registration'],files['registration.json'])
        self.assertEqual(start['lock'],sha(root/'lock.json'))
        self.assertEqual(seal['start'],sha(root/'observer/start.json'))
        self.assertEqual(list(seal['files']),[n+'.json' for n in SLOTS])
        self.assertEqual(self.grades['lock'],sha(root/'observer/lock.json'))
        self.assertEqual(self.grades['scores'],sha(root/'observer/scores.json'))
        self.assertEqual(self.grades['motion'],sha(root/'audit/summary.json'))
        self.assertEqual(self.motion['scores'],sha(root/'audit/scores.json'))
        self.assertEqual(self.motion['lock'],start['lock'])
        self.assertEqual(self.motion['start'],start['registration'])

    def test_count_every_exposure_and_rebuild_clocks(self):
        files = read(self.home/'lock.json')
        for name,record in self.records.items():
            tags = [t for t in self.work[name]['observations'] if t in ROLES]
            self.assertEqual(tags,list(ROLES[:len(tags)]))
            self.assertEqual({k for k in files if k.startswith(name+'/sweep/')},
                             {f'{name}/sweep/{i:02}_{t}_{k}.npz' for t,i,k in camera.KEYS if t in tags})
            for key in ('live','replay'):
                self.assertEqual(list(record[key]['rows']),tags)
                entry = record[key]['entry']
                self.assertEqual(entry is not None,'arrival' in tags)
                if entry:
                    self.assertEqual(entry['combined'],entry['total_ms']<=200.)
                    self.assertEqual(entry['passed'],all(entry[k] for k in
                                                        ('wide_time','narrow_time','wide_ok','narrow_ok')))
            for tag,row in record['live']['rows'].items():
                expected = ['hold','wide','narrow'] if tag=='arrival' else ['hold']
                self.assertEqual(list(row['exposures']),expected)
                self.assertGreaterEqual(row['unassigned_ms'],0.)
                for shot in row['exposures'].values():
                    self.assertAlmostEqual(shot['ms'],sum(shot['host'].values()),places=6)
                    self.assertEqual(set(shot['sensor']),set(camera.CLOCKS))
                if row['matched']:
                    for k in ('action','error','mad','rows','staging'):
                        self.assertEqual(row[k],record['replay']['rows'][tag][k])

    def test_incomplete_or_late_cannot_pass(self):
        def result():
            prior = read(live.REPLAY/'physical.json')['times']['narrow']['median_ms']
            return audit.summarize(self.plan,self.records,self.motion,prior)
        for k,v in audit.work.summarize(self.work).items():
            self.assertEqual(self.motion[k],v,k)
        for k,v in result().items():
            self.assertEqual(self.grades[k],v,k)
        self.assertFalse(self.motion['closures'] or self.motion['cut_authority'] or self.motion['advance_authority'])
        self.assertFalse(self.grades['qualification'] or self.grades['authority'] or self.grades['new_families'])
        row = self.records[SLOTS[0]]['live']['rows']['reference']
        row['matched'] = False
        self.assertFalse(result()['optical_ok'])
        row['exposures']['hold']['ms'] = 200.001
        self.assertFalse(result()['acquisition_ok'])
        self.motion['timely'] -= 1
        self.assertFalse(result()['work_ok'])
        self.records.pop(SLOTS[-1])
        with self.assertRaises(ValueError):
            result()


if __name__=='__main__':
    unittest.main()
