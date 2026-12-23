"""The camera step must be attributable to a fresh decision and a verified physical arrival."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_field_recheck_v1 as exp
import phase4_field_recheck_audit as audit
from run_phase4_field_recheck_v1 import ROOT,HOME,live,sha,read


class StationaryRecapture(unittest.TestCase):
    def test_evidence(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241232)
        self.assertEqual(batch['binding']['field_protocol']['sensor'],
                         sha(HOME/'phase4_parked_sensor_v1/summary.json'))
        self.assertEqual(read(exp.SPEC)['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertNotIn('seed_base',read(exp.SPEC))
        self.assertEqual(read(exp.SPEC)['seed_source'],sha(exp.previous.previous.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],read(exp.previous.previous.SPEC)['seed_base'])
        self.assertEqual(read(exp.SPEC)['worker'],sha(HOME/'phase4_entry_occlusion_worker_v1/summary.json'))
        self.assertEqual(exp.optical,exp.candidate.pool.prior)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'c04b8e1f591539041f850fd20fb91036aa4fdf48034d1411dc2e850c248ff685')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'b8b9abbde2d57d97eb9c73df3fee3469f32fed6dc06296b478004baff6af8efe')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(sha(folder/'lock.json'),'9684267ca0f37d6e5dbc81e5b43456e2973ca561c3f68e726f78d66c2b199e4c')
        self.assertEqual(sha(folder/'summary.json'),'95eb546b1a7f3a41bbe2de59f817f1412b4916664f33a866d96b9ee78ed621e2')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.audit.__file__)),
            parent=sha(Path(audit.audit.chain.__file__))))
        self.assertFalse(report['complete_cuts'] or report['active_recovery'] or report['authority']
                         or report['qualification'])
        self.assertEqual(report['passed'],report['verified']==4)
        self.assertEqual([r['outcome'] for r in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['observations'],report['restored'])
        self.assertEqual(report['off_axis'],0)
        self.assertEqual(report['extra'],sum('extra' in r['field'] for r in rows.values()))
        self.assertEqual(report['extension'],sha(Path(audit.__file__)))
        self.assertEqual(report['worker'],sha(exp.task.WORKER))
        for slot,r in rows.items():
            extra = r['field'].get('extra')
            for tag in ('field_3','field_3_window','field_3_native'):
                self.assertEqual(slot+'/'+tag+'.npz' in raw,extra is not None)
            if extra:
                self.assertEqual(extra['tick'],r['field']['shots'][2]['tick']+1)
                self.assertTrue(extra['restored'])
                self.assertNotEqual(r['field']['scenario'],'view_bias')
                for move in r['field']['moves']:
                    if move['kind']=='restore':
                        self.assertEqual(move['start'],extra['tick'])
                        self.assertEqual(move['end'],r['support']['steps'])
                if 'depth' in extra:
                    self.assertTrue(extra['depth']['visible'])
                    moving = r['field']['scenario']=='occlusion_moving'
                    self.assertAlmostEqual(extra['offset_m'],.0012 if moving else 0.)
            if r['verified']:
                for key in exp.paired.KEYS:
                    for kind,_ in exp.paired.VIEWS:
                        self.assertIn(slot+'/'+key+'_'+kind+'.npz',raw)
                self.assertEqual(r['closures'],2)
                self.assertTrue(r['support']['safe'] and r['damage']['exact'])
                self.assertEqual(r['damage']['lost'],10)
            field = r['field']
            if field['complete'] and field['decision']['status']=='REQUEST':
                bad = deepcopy(field)
                bad['decision']['target'][0] += 1.
                with self.assertRaises(ValueError):
                    audit.base.confirm(bad)
        copy = deepcopy(rows)
        item = next(v for r in copy.values() for v in r['visits'].values())
        item['performance']['individual_200_ms'] = not item['performance']['individual_200_ms']
        with self.assertRaises(ValueError):
            audit.summarize(copy,batch)


    def test_stop_and_restore_budget(self):
        a = audit.camera.feedback.Exposure(17.75,355,1,4,(2.,0.,.08),True,True,2)
        sample = dict(framing=dict(clear=True),capture=dict(result=dict(bound=True,
            jaw='closed',chart=dict(observed=True,state='remote'),landmark=dict(prefix=5))))
        self.assertIsNone(exp.task.schedule(sample,a))
        late = audit.camera.feedback.Exposure(17.8,356,1,4,a.ecm,True,True,2)
        self.assertEqual(exp.task.schedule(sample,late),'insufficient time to restore')
        sample['capture']['result']['landmark']['prefix'] = 3
        self.assertEqual(exp.task.schedule(sample,a),'no five-row position')
        sample['framing'] = dict(clear=False,reason='foreground')
        self.assertEqual(exp.task.schedule(sample,a),'foreground')

    def test_independent_exposure(self):
        a = dict(serial=2,digest='a'*64,instant=dict(stamp=17.75,tick=355,epoch=1,sensor=4,
            ecm=[2.,0.,.08],closed=True,parked=True,closures=2),before=dict(target=5,head=[0.]*12))
        b = dict(a,instant=dict(a['instant'],tick=356,stamp=17.8),serial=3,digest='b'*64)
        self.assertEqual(audit.sequence(a,b).tick,356)
        for key,value in (('stamp',17.75),('tick',355),('epoch',2),('ecm',[3.,0.,.08]),
                          ('sensor',5),('closed',False),('parked',False)):
            with self.assertRaises(ValueError):
                audit.sequence(a,dict(b,instant=dict(b['instant'],**{key:value})))
        for bad in (dict(b,digest=a['digest']),dict(b,serial=2),
                    dict(b,before=dict(a['before'],target=6)),
                    dict(b,before=dict(a['before'],head=[.001]*12))):
            with self.assertRaises(ValueError):
                audit.sequence(a,bad)
