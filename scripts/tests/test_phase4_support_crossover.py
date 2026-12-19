"""HD width and relative instrument motion can disagree. Neither alone is a permission."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_support_crossover_v1 as exp
from run_phase4_support_crossover_v1 import read,sha,HOME,SLOTS,live
import phase4_support_crossover_audit as audit


def example(value=.25,mode='baseline',state='partial',side='left'):
    before = [12.]*4
    after = [v-value for v in before]
    delta = before[0]-after[0]
    width = dict(usable=True,rows=list(range(4,8)),pair=[1,14],ref_mm=before,cur_mm=after,
                 action=audit.span.policy.expected_action(delta,0.),e_out_mm=delta,MAD_out_mm=0.)
    event = dict(reply=dict(current=dict(mode=mode,measurement=width,facts=dict(pairs={'1-14':4}))))
    return dict(original=dict(side=side),labels=dict(appearance=state)),event


def normal_shot(tick,token,proposal=None):
    _,event = example(0.)
    return dict(tick=tick,digest=token,mode='baseline',proposal=proposal,
                measures={k:event['reply']['current']['measurement'].copy() for k in audit.READERS})


class SupportCrossover(unittest.TestCase):
    def test_unchanged_fixture_and_fresh_shutters(self):
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertNotIn('seed_base',cfg)
        self.assertEqual(cfg['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(cfg['span'],sha(HOME/exp.study.ID/'summary.json'))
        self.assertEqual(live.HD_TICKS,(*live.TICKS[1:],383))
        self.assertEqual(live.HD_KEYS,tuple('recovery_'+str(i) for i in range(5)))
        self.assertIs(live.trajectory,exp.previous.live.trajectory)
        self.assertIs(live.Trial.change,exp.previous.live.Trial.change)
        self.assertEqual(live.script(),exp.previous.live.script())

    def test_same_appearance_different_material(self):
        for side in ('left','right'):
            for status in ('partial','displaced'):
                for mode in ('baseline','transverse'):
                    suggestion = live.propose(*example(.25,mode,status,side))
                    self.assertEqual((suggestion['suggestion'],suggestion['side']),('consider_pull',side))
                for value in (0.,-.25):
                    result = live.propose(*example(value,state=status,side=side))
                    self.assertEqual((result['suggestion'],result['side']),('hold',None))
        for status,side in (('returned','right'),('unresolved',None),('partial',None)):
            self.assertEqual(live.propose(*example(state=status,side=side))['suggestion'],'hold')
        self.assertEqual(live.propose(*example(0.,state='returned'))['suggestion'],'check_again')
        self.assertEqual(live.propose(*example(0.,'transverse','returned'))['suggestion'],'hold')

    def test_missing_unusable_or_fabricated_hd(self):
        for action in ('missing','dispersion','overstretch_veto'):
            v,e = example()
            e['reply']['current']['measurement'] = dict(usable=False,action=action)
            self.assertEqual(live.propose(v,e)['suggestion'],'hold')
        for key,x in (('rows',[4,4,6,7]),('ref_mm',[23.]*4),('e_out_mm',.4),('MAD_out_mm',np.nan),
                      ('usable',False),('pair',[1,18])):
            v,e = example()
            e['reply']['current']['measurement'][key] = x
            with self.assertRaises(ValueError):
                live.propose(v,e)

    def test_confirmation_requires_fresh_hd_and_wide_return(self):
        a,b = normal_shot(382,'A',dict(suggestion='check_again')),normal_shot(383,'B')
        self.assertEqual(audit.confirmation([a]),dict(double=False,combined=False))
        def confirm(x,y):
            return audit.confirmation([None]*3+[x,y])
        self.assertEqual(confirm(a,b),dict(double=True,combined=True))
        self.assertEqual(confirm(dict(a,proposal=dict(suggestion='hold')),b),dict(double=True,combined=False))
        for invalid in (dict(b,tick=382),dict(b,digest='A'),dict(b,proposal=a['proposal'])):
            with self.assertRaises(ValueError):
                confirm(a,invalid)
        b['measures']['transverse']['action'] = 'missing'
        self.assertFalse(confirm(a,b)['double'])
        self.assertFalse(confirm(a,b)['combined'])

    def test_full_history_binding(self):
        valid = dict(images=31,identical=31,material=True,tools=True,monitor=True,tracking=True,wide=True)
        self.assertTrue(audit.identical(valid))
        for key in valid:
            self.assertFalse(audit.identical(dict(valid,**{key:0})))

    def test_material_excludes_metal_and_requires_evidence(self):
        import phase4_sheet_projection as eye
        def picture(width):
            rgb = np.zeros((40,70,3),np.uint8)
            z = np.full(rgb.shape[:2],.1,np.float32)
            rgb[8:30,8:width] = [220,103,120]
            return rgb,z,z>0.
        images = [picture(w) for w in (55,55,39,47)]
        def evaluate():
            return eye.project([eye.features(v) for v in images])
        self.assertEqual(evaluate()['fraction'],.5)
        self.assertEqual(evaluate()['state'],'partial')
        images[-1][0][4:34,38:58] = [95,100,115]
        self.assertEqual(evaluate()['state'],eye.UNKNOWN)
        images[-1] = picture(55)
        self.assertEqual(evaluate()['state'],'returned')
        images[2] = picture(55)
        self.assertEqual(evaluate()['state'],eye.UNKNOWN)
        images[2] = picture(39)
        images[1][1][:] = 0.
        images[1][2][:] = False
        self.assertEqual(evaluate()['state'],eye.UNKNOWN)
        for v in (.25,.75,1.25,None,np.nan):
            self.assertEqual(eye.stage(v),eye.UNKNOWN)

    def test_paired_acquisition_and_archived_scores(self):
        p = HOME/exp.ID
        files,batch = read(p/'lock.json'),read(p/'registration.json')
        self.assertEqual(sha(p/'lock.json'),'3c40975a6ed5e86639d22276465cf83f6277c3663d48209063ef902671acbfa6')
        self.assertEqual(sha(p/'field/lock.json'),'9f22927d7911da3598f1b8e40be170c046e60400d93c2a32b9909725b2d4b28a')
        self.assertEqual(sha(p/'field/summary.json'),'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539')
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(files[name],sha(p/name))
        for module in (exp,live,live.prior,live.reader,live.route,live.route.optical,live.route.optical.reader,
                       live.bridge,live.bridge.lens,live.bridge.optical):
            path = Path(module.__file__)
            self.assertEqual(batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()],sha(path))
        for part in ('audit','continuation','chain','field'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        cfg = read(p/'field/start.json')
        for key,module in (('worker',live.reader),('scorer',audit),('paired',audit.prior),
                           ('transverse',audit.independent),('width_diagnostic',audit.span)):
            self.assertEqual(cfg[key],sha(Path(module.__file__)))
        self.assertEqual(cfg['physical'],sha(p/'lock.json'))
        self.assertEqual(cfg['ticks'],list(live.HD_TICKS))
        rows = read(p/'field/scores.json')
        s = audit.summarize(rows,batch)
        self.assertEqual(read(p/'field/summary.json'),dict(s,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertFalse(s['active_recovery'] or s['complete_cuts'] or s['authority'] or s['qualification'])
        self.assertEqual((s['verified'],s['matched'],s['off_axis'],s['reproduced']),(4,4,0,12))
        a = s['support_pair']
        self.assertEqual((a['matched'],a['hd'],a['paired'],a['disturbed'],a['reproduced']),(4,20,16,12,20))
        self.assertFalse(a['authority'])
        self.assertEqual(a['suggestions'],{"hold":10,"check_again":2})
        self.assertEqual(a['premature'],{"double":1,"combined":0})
        self.assertEqual(a['confirmed'],2)
        self.assertEqual(a['retain_for_live_test'],False)
        self.assertEqual(s['causal']['appearance']['correct'],12)
        for k,r in rows.items():
            self.assertEqual(r['support']['steps'],383)
            self.assertTrue(r['damage']['exact'] and r['support']['safe'])
            self.assertEqual(r['damage']['lost'],10)
            f = r['field']
            self.assertTrue(audit.identical(f['crossover']))
            self.assertEqual([v['tick'] for v in f['hd']],list(live.HD_TICKS))
            self.assertEqual(len({v['digest'] for v in f['hd']}),5)
            self.assertTrue(all(k+'/'+name+'.npz' in files for name in live.HD_KEYS))
        shots = rows[SLOTS[0]]['field']['hd']
        shots[1]['proposal']['suggestion'] = 'bad'
        with self.assertRaises(ValueError):
            audit.summarize(rows,batch)

    def test_sheet_only_readout(self):
        import phase4_sheet_projection_audit as material
        p = HOME/material.ID
        self.assertEqual(sha(p/'summary.json'),'b57b1d19735dd4653b1bd7c029d68f9a07ed42db74a5f6ef85e561fdec058541')
        self.assertEqual(sha(p/'start.json'),'e3be70c90a5b30c9da2436620a0769a21df64fd01b6f344cda86df3185733585')
        self.assertEqual(sha(p/'lock.json'),'ecc7e24ea45b52b8fdab06195980f72b89910b6dab7bb683c98fbb72d54027e2')
        self.assertEqual(read(p/'start.json'),material.plan())
        rows = read(p/'scores.json')
        result = material.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(result,lock=sha(p/'lock.json'),
            scores=sha(p/'scores.json'),parent=sha(HOME/exp.ID/'field/summary.json'),
            physical=sha(HOME/exp.ID/'lock.json')))
        self.assertFalse(result['authority'] or result['new_trials'] or result['qualification'])
        self.assertEqual([result['views'][v]['n'] for v in ('wide','hd')],[8,8])
        self.assertEqual((result['held']['n'],result['missing_controls'],result['stationary_controls']),(4,80,20))
        self.assertEqual([result['views'][v]['correct'] for v in ('wide','hd')],[5,4])
        rows[SLOTS[0]][0]['observations']['hd']['home_votes'] = -1
        with self.assertRaises(ValueError):
            material.summarize(rows)


    def test_same_endpoint_width_decomposition(self):
        import phase4_crossover_depth as d
        p = HOME/d.ID
        self.assertEqual(sha(p/'summary.json'),'113007b131f947bcd7ee04606317b6e15ff31faaef4f4019879b0992b495a8f7')
        self.assertEqual(sha(p/'start.json'),'4e4c5f41ea01eabd76f7b3ade713fd019e013f5e97dc493beb2d295d8913dc81')
        self.assertEqual(read(p/'start.json'),d.plan())
        rows = read(p/'scores.json')
        report = d.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(report,parent=sha(HOME/exp.ID/'field/summary.json'),
                         scores=sha(p/'scores.json'),protocol=sha(p/'start.json')))
        self.assertEqual([report[k]['n'] for k in ('loaded','stationary','missed')],[20,16,5])
        self.assertFalse(report['new_trials'] or report['qualification'] or report['authority'])
        for side,endpoint in (('left','outer_ray'),('right','inner_ray')):
            peak = report['peak'][side]
            self.assertEqual(peak['n'],2)
            error = peak['signed_error_mm']
            self.assertAlmostEqual(sum(error.values()),peak['estimated_mm']-peak['actual_mm'])
            self.assertEqual(max(error,key=lambda k:abs(error[k])),endpoint)
        rows[SLOTS[-1]][1]['stationary']['error']['outer_ray'] = 1.
        with self.assertRaises(ValueError):
            d.summarize(rows)


if __name__=='__main__':
    unittest.main()
