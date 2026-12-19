"""Alternating two-arm motions are fixed stimuli, with no authority from the width reader."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_bank_challenge_v1 as exp
from run_phase4_bank_challenge_v1 import HOME,read,sha,SLOTS,live
import phase4_bank_challenge_audit as audit


class BankChallenge(unittest.TestCase):
    def test_signed_actions_and_mirror_symmetry(self):
        paths = []
        self.assertIs(live.Trial.change,live.prior.Trial.change)
        self.assertIs(live.feedback,live.prior.feedback)
        self.assertEqual(live.script(),live.prior.script())
        self.assertEqual(live.HD_TICKS,(*live.TICKS[1:],383))
        cfg = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(cfg['orders'],[list(x) for x in live.ORDERS])
        self.assertEqual(cfg['primary'],audit.transfer.PRIMARY)
        for order in live.ORDERS:
            path = list(live.trajectory(order))
            self.assertEqual(len(path),14)
            targets = np.array([v for _,v in path])
            delta = np.diff(np.vstack((np.zeros(2),targets)),axis=0)
            self.assertTrue(np.all((targets>=-.00030)&(targets<=0.)))
            for j,(token,(side,_)) in enumerate(zip(order,path,strict=True)):
                self.assertEqual(delta[j,1-side],0.)
                self.assertAlmostEqual(delta[j,side],np.sign(token)*live.STEP)
            paths.append(targets)
        for i in (0,1):
            np.testing.assert_array_equal(paths[i],paths[3-i][:,::-1])
        np.testing.assert_allclose(audit.targets(live.ORDERS[0])[2:],[[.15,.15],[.25,.25],[.15,.15]])
        np.testing.assert_allclose(audit.targets(live.ORDERS[1])[2:],[[.20,.10],[.05,.05],[0.,0.]])
        for bad in ([0]*14,[1]*14,live.ORDERS[2][:-1]):
            with self.assertRaises(ValueError):
                list(live.trajectory(bad))

    def test_live_cannot_reuse_old_frame_or_change_any_prediction(self):
        step = dict(jaw=.1,ms=20.,negatives=2)
        row = dict(images=['arrival','park','a'],initial={'mm':.1},steps=[step],process_ms=350.)
        replay = dict(images=[*row['images'],'b'],initial=row['initial'],steps=[dict(step,ms=60.),step])
        self.assertEqual(audit.compare(row,replay,0),step)
        with self.assertRaises(ValueError):
            audit.compare(row,replay,1)
        for other in (dict(row,initial={}),dict(row,steps=[dict(step,jaw=.09)]),
                      dict(row,process_ms=19.),dict(row,steps=[step,step])):
            with self.assertRaises(ValueError):
                audit.compare(other,replay,0)

    def test_prior_overlap_uses_mechanical_pairs(self):
        known = audit.previous_histories()
        self.assertEqual(len(known),39)
        p = HOME/audit.banks.ID
        frame = read(p/'scores.json')[audit.banks.SMALL][SLOTS[0]]['frames'][0]
        self.assertIn(frame['history'],known)
        frame['outer'] = dict(action='would_pull')
        g = audit.group([frame,dict(frame,ms=50.)])
        self.assertEqual((g['n'],g['distinct'],g['outer']['disagree']),(2,1,2))
        self.assertEqual(g['scores'][audit.transfer.PRIMARY]['pulls'],0)

    def test_diagnostic_separates_initial_bias_from_later_motion(self):
        def hold(mm):
            points = np.zeros((4,3,3))
            points[:,:,2] = .13
            points[:,2,0] = .001*mm
            return dict(facts=dict(xyz=points.tolist()))
        d = dict(hold=dict(second_park=dict(reply=dict(hold(12.),current=hold(12.08)))),
                 observations=dict(arrival=dict(call=dict(result=dict(u=[1.,0.,0.])))))
        nodes = np.zeros((366,14,24,3))
        nodes[:,:,:,2] = .13
        nodes[[143,352,365],:,14,0] = np.array([.012,.012,.01184])[:,None]
        chord = live.eye.summarize(np.full(4,12.-1000.*(.001*12.08)+.16))
        step = dict(change=dict(left_mm=0.,right_mm=0.,corner_mm=.16),
                    widths={audit.transfer.PRIMARY:chord})
        diag = audit.decomposition(d,step,nodes,366)
        self.assertEqual(diag['ideal_offset']['action'],'would_pull')
        self.assertEqual(diag['ideal_increment']['action'],'in_band')
        self.assertEqual(diag['both_ideal']['action'],'would_pull')
        step['change']['corner_mm'] = .27
        with self.assertRaises(ValueError):
            audit.decomposition(d,step,nodes,366)

    def test_frozen_acquisition_and_independent_optical_pass(self):
        p = HOME/exp.ID
        self.assertEqual(sha(p/'lock.json'),'7462c81ff6178c5f551c1635d085b7b38756c21547379adc1ac4deb6a74aa4fe')
        self.assertEqual(sha(p/'field/lock.json'),'0abfb317dbbdbe13aa1fe17450c14c422f11e665716578cae48d5b3d0682ee63')
        self.assertEqual(sha(p/'field/summary.json'),'b4f424e0fb9252e8530c61c2a96fe8000a3258f4b24d081415fbf142ebe63bdf')
        files,batch = read(p/'lock.json'),read(p/'registration.json')
        self.assertEqual(batch['binding']['field_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(files[name],sha(p/name))
        for module in (exp,live,live.eye,live.eye.prior,exp.study,audit.banks,audit.paired):
            path = Path(module.__file__)
            self.assertEqual(batch['acquisition_sources'][path.relative_to(exp.ROOT).as_posix()],sha(path))
        for part in ('audit','continuation','chain','field'):
            self.assertEqual(read(p/part/'lock.json')['start'],sha(p/part/'start.json'))
        plan = read(p/'field/start.json')
        self.assertEqual(plan['physical'],sha(p/'lock.json'))
        self.assertEqual(plan['chain'],sha(p/'chain/lock.json'))
        self.assertEqual(plan['bank'],sha(Path(live.eye.__file__)))
        self.assertEqual(plan['challenge'],sha(Path(audit.__file__)))
        self.assertEqual(plan['primary'],audit.transfer.PRIMARY)
        rows = read(p/'field/scores.json')
        s = audit.summarize(rows)
        self.assertEqual(read(p/'field/summary.json'),dict(s,lock=sha(p/'field/lock.json'),
            physical=sha(p/'lock.json'),scores=sha(p/'field/scores.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertTrue(s['reproduced'])
        self.assertEqual((s['verified'],s['matched'],s['steps'],s['wide'],s['hd'],s['bank']),(4,4,56,12,20,20))
        self.assertEqual(s['negative_checks'],40)
        self.assertFalse(s['authority'] or s['qualification'] or any(s['consider'].values()))
        self.assertEqual((s['overall']['n'],s['after']['n'],s['overall']['over']),(20,16,0))
        self.assertEqual(s['unseen']['n']+s['overlap'],s['distinct']['n'])
        self.assertEqual((s['unseen']['n'],s['overlap'],s['distinct']['n']),(16,3,19))
        g = s['unseen']['scores']
        self.assertEqual([g[k]['correct'] for k in ('recorded',s['primary'],'chord_jaw_bank')],[6,9,16])
        self.assertEqual((g[s['primary']]['missed'],g[s['primary']]['false_clear']),(7,7))
        self.assertEqual(s['diagnostic'],dict(ideal_offset=11,ideal_increment=15,both_ideal=16))
        self.assertEqual(s['directions']['from_home']['texture']['joint'],8)
        for r in rows.values():
            self.assertTrue(r['verified'] and r['field']['matched_hd'])
            self.assertEqual(r['field']['prefix'],dict(images=28,identical=28,physical=True,matched=True))
            self.assertEqual((r['closures'],r['damage']['lost']),(2,10))
        r = rows[SLOTS[0]]['field']
        r['pairs'][1]['tcp_mm'][1] += .04
        with self.assertRaises(ValueError):
            audit.summarize(rows)
        rows = read(p/'field/scores.json')
        rows[SLOTS[1]]['field']['bank'].pop()
        with self.assertRaises(ValueError):
            audit.summarize(rows)

    def test_view_selection_is_per_arm_and_missing_is_unknown(self):
        import phase4_cross_view_directions as angles
        wide = {k:{m:dict(mm=x) for m,x in zip(angles.WIDE,v)}
                for k,v in (('left',(.08,.09)),('right',(.05,.18)))}
        start = dict(jaw=.03,corner=0.)
        now = dict(jaw=.18,corner=.04)
        predict = lambda:angles.directions(wide,start,now)
        self.assertEqual(predict()['jaw_texture'],['inward','inward'])
        self.assertEqual(predict()['texture_texture'],['quiet','inward'])
        self.assertEqual(predict()['jaw_outline'],['inward','quiet'])
        start['jaw'] = .08
        self.assertEqual(predict()['jaw_texture'],['quiet','inward'])
        now['jaw'] = -.2
        wide['right']['texture']['mm'] = None
        self.assertEqual(predict()['jaw_texture'],['outward','unresolved'])
        start['jaw'] = None
        self.assertEqual(predict()['jaw_texture'],['unresolved','unresolved'])

    def test_cross_view_comparison_is_post_hoc_and_requires_both_exposures(self):
        import phase4_cross_view_directions as angles
        p = HOME/angles.ID
        self.assertEqual(sha(p/'summary.json'),'e11c80128fa5624b12f8b715dd1aada6b5194cf43d05f9524a004c9dd3489e13')
        self.assertEqual(sha(p/'lock.json'),'e5ac0ad5ab817eb0bf88a654dfd992b031c262abcb8b2c0684b9b6650f19e7d2')
        self.assertEqual(sha(p/'start.json'),'e303096a4cbf0b5e648af493b7c524bdbda1d1292900461584ed2263ee0f3192')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'start.json'),angles.plan())
        rows = read(p/'scores.json')
        s = angles.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')))
        self.assertTrue(s['exploratory'])
        self.assertFalse(s['authority'] or s['qualification'] or s['new_trials'])
        for group,baseline in ((angles.SINGLE,10),(angles.DOUBLE,8)):
            g = s['groups'][group]
            self.assertEqual(g['tcp']['texture_texture']['joint'],baseline)
            self.assertEqual(g['tcp']['jaw_texture']['joint'],12)
            self.assertEqual(g['material']['jaw_texture']['joint'],12)
            bank = angles.inputs(angles.OLDER)[group] if group==angles.SINGLE else None
            for n,row in angles.inputs(group).items():
                f = row['field']
                frames = bank[n]['frames'] if bank else f['bank']
                expected = [dict(tick=v['tick'],predicted=v['predicted']) for v in rows[group][n]]
                self.assertEqual(angles.observe(f,frames),expected)
                with self.assertRaises(ValueError):
                    angles.observe(f,frames[1:])
        rows[angles.DOUBLE][SLOTS[0]][-1]['tick'] = 383
        with self.assertRaises(ValueError):
            angles.summarize(rows)


if __name__=='__main__':
    unittest.main()
