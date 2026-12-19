"""Simulated transfer. Require a fresh stationary pair and keep the original veto on pulls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_signed_reserve_v1 as run
import phase4_signed_reserve_audit as audit
from phase4_signed_reserve import RADII,LIMITS,vision,decide,verified,dual,development

PULL = dict(transition='RECOVER_TENSION',action='would_pull',requested_m=.0003,micro_m=[.0001]*3)
ASK = dict(transition='CONFIRM_SECOND_READ',action='in_band',requested_m=0.,micro_m=[])
DONE = dict(ASK,transition='COMPLETE')


def view(i,value):
    values = dict.fromkeys(vision.interval.SOURCES,value)
    return dict(images=['loading','park','wide',f'hd{i}',f'wide{i}'],authority=False,missing=4,
                measurements={k:dict(mm=v) for k,v in values.items()},
                uncertainty=vision.interval.screen(values,RADII))


def log():
    names = ['recovery_'+str(i) for i in range(3)]
    d = dict(dual_evidence={},return_checks={},recovery=dict(observed=names,complete=True),
             observations=dict(arrival=dict(digest='loading')),second_park=dict(digest='park'))
    d[dual.key(0)] = dict(digest='wide')
    past = []
    for i,(event,mm) in enumerate(zip((PULL,ASK,DONE),(.32,.072,.073),strict=True)):
        k = names[i]
        t = (464,483,484)[i]
        v = view(i,mm)
        d[k] = dict(steps=t,arms=[1,2,3],decision=event.copy(),consumed=True,digest=f'hd{i}')
        d[dual.key(i+1)] = dict(digest=f'wide{i}',paired_digest=f'hd{i}')
        d['dual_evidence'][k] = dict(view=v,accepted=True,wide=dual.key(i+1),tick=t)
        d['return_checks'][k] = decide(past,event,v)
        past.append((event,v))
    return d


class ReturnTest(unittest.TestCase):
    def test_frozen_design(self):
        c = run.read(run.SPEC)
        self.assertEqual(run.sha(run.SPEC),run.PIN)
        self.assertEqual(c['limits_mm'],LIMITS)
        self.assertEqual(c['radii'],RADII)
        self.assertEqual(c['reserve_summary'],run.sha(run.HOME/run.prior.ID/'dual/summary.json'))
        self.assertEqual(c['approach_summary'],run.sha(run.HOME/c['approach_study']/'summary.json'))
        self.assertFalse(c['qualification'] or c['independent_trials'])
        self.assertEqual(c['comparison_ms'],200)

    def test_no_new_pull_or_local_override(self):
        past = [(PULL,view(0,.32))]
        for e in (None,PULL,dict(ASK,action='overstretch_veto'),dict(ASK,micro_m=[.0001]),
                  dict(ASK,requested_m=.0001),DONE):
            self.assertFalse(decide(past,e,view(1,.075))['accepted'])
        self.assertFalse(decide([],ASK,view(1,.075))['accepted'])
        self.assertFalse(decide([(PULL,view(0,-.32))],ASK,view(1,.075))['accepted'])
        self.assertTrue(decide([],PULL,view(0,.32))['baseline'])
        self.assertTrue(decide([],ASK,view(0,.01))['baseline'])

    def test_same_reference_and_static_change_only(self):
        past = [(PULL,view(0,.32)),(ASK,view(1,.075))]
        for e,x in [(DONE,.087),(DONE,.02),(ASK,.074),(None,.074),(PULL,.32)]:
            self.assertFalse(decide(past,e,view(2,x))['accepted'])
        self.assertTrue(decide(past,DONE,view(2,.074))['repeat'])
        self.assertFalse(decide(past[:1],ASK,view(1,.10))['accepted'])
        for invalid in (view(1,.074),dict(view(2,.074),authority=True)):
            with self.assertRaises(ValueError):
                decide(past,DONE,invalid)

    def test_restart_requires_all_receipts_and_unchanged_pose(self):
        d = log()
        original = dual.confirmed
        with development():
            dual.confirmed(d)
            for k,path,value in [('recovery_2','steps',485),('recovery_2','arms',[1,2,4]),
                                 ('recovery_2','consumed',False),('recovery_1','digest','mismatch'),
                                 ('recovery_2','decision',ASK)]:
                altered = deepcopy(d)
                altered[k][path] = value
                with self.assertRaises(ValueError):
                    verified(altered)
            d['return_checks']['recovery_1']['initial'] = False
            with self.assertRaises(ValueError):
                verified(d)
        self.assertIs(dual.confirmed,original)

    def test_replay_is_ordered_and_original_label_survives_scoring(self):
        d = log()
        with audit.replay(d):
            for k,x in d['dual_evidence'].items():
                self.assertTrue(dual.original.match(d[k]['decision'],x['view']))
        with self.assertRaises(ValueError),audit.replay(d):
            dual.original.match(DONE,view(2,.073))
        r = d['return_checks']['recovery_1']
        row = dict(direction=r,accepted=True,images=r['reading']['images'],label='unresolved',
                   transition=ASK['transition'],local='in_band',requested_mm=0.,events=0,
                   relative=dict(full=dict(action='would_pull')))
        self.assertFalse(audit.project(row)['correct'])
        self.assertEqual(row['label'],'unresolved')
        with self.assertRaises(ValueError):
            audit.project(dict(row,events=1))

    def test_sealed_transfer_and_counting(self):
        root = run.HOME/run.ID
        first = run.read(root/'recovery/summary.json')
        self.assertEqual(first['scores'],run.sha(root/'recovery/scores.json'))
        rows = run.read(root/'dual/scores.json')
        summary = run.read(root/'dual/summary.json')
        self.assertEqual(summary,dict(audit.summarize(rows),scores=run.sha(root/'dual/scores.json'),
                          recovery_pin=run.sha(root/'recovery/summary.json'),lock=run.sha(root/'dual/lock.json')))
        self.assertEqual((first['steps'],first['closures'],first['exact'],first['off_axis']),(1977,8,8,0))
        self.assertEqual((summary['reserve_matched'],summary['reserve_retained'],summary['origins']),(4,2,3))
        self.assertEqual((summary['first_signed'],summary['second_signed'],summary['false_added']),(2,2,0))
        self.assertEqual((summary['restarted'],summary['paired_confirmations'],summary['exact_third']),(2,2,0))
        self.assertFalse(summary['transfer_passed'] or summary['complete'] or summary['qualification'])
        for name in run.SLOTS[2:]:
            x = rows[name]
            self.assertEqual([z['label'] for z in x['rows'][3:5]],['unresolved','unresolved'])
            self.assertEqual((x['steps'],x['rows'][-1]['local'],x['lost']),(515,'missing',10))
        for path,digest in run.read(root/'dual/start.json')['inputs'].items():
            self.assertEqual(run.sha(run.ROOT/path),digest)
        rows[run.SLOTS[-1]]['rows'][4]['direction']['reading']['stationary'] = False
        with self.assertRaises(ValueError):
            audit.summarize(rows)

    def test_visibility_requires_both_targets_and_complete_exposures(self):
        import phase4_return_visibility as vis
        folder = vis.HOME/vis.ID
        cfg = vis.protocol()
        self.assertEqual(cfg,vis.read(folder/'start.json'))
        prior = folder.parent/'phase4_return_visibility_v1'
        self.assertEqual(cfg['invalid_prior'],vis.sha(prior/'summary.json'))
        self.assertEqual(vis.read(prior/'summary.json')['distinct_images'],0)
        rows = vis.read(folder/'observations.json')
        summary = vis.summarize(rows)
        self.assertEqual(dict(summary,start=vis.sha(folder/'start.json'),scores=vis.sha(folder/'observations.json')),
                         vis.read(folder/'summary.json'))
        self.assertEqual((summary['exposures'],summary['distinct_images']),(38,38))
        for record in summary['coverage'].values():
            self.assertEqual(record['third_stage']['loading']['counts'],[4]*6)
            self.assertEqual(record['third_stage']['confirmed']['counts'],[3]*6)
        self.assertEqual(summary['coverage'][vis.support.run.ID]['third_post']['loading']['counts'],[2,2])
        with self.assertRaises(ValueError):
            vis.summarize(dict.fromkeys(rows,{}))
        rows[run.ID][vis.SLOTS[-1]]['third_stage'].pop()
        with self.assertRaises(ValueError):
            vis.summarize(rows)
