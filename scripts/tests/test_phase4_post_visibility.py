"""Tests for the sealed third-return visibility studies. These diagnostics cannot authorize action."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_post_neighbourhood as screen
import phase4_post_banks as banks
from phase4_post_neighbourhood import parent,HOME,read,sha,ROOT,CONTROL
from phase4_post_visibility import study,run


class VisibilityTests(unittest.TestCase):
    def records(self,module,pin):
        folder = HOME/module.ID
        summary = read(folder/'summary.json')
        self.assertEqual(sha(folder/'summary.json'),pin)
        self.assertEqual(summary['lock'],sha(folder/'lock.json'))
        self.assertEqual(summary['scores'],sha(folder/'scores.json'))
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        for path,digest in read(folder/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),digest)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials'])
        return read(folder/'scores.json'),summary

    def test_same_origins_and_all_stopped_returns_remain_refusals(self):
        records,s = self.records(parent,screen.PIN)
        self.assertEqual(s,dict(parent.summarize(records),lock=s['lock'],scores=s['scores']))
        q = s['groups']
        self.assertEqual([g['returns'] for g in q.values()],[4,2,2])
        self.assertEqual([g['loaded_normal'] for g in q.values()],[4,0,2])
        self.assertEqual([g['three_or_more']['shift_arrival'] for g in q.values()],[4,2,0])
        self.assertEqual(q[study.ID]['decisions'],['missing']*2)
        for g in (run.ID,study.ID):
            for x in records[g].values():
                self.assertFalse(x['optics']['used'])
                self.assertEqual(x['optics']['prefix'],7)
        for mutation in ('used','wall','invented','slot'):
            bad = deepcopy(records)
            q = bad[study.ID][parent.SLOTS[0]]
            if mutation=='used':
                q['optics']['used'] = True
            elif mutation=='wall':
                q['rays']['loaded']['after'][0][0]['depth'] = True
            elif mutation=='invented':
                q['oracle']['shift_arrival'][0][0] = q['oracle']['node'][0][0]
            else:
                del bad[CONTROL]['probe_1_0']
            with self.assertRaises(ValueError):
                parent.summarize(bad)

    def test_disc_uses_tracking_intrinsics_and_preserves_the_exact_ray(self):
        for centre in (np.array([100.,102.]),np.array([101.2,103.79])):
            seq = screen.positions(centre)
            self.assertEqual(seq[0],(0.,centre.tolist()))
            self.assertEqual(len(seq),len({tuple(q) for _,q in seq}))
            self.assertTrue(all(0<=v<=1. for v,_ in seq))
            actual = {tuple(q) for v,q in seq if v}
            expected = {(i,j) for i in range(94,109) for j in range(96,111)
                        if 0.<np.linalg.norm(([i,j]-centre)/screen.SCALE)<=1.}
            self.assertEqual(actual,expected)
        self.assertIsNone(screen.row(None,None,np.zeros(3),np.ones(3)))

    def test_front_availability_is_not_a_strain_check(self):
        rows,s = self.records(screen,'5c737a3cb36496b48fe8b96928d82b110ebb4cf816c2b58e42316ae8de86c845')
        prior = read(HOME/parent.ID/'scores.json')
        self.assertEqual(s,dict(screen.summarize(rows,prior),lock=s['lock'],scores=s['scores']))
        for g in (run.ID,study.ID):
            for z in s['groups'][g].values():
                self.assertEqual(z['common'],[5,6,7])
                self.assertTrue(z['available'])
                self.assertEqual(z['unsafe_if_used'],g==run.ID)
        for bad_value in (0.,1.1,None):
            bad = deepcopy(rows)
            bad[study.ID][parent.SLOTS[0]]['tests']['arrival'][1]['nearest'] = bad_value
            with self.assertRaises(ValueError):
                screen.summarize(bad,prior)

    def test_no_right_authority_from_two_states_and_a_missing_open_view(self):
        records,s = self.records(banks,'486c89a21422cde4015fc000c7479a89292135828e55c0930b969a8814663dd3')
        self.assertEqual(s,dict(banks.summarize(records),lock=s['lock'],scores=s['scores']))
        self.assertFalse(s['screen'])
        before,after = [s['stages'][k] for k in banks.TAGS]
        self.assertEqual((before['geometries'],after['geometries']),(2,2))
        self.assertEqual(before['models']['split']['missing'],4)
        self.assertEqual(after['models']['split']['correct'],4)
        self.assertEqual(after['models']['continuous']['false_normal'],2)
        for k in ('identity','shift','label'):
            bad = deepcopy(records)
            pair = bad[study.ID][parent.SLOTS[0]]
            post = pair[banks.POST]
            if k=='identity':
                post['images'][-2:] = pair[banks.END]['images'][-2:]
            elif k=='shift':
                post['inputs']['shaft'] = 1.
            else:
                post['actual']['action'] = 'overstretch_veto'
            with self.assertRaises(ValueError):
                banks.summarize(bad)
