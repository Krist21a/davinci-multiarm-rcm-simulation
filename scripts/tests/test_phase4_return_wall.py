"""The wall fit can repair only one ray of a stationary passive pair."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_return_wall_replay as study
from phase4_return_wall_replay import optical,read,sha


def sample():
    xyz = np.zeros((4,4,3))
    for j in range(1,4):
        xyz[j,0] = (0.,j*.001,.13)
        xyz[j,2] = (.011,j*.001,.13)
    facts = dict(visible=6,lifted=6,on_sheet=6,xyz=xyz.tolist(),by_column=[3,0,3,0],
                 pairs={'1-22':0,'1-14':3,'9-22':0})
    raw = dict(facts=facts,points=[None]*4)
    full = dict(raw,measurement=optical.span(raw,raw))
    previous = dict(full,current=full,alignment=optical.CHOICE)
    current = deepcopy(full)
    broken = current['facts']
    broken.update(lifted=5,by_column=[2,0,3,0])
    broken['pairs']['1-14'] = 2
    broken['xyz'][1][0] = [0.,0.,0.]
    current['measurement'] = optical.span(full,current)
    direct = dict(previous,current=current,filter=dict(agreement=[3,0,3,0]))
    item = dict(row=5,on_wall=True,on_mask=True,pixel=optical.ray(xyz[1,0]).tolist(),centre_m=.13,
                xyz=xyz[1,0].tolist())
    return direct,previous,deepcopy(previous),[item],[v*64 for v in 'abc']


class WallDepth(unittest.TestCase):
    def test_recompute_current_wall_and_keep_all_other_rays(self):
        args = sample()
        direct,previous,_,items,ids = args
        new = items[0]
        new['xyz'] = (np.array(new['xyz'])*1.001).tolist()
        restored = optical.replace(*args)
        self.assertEqual(restored['wall']['ids'],ids)
        self.assertEqual(restored['current']['measurement']['action'],'in_band')
        self.assertEqual(restored['wall']['original'],direct['current'])
        self.assertEqual(direct['current']['measurement']['action'],'missing')
        observed = np.array(restored['current']['facts']['xyz'])
        np.testing.assert_array_equal(observed[1,0],new['xyz'])
        self.assertNotEqual(new['xyz'],previous['facts']['xyz'][1][0])
        observed[1,0] = 0.
        np.testing.assert_array_equal(observed,direct['current']['facts']['xyz'])
        decision = optical.terminal.permission(dict(reply=restored),36,False)
        self.assertEqual((decision['accepted'],decision['requested_m']),(True,0.))
        with self.assertRaises(ValueError):
            optical.terminal.permission(dict(reply=restored),36,True)

    def test_keep_motion_visibility_and_depth_vetoes(self):
        for change in ('stale','depth','motion','jump','visible','prior','short','face',
                       'multiple','conflict','moved','wrong_ray','missing','other_bank'):
            with self.subTest(change=change),self.assertRaises(ValueError):
                direct,prev,adj,items,ids = sample()
                item = items[0]
                if change=='stale':
                    ids[2] = ids[0]
                elif change=='depth':
                    item['centre_m'] += .004
                elif change=='motion':
                    adj['current']['measurement']['action'] = 'dispersion'
                elif change=='jump':
                    item['xyz'][0] += .00035
                    item['pixel'] = optical.ray(item['xyz']).tolist()
                elif change=='visible':
                    direct['filter']['agreement'][0] -= 1
                elif change=='prior':
                    prev['current']['measurement']['action'] = 'would_pull'
                elif change=='short':
                    for row in direct['current']['facts']['xyz'][1:]:
                        row[2][0] -= .0007
                elif change=='face':
                    item['on_wall'] = False
                elif change=='multiple':
                    items.append(item)
                elif change=='conflict':
                    direct['current']['measurement']['action'] = 'dispersion'
                elif change=='moved':
                    direct['current']['facts']['xyz'][3][0] = [.0,.002,.13]
                elif change=='wrong_ray':
                    item['pixel'][1] += 1.
                elif change=='missing':
                    item['xyz'] = None
                else:
                    direct['current']['facts']['by_column'][3] = 1
                optical.replace(direct,prev,adj,items,ids)

    def test_terminal_context_is_scoped(self):
        original = optical.terminal.observe
        self.assertEqual(optical.hold.warm,optical.WARM)
        with optical.development():
            self.assertIs(optical.terminal.observe,optical.observe)
            with patch.object(optical,'OBSERVE',return_value='original'):
                self.assertEqual(optical.observe(35),'original')
                with self.assertRaises(ValueError):
                    optical.observe(34)
        self.assertIs(original,optical.terminal.observe)
        self.assertIs(optical.hold.warm,optical.WARM)

    def test_frozen_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'64891ad2642bf0e2a8619cfe6a0974db502d0285ce4b15f7bdee99bdf2c3509a')
        self.assertEqual(sha(root/'lock.json'),'08f6635c11596a8c072583b927a77a3cba17fbf4459da7add67d3247ba65ccd6')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.registration())
        rows = read(root/'scores.json')
        stats = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(stats,lock=sha(root/'lock.json'),
                         scores=sha(root/'scores.json')))
        self.assertTrue(stats['passed'])
        self.assertFalse(stats['qualification'] or stats['authority'] or stats['new_cuts'])
        self.assertEqual(stats['action_matches'],10)
        self.assertEqual(stats['negative_rejections'],18)
        pair = next(r for r in rows.values() if r and r['fourth_park']['changed'])
        x = pair['fourth_park']
        x['negative']['bad_motion'] = False
        self.assertFalse(study.summarize(rows)['passed'])
        x['negative']['bad_motion'] = True
        x['sample']['pixel'][0] += 2.
        with self.assertRaises(ValueError):
            study.summarize(rows)
