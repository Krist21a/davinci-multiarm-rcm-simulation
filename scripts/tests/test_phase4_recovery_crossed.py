"""Pairwise comparisons hold the other camera channels and mechanical histories fixed."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_recovery_crossed as exp


class Crossed(unittest.TestCase):
    def test_single_channel_and_pose(self):
        pairs = list(exp.grid([0,1],[0,1]))
        self.assertEqual(len(set(pairs)),12)
        self.assertTrue(all(a==b or c==d for a,b,c,d in pairs))
        items = [dict(keys=k,valid=True,anchor='a',support='b') for k in pairs]
        for j,kind in enumerate(exp.FACTORS):
            sample = list(exp.contrast(items,kind))
            self.assertEqual(len(sample),2 if j<2 else 4)
            for x,y in sample:
                self.assertEqual([i for i in range(4) if x['keys'][i]!=y['keys'][i]],
                                 ([0,1] if j==0 else [2,3] if j==1 else [j-2]))
        for v in items:
            v['support'] = str(v['keys'][2])
            v['valid'] = v['keys'][2]==v['keys'][3]
        self.assertEqual(list(exp.contrast(items,'current')),[])
        self.assertEqual(list(exp.contrast(items,'current_z')),[])
        self.assertEqual(len(list(exp.contrast(items,'reference'))),2)

    def test_missing_separate_from_veto(self):
        root = dict(anchor='a',support='b',valid=True)
        a = dict(root,keys=[0,0,0,0],action='in_band',mm=-.10,rows=[4,5,6])
        b = dict(a,keys=[0,0,1,1],action='overstretch_veto',mm=-.14)
        c = dict(a,keys=[0,0,2,2],action='missing',mm=None,rows=[])
        r = exp.compare([[a,b,c]],'current')
        self.assertEqual((r['pairs'],r['measured'],r['veto_change'],r['missing_change']),(3,1,1,2))
        self.assertAlmostEqual(r['mean_mm'],.04)

    def test_material_history_does_not_prove_tool_pose(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'5709e851fabfad43782bf4daee6fa75da93144e30e3d1647cb724a2df37c9a27')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['valid'],s['excluded']),(107,412))
        self.assertEqual(s['original']['actions'],dict(in_band=15,missing=18,overstretch_veto=4))
        self.assertTrue(all(not x['pairs'] for x in s['factors'].values()))
        self.assertFalse(s['online'] or s['qualification'] or s['authority'])
