"""Checks for original post-bite station evidence and disjoint camera clocks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_primary_witness_replay as study
from phase4_primary_witness_replay import read,sha

HOME = study.HOME/study.ID


def clocks():
    frames = {k:dict(parts_ns=[1000000,49000000,10000000,5000000],acquisition_ms=65.)
              for k in ('wide','narrow')}
    return dict(wide=dict(ready_to_reply_ms=35.),narrow=dict(ready_ms=45.),
                guards=[dict(sample=dict(ns=2000000)) for _ in range(5)],
                processing_ms=80.,elapsed_ms=240.,frames=frames,acquisition_ms=[65.,65.])


class FirstPairWitness(unittest.TestCase):
    def test_overlap_counted_once(self):
        ms = study.partition(clocks())
        self.assertEqual(ms['acquire'],100.)
        self.assertEqual(ms['overlap'],30.)
        self.assertEqual(ms['optical_only'],180.)
        self.assertEqual(ms['sampling'],10.)
        self.assertEqual(ms['other'],50.)
        self.assertEqual(ms['without_processing'],160.)
        self.assertEqual(ms['without_other'],190.)
        for change in (dict(guards=[]),dict(processing_ms=75.),dict(acquisition_ms=[65.,60.]),
                       dict(elapsed_ms=189.),dict(elapsed_ms=float('nan'))):
            with self.assertRaises(ValueError):
                study.partition(dict(clocks(),**change))
        example = clocks()
        example['frames']['wide']['parts_ns'][0] -= 1000
        with self.assertRaises(ValueError):
            study.partition(example)

    def test_gates_and_earliest_cause(self):
        data = read(HOME/'predictions.json')
        after = [item['second']['observation'] for item in data.values()]
        first = study.explain(after[0])
        self.assertEqual(first['stage'],'landmark')
        self.assertEqual(first['missing'],{k:['heat'] for k in study.CUES})
        second = study.explain(after[1])
        self.assertEqual(second['valid_stations'],[4])
        self.assertEqual(second['stage'],'station')
        self.assertIn('cycle_ok',second['failed_stations']['2'])
        self.assertEqual(second['missing']['lip_0'],['heat','visibility'])
        for key,value in (('heat',1.),('visibility',float('inf')),('visible',True),
                          ('cycle_ok',True),('cycle',[0.,1.5]),('valid',True)):
            changed = deepcopy(after[0])
            changed[key][0] = value
            with self.assertRaises(ValueError,msg=key):
                study.explain(changed)
        changed = deepcopy(after[0])
        changed['heat'][0] = 0.
        self.assertEqual(study.explain(changed)['missing']['lip_0'],['heat'])

    def test_preserved_trials_and_totals(self):
        plan,lock,images,scores,summary = [read(HOME/(k+'.json'))
                                           for k in ('start','lock','predictions','scores','summary')]
        self.assertEqual(sha(HOME/'lock.json'),
                         '77a444f08e8e7797abaeec04b9f85fcd0a4d06532e13f4a2904abb7304267607')
        self.assertEqual(sha(HOME/'summary.json'),
                         '31579183bef0353f0b00759bba1559107b4b29274cc33087ec4a710b62f8d259')
        self.assertEqual(summary['lock'],sha(HOME/'lock.json'))
        self.assertEqual(summary['scores'],sha(HOME/'scores.json'))
        self.assertEqual(lock,{k:sha(HOME/(k+'.json')) for k in ('start','predictions')})
        self.assertEqual(sha(study.BASE/'summary.json'),plan['summary'])
        self.assertEqual(read(study.BASE/'summary.json')['physical'],plan['physical'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        previous = read(study.HOME/study.pixels.ID/'summary.json')['live']
        self.assertEqual(list(images),study.SLOTS)
        for name,series in images.items():
            self.assertEqual(list(series),list(study.ROLES))
            for role,item in series.items():
                row = scores[name][role]
                obs = item['observation']
                self.assertEqual(item['digest'],row['digest'])
                self.assertEqual(obs['reason'],row['reason'])
                self.assertEqual(obs['intact'],role=='pair')
                self.assertTrue(row['matched'])
                for k,v in study.explain(obs).items():
                    self.assertEqual(row[k],v,k)
                ms = row['ms']
                self.assertAlmostEqual(ms['wall'],sum(ms[k] for k in ('acquire','processing','sampling','other')))
                self.assertAlmostEqual(ms['optical_only'],sum(ms['raw'])+sum(ms['calls']))
            self.assertEqual(scores[name]['second']['reason'],previous[name]['reason'])
            self.assertFalse(scores[name]['second']['accepted'])
        for k,v in study.summarize(scores).items():
            self.assertEqual(summary[k],v,k)
        self.assertEqual(summary['matched'],8)
        self.assertEqual(summary['ms']['optical_only']['within'],0)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_families'])
        scores[study.SLOTS[0]]['second']['digest'] = scores[study.SLOTS[1]]['pair']['digest']
        with self.assertRaises(ValueError):
            study.summarize(scores)


if __name__=='__main__':
    unittest.main()
