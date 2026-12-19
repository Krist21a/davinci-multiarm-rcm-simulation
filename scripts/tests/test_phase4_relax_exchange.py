"""Keep the paired development stimulus separate from the controller and the signed schedule."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','analysis','vision','learn')]
import run_phase4_relax_exchange_v1 as exp
from run_phase4_relax_exchange_v1 import comparison,HOME,read,sha,SLOTS


class RelaxExchange(unittest.TestCase):
    def test_only_parked_fixture_changes(self):
        original = read(HOME/exp.parent_run.ID/'registration.json')
        b = deepcopy(original)
        b['stage'] = exp.ID
        b['binding']['exchange'] = read(exp.SPEC)
        jobs = exp.conditions(b)
        base = exp.BASE(original)
        self.assertEqual(exp.conditions(original),base)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(list(jobs),list(SLOTS))
        self.assertEqual([c.scenario for c in jobs.values()],['relax_large','nominal']*2)
        self.assertEqual(exp.bridge.fixture.schedule(b),exp.bridge.fixture.schedule(original))
        for n,v in jobs.items():
            self.assertEqual(v.probe,n)
            self.assertEqual(v.guide_band_m,base[n].guide_band_m)
            self.assertNotEqual(v.scenario,base[n].scenario)
            self.assertEqual(v.slot,'exchange_'+base[n].slot)
            self.assertEqual(v.repeat,base[n].repeat)
            self.assertEqual(len(exp.bridge.fixture.recipe(v)),10 if v.scenario=='relax_large' else 0)
        b['binding']['exchange']['scenarios'][0] = 'nominal'
        with self.assertRaises(ValueError):
            exp.conditions(b)

    def test_prefix_cannot_include_post_exchange_evidence(self):
        p = HOME/exp.parent_run.ID
        files = read(p/'lock.json')
        self.assertEqual(len(set(comparison.VISUAL)),28)
        for n in SLOTS:
            for tag in comparison.VISUAL:
                self.assertIn(n+'/'+tag+'.npz',files)
                self.assertFalse(tag.startswith(('recovery_', 'third_', 'fourth_')))
                if tag.startswith('split_wide_'):
                    self.assertEqual(tag,'split_wide_0')
        self.assertEqual(comparison.PREFIX,353)

    def test_support_is_not_a_complete_cut(self):
        rows = read(HOME/exp.parent_run.ID/'recovery/scores.json')
        proof = [comparison.endpoints(r) for r in rows.values()]
        self.assertEqual([sum(x[k] for x in proof) for k in
            ('confirmed','resumed','third','cut','verified')],[3,3,2,0,0])
        r = deepcopy(rows[SLOTS[0]])
        r['damage']['events'][2]['exact'] = False
        self.assertFalse(comparison.endpoints(r)['third'])
        r['recovery']['shots'][-1]['physical']['outer_stable'] = False
        self.assertFalse(comparison.endpoints(r)['confirmed'])

    def test_can_reproduce_the_sealed_comparison(self):
        p = HOME/exp.ID
        q = p/'recovery'
        j = p/'observation'
        batch = read(p/'registration.json')
        self.assertEqual(batch['binding']['exchange'],read(exp.SPEC))
        self.assertTrue(all(sha(exp.ROOT/f)==h for f,h in batch['acquisition_sources'].items()))
        self.assertEqual(sha(p/'registration.json'),read(p/'lock.json')['registration.json'])
        self.assertEqual(sha(p/'outcomes.json'),read(p/'lock.json')['outcomes.json'])
        self.assertEqual(sha(p/'lock.json'),'35d4791c034df67abfbca44bd239cf91cd75955052df90475839bb8fc8a1c89f')
        self.assertEqual(sha(q/'summary.json'),'9739d67e4c428486544e7a755965760a065cba7f706bf6364532c0476f3c23ea')
        self.assertEqual(sha(j/'summary.json'),'62ea0e25db2c31ba702bbe79408779332068d83c5e97ab642c84961dd15d5814')
        for stage in (q,j):
            self.assertEqual(sha(stage/'start.json'),read(stage/'lock.json')['start'])
            self.assertEqual(sha(p/'lock.json'),read(stage/'start.json')['physical'])
        self.assertEqual(sha(q/'lock.json'),read(j/'start.json')['recovery'])
        self.assertEqual(sha(HOME/comparison.jaw.ID/'summary.json'),read(j/'start.json')['observer'])
        rows = read(q/'scores.json')
        with patch.object(exp.bridge,'conditions',exp.conditions):
            result = comparison.summarize(rows,batch)
            self.assertEqual(dict(result,physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),
                scores=sha(q/'scores.json'),scorer=sha(Path(exp.independent.__file__)),
                timing=sha(Path(exp.independent.timing.__file__))),read(q/'summary.json'))
            self.assertFalse(result['independent_trials'] or result['qualification'])
            self.assertEqual(result['matched'],4)
            self.assertEqual(result['injected'],2)
            damaged = deepcopy(rows)
            damaged[SLOTS[0]]['prefix']['flags']['images'] = False
            with self.assertRaises(ValueError):
                comparison.summarize(damaged,batch)
            damaged = deepcopy(rows)
            damaged[SLOTS[1]]['recovery']['scenario'] = 'relax_large'
            with self.assertRaises(ValueError):
                comparison.summarize(damaged,batch)
        obs = read(j/'scores.json')
        summary = comparison.compact(exp,obs)
        self.assertEqual(dict(summary,lock=sha(j/'lock.json'),scores=sha(j/'scores.json'),
            original=sha(q/'summary.json')),read(j/'summary.json'))
        self.assertFalse(summary['new_trials'] or summary['authority'] or summary['qualification'])
        obs[SLOTS[0]]['frames'].pop()
        with self.assertRaises(ValueError):
            comparison.compact(exp,obs)


if __name__=='__main__':
    unittest.main()
