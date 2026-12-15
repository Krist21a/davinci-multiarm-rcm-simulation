"""Check the sealed development result and the prospective qualification roster."""
from collections import Counter
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_projected_reconcile as audit

DEV = audit.development
QUAL = audit.qualification
RECEIPT = DEV.HOME/'evaluation-summary.json'
ABSTENTION = DEV.HOME/'evaluation-abstention.json'


class ProjectedEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = audit.read(RECEIPT)

    def test_independent_evaluation_uses_the_locked_selection(self):
        s = self.result
        self.assertEqual(audit.sha(RECEIPT),'235ecc9b846a5116a66f05e3b9e4c75caf6952e5b81eda060a6f1471b63ee402')
        self.assertEqual(s['predictions'],'4971d0505c50376945b06f3d2add8dba69ae8bee65b5cce7eee1c91002c6d434')
        self.assertEqual(audit.sha(DEV.PLAN),audit.PINS[0])
        self.assertEqual(audit.sha(audit.CALIBRATION),audit.PINS[2])
        self.assertEqual(s['model'],audit.sha(audit.CALIBRATION))
        self.assertEqual(s['selection'],audit.read(audit.CALIBRATION)['selection'])
        self.assertTrue(audit.batch.gate(s,'evaluation',audit.sha(DEV.PLAN)))
        self.assertFalse(s['qualification'] or s['online'])

    def test_each_registered_case_contributes_to_one_band(self):
        s = self.result
        rows = s['cases']
        expected = {f"family_{item['family']:03d}/{name}":job['band']
                    for item in audit.read(DEV.PLAN)['groups']['evaluation']
                    for name,job in item['jobs'].items()}
        self.assertEqual(len(rows),256)
        self.assertEqual(len(expected),256)
        self.assertEqual(s['guide_order'],[.0005,.0001,.0015,None])
        self.assertEqual({r['key']:s['guide_order'][r['band']] for r in rows},expected)
        for r in rows:
            self.assertTrue(r['history'] and r['matched'])
            self.assertEqual(r['calls'],5)
            self.assertLessEqual(r['worst_ms'],200.)
            self.assertEqual(r['terminal'],'TARGET_CANDIDATE' if r['candidate'] else 'UNKNOWN')
        for j,accepted in enumerate((31,32,32,32)):
            totals = audit.MODELS.totals([r for r in rows if r['band']==j])
            self.assertEqual(s['bands'][j],dict(band=j,all=totals,matched=totals,passed=True))
            c = totals['confusion']
            self.assertEqual((c['PARTIAL']['n'],c['PARTIAL']['head']['partial'],c['PARTIAL']['target']),
                             (32,32,0))
            self.assertEqual((c['FULL']['n'],c['FULL']['head']['clean'],c['FULL']['target']),
                             (32,32,accepted))

    def test_continuous_bilateral_grip_and_wall_coverage(self):
        m = self.result['mechanical']
        self.assertEqual((m['families'],m['episodes'],m['pairs']),(32,256,128))
        self.assertTrue(m['loads_ok'])
        self.assertEqual(m['support_steps'],256*672)
        self.assertEqual((m['wall_calls'],m['wall_correct']),(1280,1280))
        self.assertEqual(m['worst_review_ms'],max(r['worst_ms'] for r in self.result['cases']))
        for arm in ('psm1','psm3'):
            for name,limit in dict(retained=3,min_deep_nodes=2,min_deepest_mm=2.5,transport_mm=.16).items():
                self.assertGreaterEqual(m['minima'][name][arm],limit)
        self.assertGreaterEqual(min(self.result['minimum_mm']),.001)

    def test_full_cut_can_still_be_outside_the_required_interval(self):
        s = self.result
        self.assertEqual(audit.sha(ABSTENTION),'2ef3a7224fec08f181a08c114011ddf10bd3bc43d89b16f583731f4f0743e8e5')
        item = audit.read(ABSTENTION)
        self.assertEqual((item['evaluation'],item['predictions'],item['score']),
                         (audit.sha(RECEIPT),s['predictions'],s['scoring']))
        self.assertFalse(item['online'] or item['qualification'])
        self.assertEqual(item['damage'],dict(prefix_rows=9,farthest_row_end=9,
                                             farthest_partial_row_end=9,newly_dead_edges=18))
        seq = [item['frames'][key] for key in audit.MODELS.READS]
        models = audit.read(audit.CALIBRATION)['models']
        self.assertEqual(audit.replay_scores(seq,models,set()),8)
        case = dict(sequence=seq,key=item['key'],pair=item['pair']['matched'],band=0,actual=item['actual'])
        replay = audit.MODELS.classify(case,s['selection'],replay=True)
        misses = [r for r in s['cases'] if r['actual']=='FULL' and not r['candidate']]
        self.assertEqual(misses,[replay])
        self.assertEqual(seq[-1]['optical']['wall'],'FULL')
        self.assertEqual((replay['head'],replay['terminal']),('clean','UNKNOWN'))
        self.assertGreater(replay['bounds_mm'][0],9.)

    def test_qualification_schedule_is_fresh_and_preserves_every_source(self):
        self.assertEqual(audit.sha(QUAL.PLAN),'86ae8baaf7d003fef9f98a3f24f84e97b974e6f4d25999ed93b5e9b814d2bf80')
        plan = audit.read(QUAL.PLAN)
        self.assertEqual(len(plan['sources']),144)
        for path,digest in plan['sources'].items():
            self.assertEqual(audit.sha(ROOT/path),digest,path)
        rows = plan['groups'][QUAL.PART]
        self.assertEqual(rows,QUAL.design(audit.read(QUAL.SPEC),audit.read(DEV.PLAN)['groups']))
        self.assertEqual(Counter(len(r['jobs']) for r in rows),{4:200,8:100})
        self.assertEqual([j['seed'] for r in rows for j in r['jobs'].values()],
                         list(range(4214000,4215600)))


if __name__=='__main__':
    unittest.main()
