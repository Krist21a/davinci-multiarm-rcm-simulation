"""Protect the no-exposure preview, fresh timed roster and decoder bindings."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_v3 as timed


class Schedule(unittest.TestCase):
    def test_frozen_training_receipt(self):
        home = timed.HOME
        pin = 'a84bd184f5813a261fab46a837c41bf7e78dc5e275a50b21e88390225b59aab4'
        self.assertEqual(timed.sha(home/'train-receipt.json'),pin)
        result = timed.read(home/'train-receipt.json')
        self.assertEqual(result['source'],timed.sha(ROOT/'scripts/analysis/phase4_narrow_receipt.py'))
        self.assertEqual(result['result'],timed.sha(home/'train.json'))
        self.assertEqual(result['fit_spec'],timed.sha(timed.FIT))
        self.assertTrue(result['ready'] and result['physical_coverage'])
        self.assertFalse(result['qualification'] or result['online'])
        with timed.revision(timed.sha(timed.PLAN)):
            model = timed.models.bundle(home/'train.json','fit')
        for k in ('predictions','audits','physical','eligible_pairs','line','chord_observations'):
            self.assertEqual(result[k],model[k])
        self.assertEqual(result['eligible_pairs'],[48]*4)
        self.assertEqual(result['chord_observations'],1344)
        self.assertGreaterEqual(min(result['min_node_separation_mm']),.001)
        self.assertEqual(result['mechanical']['wall_correct'],1920)
        self.assertEqual(result['mechanical']['support_steps'],384*672)
        self.assertLess(result['mechanical']['peak']['pre_um'],50.)
        self.assertEqual(set(model['models']),set(timed.models.optics.NAMES))

    def test_no_preview_substitutions_or_reuse(self):
        plan = timed.read(timed.PLAN)
        self.assertEqual(timed.sha(timed.PLAN),'5ff58c6123ed7f4d3cbf4f6bbe6a235f4dc386dae3aa292aac33ab8ee4eeb558')
        self.assertEqual(plan['jobs'],timed.read(timed.DRY)['jobs'])
        self.assertEqual(plan['preview'],timed.sha(timed.DRY))
        self.assertEqual(plan['jobs'],timed.roster()['jobs'])
        self.assertEqual(plan['inherited'],timed.read(timed.second.PARENT)['protocol'])
        self.assertEqual(plan['protocol']['preflight'],timed.sha(timed.PROOF/'summary.json'))
        for key in ('acquisition_sources','mechanical_sources'):
            for file,digest in plan[key].items():
                self.assertEqual(timed.sha(ROOT/file),digest,file)
        loads = {tuple(r['preload_um']) for r in plan['jobs']}
        self.assertEqual(len(loads),96)
        self.assertEqual({r['seed'] for r in plan['jobs']},set(range(4170000,4170768)))
        for parent in (timed.second.PARENT,timed.second.PLAN):
            self.assertFalse(loads & {tuple(r['preload_um']) for r in timed.read(parent)['jobs']})
        for split,n in zip(timed.models.GROUP,(48,16,32),strict=True):
            ids = timed.acquisition.cohort(plan,split)
            self.assertEqual(len(ids),n)
            for i in ids:
                rows = [r for r in plan['jobs'] if r['family']==i]
                self.assertEqual(len(rows),8)
                self.assertEqual({r['split'] for r in rows},{split})
                self.assertEqual({(r['band_m'],r['offset_mm']) for r in rows},
                                 {(b,s) for b in timed.dev.BANDS for s in (.36,.50)})

    def test_decoder_scoring_and_models_are_bound(self):
        pin = timed.sha(timed.PLAN)
        old = timed.blind.exposure
        for parent in (timed.DRY,timed.second.PLAN):
            with self.assertRaises(ValueError):
                with timed.revision(timed.sha(parent)):
                    self.fail('launched with a different schedule')
        with timed.revision(pin):
            self.assertEqual(timed.models.SPEC,timed.FIT)
            self.assertEqual(timed.read(timed.FIT)['schedule'],pin)
            self.assertEqual(timed.blind.PLAN,timed.PLAN)
            self.assertEqual(timed.audit.PLAN,timed.PLAN)
            self.assertEqual(timed.acquisition.REGISTER,timed.PLAN)
            self.assertIs(timed.blind.exposure,timed.codec.exposure)
            self.assertIs(timed.audit.inspect,timed.inspect)
            for module in (timed.blind,timed.audit,timed.release,timed.stream,timed.cohort,timed.models):
                self.assertEqual(module.PIN,pin)
        self.assertIs(timed.blind.exposure,old)
        self.assertEqual(timed.acquisition.REGISTER,timed.second.PARENT)


if __name__=='__main__':
    unittest.main()
