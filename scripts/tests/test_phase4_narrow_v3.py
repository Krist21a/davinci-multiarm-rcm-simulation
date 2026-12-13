"""Protect the no-exposure preview, fresh timed roster and decoder bindings."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_v3 as timed


class Schedule(unittest.TestCase):
    def test_incomplete_evaluation_stays_unscored(self):
        file = timed.HOME/'stop.json'
        self.assertEqual(timed.sha(file),'4e1a7e120dc32d6d04ff7ebd3bcd95c67d1be40b9effd6aaaf1ab85d8ec4adb7')
        data = timed.read(file)
        self.assertEqual(data['schedule'],timed.sha(timed.PLAN))
        self.assertEqual(data['predecessor'],timed.sha(timed.HOME/'calibration.json'))
        self.assertEqual(data['source'],timed.sha(ROOT/'scripts/analysis/phase4_narrow_eval_stop.py'))
        self.assertFalse(any(data[k] for k in ('complete','predictions','scoring','qualified','online')))
        ids = timed.acquisition.cohort(timed.read(timed.PLAN),'evaluation')
        self.assertEqual(list(data['files']),[f'family_{i:03d}' for i in ids[:17]])
        self.assertEqual(sum(len(d['outcomes']) for d in data['files'].values()),136)
        self.assertEqual(sum(sum(x['shutters'].values()) for x in data['files'].values()),1344)
        self.assertEqual(data['never_started'],120)

    def test_selection_before_development_evaluation(self):
        home = timed.HOME
        self.assertEqual(timed.sha(home/'calibration-receipt.json'),
                         '86422c49f33517ad451ae6f7d545ec3f2c25c0c37526d2f13689a7126e6774e5')
        doc = timed.read(home/'calibration-receipt.json')
        self.assertEqual(doc['result'],timed.sha(home/'calibration.json'))
        self.assertEqual(doc['parent'],timed.sha(home/'train.json'))
        self.assertEqual(doc['mechanical']['episodes'],128)
        self.assertTrue(doc['physical_coverage'] and doc['ready'])
        with timed.revision(timed.sha(timed.PLAN)):
            selected = timed.models.bundle(home/'calibration.json','selected')
        self.assertEqual(selected['models'],timed.read(home/'train.json')['models'])
        self.assertEqual(selected['selection'],doc['selection'])
        self.assertEqual(doc['selection']['variant'],'previous_current')
        self.assertEqual(doc['selection']['limits'],dict(approach=.321,distal=.145))
        self.assertEqual(doc['selection']['line'],timed.read(home/'train.json')['line'])
        for name,alternative in doc['alternatives'].items():
            candidate = selected['candidates'][name]
            self.assertEqual(alternative['settings'],candidate['selection'])
            self.assertEqual(alternative['bands'],candidate['summary']['bands'])
            self.assertEqual(len(candidate['summary']['cases']),128)
            for item in alternative['bands']:
                self.assertTrue(item['passed'])
                self.assertEqual(item['all']['confusion']['PARTIAL']['head']['partial'],16)
                self.assertEqual(item['all']['confusion']['FULL']['target'],16)
        self.assertGreater(doc['alternatives']['previous_current']['margin'],
                           doc['alternatives']['current']['margin'])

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
