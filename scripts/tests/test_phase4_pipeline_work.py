"""Test prospective WORK audit rules with small synthetic clocks, no optical import or replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_pipeline_work as trial
from run_phase4_pipeline_work import review


def fixture():
    data = {}
    for s,slot in enumerate(review.SLOTS):
        shots,rows = [],[]
        for i,key in enumerate(review.KEYS):
            tick = review.TICKS[i%3]
            step = 142+271*(i//3)+tick
            stamp = step*.05
            token = f'{9*s+i:064x}'
            guard = dict(ns=5,stamp=stamp,digest='d'*64)
            clock = dict(initial=10,capture=39_999_970,conversion=5,sync=5,binding=5,
                         estimate=60_000_000,final=5,total=100_000_000)
            inner = dict(sensors=30_000_000,original=20_000_000,assisted=10_000_000,wall=60_000_000)
            timing = dict(ns=inner,edge_ms=29.,blade_ms=30.,signature=token)
            pair = dict(serial=i+1,original_pixels=token,equal=dict(rgb=True,depth=True,valid=True))
            shots.append(dict(key=key,pixels=token,stamp=stamp,joints=[0]*6,timing=timing,host_ns=clock,
                              paired=pair,candidate=token,reference=token,verified=True,
                              guard=dict(packed=guard,ordinary=dict(guard,ns=9))))
            rows.append(dict(slot=slot,key=key,index=i//3,tick=tick,step=step,ok=True,compatible=True,
                             material=dict(target_mm=.65 if i//3 == 1 else .25),
                             horizons=dict(paused=True,continuous=True,overrun=False,lag=2)))
        grip = dict(retained=3,min_deep_nodes=2,deepest_mm=2.5)
        support = dict(steps=891,psm1=grip.copy(),psm3=grip.copy())
        data[slot] = dict(rows=rows,measurements=shots,support=support,steps_packed=763,
                          same_usage=True,same_script=True,records=dict(tissue=True,checkpoints=True),
                          agreement=dict(nodes=True,tcp=True,u=True,v=True,rest=True),
                          changes=[dict(stable=True,change_mm=.049) for _ in range(3)])
    return data


class Audit(unittest.TestCase):
    def setUp(self):
        self.current = fixture()
        self.control = deepcopy(self.current)
        self.one = self.current['view_5']
        self.first = self.one['measurements'][0]

    def report(self,component=True):
        return review.summarize(self.current,self.control,component)

    def test_registered_tasks_and_pins(self):
        cfg = trial.read(trial.SPEC)
        self.assertEqual(trial.sha(trial.SPEC),trial.PIN)
        self.assertEqual(cfg['supervisor'],trial.sha(trial.bench.SCHEDULE))
        self.assertEqual(cfg['shutter_protocol'],trial.sha(trial.bench.SPEC))
        self.assertEqual(cfg['previous'],trial.sha(trial.BASELINE/'summary.json'))
        inherited = trial.ROOT/'config/task'/(cfg['paired_control']+'.json')
        self.assertEqual(cfg['baseline_protocol'],trial.sha(inherited))
        for k,v in trial.read(inherited).items():
            if k not in {'id','previous','paired_control','method','equivalence'}:
                self.assertEqual(cfg[k],v)
        self.assertEqual(tuple(cfg['slots']),review.SLOTS)
        self.assertEqual(tuple(cfg['hold_ticks']),review.TICKS)

    def test_sealed_comparison_keeps_pair_count_separate_from_hash(self):
        home = trial.HOME.parent/trial.bench.ID
        result = trial.read(home/'summary.json')
        self.assertEqual(trial.sha(home/'start.json'),trial.receipt.START)
        self.assertEqual(trial.sha(home/'pairs.json'),trial.receipt.PAIRS)
        self.assertEqual(result['pairs'],40)
        self.assertEqual(result['pairs_sha256'],trial.receipt.PAIRS)
        self.assertEqual(result['recovery']['additional_exposures'],0)
        self.assertIsNone(result['recovery']['pid'])
        self.assertEqual(result,trial.receipt.summary(trial.read(home/'pairs.json')))
        self.assertTrue(result['passed'])
        self.assertFalse(result['online_control'] or result['qualification'] or result['motion_authority'])


    def test_live_grasp_and_geometry_do_not_override_the_clock(self):
        home = trial.HOME
        audit = home/'audit'
        result = trial.read(audit/'summary.json')
        lock = trial.read(home/'shadow-lock.json')
        self.assertEqual(trial.sha(audit/'summary.json'),'0f73114b62d202da7bfbc96e48cd0b7af898a7716d37b9b62b463d966bdea685')
        self.assertEqual(trial.sha(home/'start.json'),lock['start'])
        self.assertEqual(trial.sha(home/'finish.json'),lock['capture'])
        self.assertEqual(trial.sha(home/'shadow-lock.json'),trial.read(audit/'start.json')['lock'])
        self.assertEqual(trial.sha(audit/'start.json'),result['start'])
        self.assertEqual(trial.sha(audit/'scores.json'),result['scores'])
        self.assertEqual(trial.read(home/'start.json')['protocol'],trial.read(trial.SPEC))
        data = trial.read(audit/'scores.json')
        old = trial.read(trial.BASELINE/'scores.json')
        metrics = review.summarize(data,old,trial.read(home.parent/trial.bench.ID/'summary.json')['passed'])
        self.assertTrue(all(result[k] == v for k,v in metrics.items()))
        self.assertTrue(result['settled'] and result['equivalent'])
        self.assertEqual((result['matched'],result['spatial'],result['replayed']),(18,18,18))
        self.assertEqual(result['windows']['38']['continuous'],2)
        self.assertEqual(result['windows']['160']['continuous'],6)
        self.assertFalse(result['timely'] or result['passed'] or result['motion_authority'])
        self.assertEqual(result['status'],'FAIL')
        self.assertEqual(result['clocks']['total']['within_100'],0)
        self.assertEqual(result['clocks']['total']['within_200'],18)
        for item in data.values():
            for obs,row in zip(item['measurements'],item['rows'],strict=True):
                ticks = (obs['host_ns']['total']+49_999_999)//50_000_000
                self.assertEqual(len(row['errors_mm']),32)
                worst = max(row['errors_mm'][:16+ticks])
                self.assertEqual(row['horizons']['continuous_mm'],worst)
                self.assertEqual(row['horizons']['continuous'],row['ok'] and worst < .05)


    def test_live_qualification_blocks_both_entry_points_before_loading(self):
        with (patch.object(trial.bench,'supervisor',side_effect=ValueError('still active')) as gate,
              patch.object(trial,'read',side_effect=AssertionError('opened a file too early'))):
            with self.assertRaisesRegex(ValueError,'still active'):
                trial.run('0'*64,[])
            with self.assertRaisesRegex(ValueError,'still active'):
                trial.verify('0'*64,'0'*64)
            self.assertEqual(gate.call_count,2)

    def test_all_observations_including_first(self):
        report = self.report()
        self.assertTrue(report['passed'])
        self.assertEqual(report['clocks']['total']['first_ms'],100.)
        self.assertEqual(report['clocks']['total']['within_100'],18)
        self.assertEqual(report['matched'],18)
        self.assertEqual(report['stable'],6)
        self.assertFalse(any(report[k] for k in ('new_families','motion_authority','online_control',
                                                 'qualification')))
        self.assertFalse(self.report(False)['passed'])

    def test_single_nanosecond_over_includes_extra_drift_step(self):
        ns = self.first['host_ns']
        ns['total'] += 1
        ns['final'] += 1
        with self.assertRaisesRegex(ValueError,'horizon'):
            self.report()
        self.one['rows'][0]['horizons']['lag'] = 3
        r = self.report()
        self.assertFalse(r['passed'])
        self.assertTrue(r['settled'])
        self.assertEqual(r['clocks']['total']['within_100'],17)
        self.assertEqual(r['clocks']['total']['within_200'],18)
        self.assertEqual(r['clocks']['total']['first_ms'],100.000001)

    def test_no_pass_for_unverified_or_changed_capture(self):
        for mutate in (lambda f:f.update(verified=False),lambda f:f.update(joints=[.1]*6),
                       lambda f:f.update(candidate='wrong'),lambda f:f.update(reference='wrong'),
                       lambda f:f['timing'].update(signature=None)):
            data = deepcopy(self.current)
            mutate(data['view_5']['measurements'][0])
            self.assertFalse(review.summarize(data,self.control,True)['passed'])
        self.first['pixels'] = 'f'*64
        self.first['paired']['equal']['valid'] = False
        self.assertEqual(self.report()['matched'],17)
        self.assertFalse(self.report()['passed'])

    def test_missing_or_duplicate_measurement_and_different_guard(self):
        for mutate in (lambda g:g['rows'].pop(),lambda g:g['measurements'].pop(4),
                       lambda g:g['measurements'][1].update(pixels=self.first['pixels']),
                       lambda g:g['measurements'][1]['paired'].update(serial=1),
                       lambda g:g['measurements'][0]['guard']['packed'].update(ns=11),
                       lambda g:g['measurements'][0]['guard']['ordinary'].update(digest='b'*64)):
            data = deepcopy(self.current)
            mutate(data['view_5'])
            with self.assertRaises(ValueError):
                review.summarize(data,self.control,True)

    def test_motion_and_full_horizons_are_required(self):
        for mutate in (lambda g:g.update(same_usage=False),lambda g:g.update(same_script=False),
                       lambda g:g['records'].update(tissue=False),lambda g:g['agreement'].update(tcp=False),
                       lambda g:g['changes'][2].update(change_mm=.05),
                       lambda g:g['rows'][2]['horizons'].update(continuous=False),
                       lambda g:g['rows'][5]['horizons'].update(paused=False),
                       lambda g:g['rows'][3].update(ok=False)):
            data = deepcopy(self.current)
            mutate(data['view_7'])
            self.assertFalse(review.summarize(data,self.control,True)['passed'])
        self.one['rows'][5]['material']['target_mm'] = .499
        self.assertEqual(self.report()['status'],'INCONCLUSIVE')

    def test_guard_speed_does_not_replace_checks(self):
        for m in self.one['measurements'][:3]:
            m['guard']['packed']['ns'] = 9
        self.assertTrue(self.report()['passed'])
        self.one['measurements'][3]['guard']['packed']['ns'] = 9
        self.assertFalse(self.report()['passed'])

    def test_both_jaws_must_retain_two_deep_contacts_even_if_control_matches(self):
        for arm in ('psm1','psm3'):
            for key,bad in (('retained',2),('min_deep_nodes',1),('deepest_mm',2.4999)):
                failed = deepcopy(self.current)
                failed['view_7']['support'][arm][key] = bad
                result = review.summarize(failed,deepcopy(failed),True)
                self.assertFalse(result['passed'])
                self.assertEqual(result['identical_motion'],1)


if __name__ == '__main__':
    unittest.main()
