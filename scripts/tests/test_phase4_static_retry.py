"""Fresh-image confirmation never changes the previous controller's action or authority."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_static_retry_audit as audit
from phase4_static_retry_audit import HOME,ID,ROOT,ORDERS,SLOTS,eye,run,trial,sha,read


def packet(i):
    statuses = dict(selected='missing',initial='missing',anchored='missing',cross='missing',
                    tracked='in_band',surface='would_pull')
    base = dict(cause='surface_conflict',authority=False,accepted=False,ids=['old','image'+str(i)],
                previous=dict(action='missing'),branches={k:dict(action=v) for k,v in statuses.items()})
    return dict(hd='hd'+str(i),wide='wide'+str(i),anchors=['ref','park','lo','confirmed','wide'],
                joint=True,center=True,stationary=True,original=base,authority=False)


class StaticRetry(unittest.TestCase):
    def test_no_recheck_after_veto_or_movement(self):
        items = [packet(i) for i in range(3)]
        v = eye.compare(items[0],items[1:])
        self.assertTrue(v['recheck'])
        self.assertFalse(v['authority'] or v['original'])
        for i in range(3):
            for key in ('joint','center'):
                changed = deepcopy(items)
                changed[i].update(stationary=False,**{key:False})
                self.assertFalse(eye.compare(changed[0],changed[1:])['recheck'])
            for action in ('dispersion','overstretch_veto','would_pull'):
                for k in ('tracked','anchored','initial','cross','selected'):
                    changed = deepcopy(items)
                    changed[i]['original']['branches'][k]['action'] = action
                    self.assertFalse(eye.compare(changed[0],changed[1:])['recheck'])
                changed = deepcopy(items)
                changed[i]['original']['previous']['action'] = action
                self.assertFalse(eye.compare(changed[0],changed[1:])['recheck'])

    def test_required_fresh_pairs(self):
        first,a,b = [packet(i) for i in range(3)]
        for shots in ([],[a],[a,b,a],[first,b],[b,b],[a,dict(b,wide=a['wide'])],
                      [a,dict(b,anchors=['other',*a['anchors'][1:]])],[a,dict(b,authority=True)],
                      [a,dict(b,original=a['original'])],[a,dict(b,center=False)]):
            with self.assertRaises(ValueError):
                eye.compare(first,shots)
        with self.assertRaises(ValueError):
            trial.extra_names(3)
        self.assertEqual(len({n for i in range(3) for pair in trial.extra_names(i) for n in pair}),12)

    def test_registration(self):
        self.assertEqual(sha(run.SPEC),run.PIN)
        cfg = read(run.SPEC)
        self.assertEqual(cfg['orders'],list(ORDERS))
        self.assertEqual(cfg['slots'],list(SLOTS))
        self.assertEqual(cfg['offsets'],list(trial.OFFSETS))
        self.assertEqual(cfg['targets_mm'],[[0,.15],[0,-.15]])
        self.assertFalse(cfg['authority'] or cfg['qualification'] or cfg['independent_trials'])
        for k,s in cfg['parents'].items():
            self.assertEqual(sha(HOME/k/'summary.json'),s)


class RecordedRetry(unittest.TestCase):
    def test_first_attempt_and_isolation(self):
        import phase4_static_retry_review as review
        first = HOME/run.failed.ID
        spec = read(run.SPEC)
        self.assertEqual(sha(first/'lock.json'),spec['interruption'])
        self.assertEqual(read(first/'outcomes.json'),dict.fromkeys(SLOTS,'rejected'))
        self.assertEqual(read(HOME/ID/'outcomes.json'),dict.fromkeys(SLOTS,'completed'))
        self.assertEqual(sha(HOME/ID/'review/start.json'),review.PIN)
        record = read(HOME/ID/'review_v2/start.json')
        self.assertEqual(record['adapter'],sha(Path(review.__file__)))
        self.assertEqual(record['precheck'],review.PIN)
        self.assertEqual(record['config'],spec)
        self.assertIs(trial.first.origin_frames,audit.previous.trial.origin_frames)
        self.assertTrue(all(sha(ROOT/k)==h for k,h in record['inputs'].items()))
        self.assertEqual(record['physical'],sha(HOME/ID/'lock.json'))

    def test_optical_both_directions(self):
        p = HOME/ID/'review_v2'
        data = read(p/'scores.json')
        spec = read(p/'start.json')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        original = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'a0ac415213ad1ff96d751547329adfa587dca87d526c6a9a3580c58779642849')
        self.assertEqual(original,dict(audit.summarize(data,spec['radii']),physical=spec['physical'],
                         scores=sha(p/'scores.json'),lock=sha(p/'lock.json')))
        self.assertEqual([original[k] for k in ('steps','matched','same_rgb_pairs','fresh_pairs')],[1054,2,12,12])
        self.assertEqual(original['motion']['methods']['recheck']['yes'],1)
        self.assertFalse(original['screen_passed'] or original['authority'])
        row = data[SLOTS[0]]['rows'][0]
        row['shots'][1]['peaks']['bracket'] = not row['shots'][1]['peaks']['bracket']
        with self.assertRaises(ValueError):
            audit.summarize(data,spec['radii'])

    def test_path_matters(self):
        import phase4_stationarity_transfer as transfer
        self.assertEqual(transfer.category(.01,.01),'fixed')
        self.assertEqual(transfer.category(.01,.15),'returned')
        self.assertEqual(transfer.category(.075,.15),'moved')
        for bad in ((.15,.01),(-.02,.15),(0.,float('nan'))):
            with self.assertRaises(ValueError):
                transfer.category(*bad)
        p = HOME/transfer.ID
        start = read(p/'start.json')
        data = read(p/'scores.json')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(start['parents'],transfer.PINS)
        self.assertTrue(all(sha(ROOT/k)==h for k,h in start['inputs'].items()))
        self.assertTrue(all(sha(HOME/k/'summary.json')==h for k,h in transfer.PINS.items()))
        result = transfer.summarize(data,start)
        self.assertEqual(sha(p/'summary.json'),'ab3ad65a70a9d79bc2a0f3f05ea17e71122a7e864d9bcfa40af863462c9a3fc3')
        self.assertEqual(read(p/'summary.json'),dict(result,scores=sha(p/'scores.json'),lock=sha(p/'lock.json')))
        total = result['totals']
        self.assertEqual([total[k] for k in ('n','unique_pairs','distinct_paths')],[104,88,68])
        self.assertEqual([total[k]['bracket'] for k in ('fixed','moved','returned')],[29,0,7])
        self.assertEqual(result['candidate'],dict(center=False,bracket=True))
        self.assertFalse(result['authority'] or result['independent_trials'])
        item = next(iter(next(iter(data.values())).values()))[0]
        item['state'] = 'fixed' if item['state']!='fixed' else 'moved'
        with self.assertRaises(ValueError):
            transfer.summarize(data,start)


if __name__=='__main__':
    unittest.main()
