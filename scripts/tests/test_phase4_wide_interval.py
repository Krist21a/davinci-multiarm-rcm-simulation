"""Preserve all refusals and the distinction between metrology and motion."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_interval_score as audit
from phase4_wide_interval_replay import original,angle,read,sha
from phase4_wide_interval_score import replay

HOME = ROOT/'validation/task'


class WideStudies(unittest.TestCase):
    def evidence(self,study):
        directory = HOME/study.ID
        plan,lock,scores,summary = [read(directory/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(lock['start'],sha(directory/'start.json'))
        self.assertEqual(summary['lock'],sha(directory/'lock.json'))
        self.assertEqual(summary['scores'],sha(directory/'scores.json'))
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_families'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        return directory,plan,lock,scores,summary

    def test_response_keeps_depth_and_ignores_narrow(self):
        rgb = np.full((960,1280,3),100,np.uint8)
        z = np.full(rgb.shape[:2],.13,np.float32)
        z[0,:3] = [.10,.17,0.]
        rgb[1,0] = [255,0,0]
        rgb.flags.writeable = z.flags.writeable = False
        for gain in (.6,1.):
            lens = original.Lens(dict(gain=gain,saturation=1.,falloff=0.))
            color,depth = lens.sample((rgb,z),object())
            self.assertIs(depth,z)
            np.testing.assert_array_equal(color,np.rint(rgb*gain))
        lens = original.Lens(dict(gain=1.,saturation=.5,falloff=100.))
        color,depth = lens.sample((rgb,z),None)
        self.assertIs(depth,z)
        self.assertEqual(list(color[0,:4,0]),[134,69,27,100])
        np.testing.assert_array_equal(color[1,0],[166,38,38])
        np.testing.assert_array_equal(color,lens.sample((rgb,z),object())[0])
        with self.assertRaises(ValueError):
            original.Lens(dict(gain=1.,saturation=.5,falloff=-1.))

    def test_original_stop_is_absorbing(self):
        directory,plan,lock,scores,summary = self.evidence(original)
        self.assertEqual(sha(directory/'summary.json'),
                         '7b2e7a38cbf8310b4992c32175f56e024569d9708f82920391d21afd75a587ea')
        self.assertEqual(list(lock['files']),[name+'.json' for name in plan['slots']])
        self.assertEqual(plan['settings'],original.SETTINGS)
        self.assertEqual([s['setting'] for s in scores],original.SETTINGS)
        self.assertEqual(len(scores),36)
        stops = Counter()
        for result in scores:
            n = 8
            for i,stage in enumerate(result['stages']):
                self.assertEqual(stage['n'],n)
                self.assertEqual(stage['accepted']+sum(stage['errors'].values()),n)
                n = stage['accepted']
                if i:
                    stops.update(stage['errors'])
            self.assertFalse(result['passed'] or result['below'] or result['late'])
        self.assertEqual(dict(stops),summary['post_refusals'])
        self.assertEqual(sum(s['calls'] for s in scores),322)
        self.assertEqual(summary['counts'],[288,34,0,0,0])
        self.assertEqual(summary['eligible'],[])

    def test_held_pilots_and_monotonicity(self):
        root = HOME/replay.ID
        plan = read(root/'start.json')
        expected = read(root/'calibration.json')
        model = replay.calibrate(plan)
        self.assertEqual(model['counts'],[5,5,4,5])
        self.assertTrue(model['usable'])
        for key in ('x','y','fold_rms_mm','rms_mm'):
            np.testing.assert_allclose(model[key],expected[key],atol=1.e-6)
        slopes = np.diff(model['y'])/np.diff(model['x'])
        self.assertTrue(np.all((.099999<=slopes)&(slopes<=.700001)))
        for key,errors in model['errors_mm'].items():
            self.assertAlmostEqual(model['radii_mm'][key],plan['camera']['limits'][key]+max(errors))
        self.assertGreater(2*model['radii_mm']['distal'],.50)
        samples = read(replay.CAL)['samples']
        with self.assertRaises(angle.Unreadable):
            angle.fit([samples[0][:3],*samples[1:]],model['gradient'])

    def test_refuse_stale_inconsistent_and_incomplete(self):
        root = HOME/replay.ID
        axis,model = read(replay.SCALE)['axis'],read(root/'calibration.json')
        seq = next(iter(read(root/'predictions.json')['triplet'].values()))
        first,now = [seq[k]['call'] for k in replay.KEYS[:2]]
        def status(packet):
            return replay.predict_pair(first,packet,model,axis)['status']
        self.assertEqual(status(first),'REFERENCE')
        self.assertEqual(status(now),'MEASURED')
        self.assertEqual(status(deepcopy(first)),'UNKNOWN')
        self.assertEqual(status(dict(now,late=True)),'BAD_PACKET')
        self.assertEqual(status(dict(now,result=dict(now['result'],bound=False))),'BAD_PACKET')
        self.assertEqual(status(seq[replay.KEYS[1]]['adverse']),'UNKNOWN')
        self.assertEqual(replay.predict_pair(first,now,dict(model,usable=False),axis)['status'],
                         'CALIBRATION_REFUSED')
        for location,key,value in [('axis','x',axis['x']+1.),('axis','angle',axis['angle']+.1),
                                   ('bank','length_mm',1.),('bank','offset_mm',.451),
                                   ('bank','margin_mm',2.),('bank','wall',4),('bank','background',5),
                                   ('bank','lip_px',5.),('bank','gap_px',0.)]:
            packet = deepcopy(now)
            data = packet['result']['measurement']
            (data if location=='axis' else data['banks'][0])[key] = value
            self.assertEqual(status(packet),'UNKNOWN',key)
        model['y'][3] = model['y'][2]
        self.assertEqual(status(now),'UNKNOWN')

    def test_strict_terminal_and_missing_error(self):
        for lo,hi,allowed in [(8.5,9.,False),(10.,10.5,False),(8.75,9.25,True),(8.75,9.251,False)]:
            value = dict(status='MEASURED',mm=(lo+hi)/2,interval_mm=[lo,hi])
            self.assertEqual(replay.terminal(value),allowed)
        value = dict(status='MEASURED',mm=8.5,interval_mm=[7.9,9.])
        self.assertFalse(audit.point(value,8,[8.5],7.)['interval_ok'])
        self.assertFalse(audit.point(value,9,[8.5],8.5)['accurate'])
        for value,target in ((dict(status='UNKNOWN'),3),(value,None)):
            point = audit.point(value,target,[],0.)
            self.assertIsNone(point['error_mm'])
            self.assertIsNone(point['disagreement_mm'])
            self.assertFalse(point['interval_ok'] or point['accurate'] or point['covered'])

    def test_recompute_sealed_readings_and_counts(self):
        root,plan,lock,scores,summary = self.evidence(replay)
        receipt = read(root/'score_receipt.json')
        self.assertEqual(receipt['source'],sha(Path(replay.__file__)))
        self.assertEqual(receipt['script'],sha(Path(audit.__file__)))
        self.assertEqual(receipt['summary'],sha(root/'summary.json'))
        self.assertEqual(receipt['predictions'],audit.PIN)
        self.assertEqual(summary['lock'],audit.PIN)
        for k in ('predictions','calibration'):
            self.assertEqual(lock[k],sha(root/(k+'.json')))
        model,axis = read(root/'calibration.json'),read(replay.SCALE)['axis']
        predictions = read(root/'predictions.json')
        self.assertEqual(list(predictions['triplet']),plan['slots'])
        self.assertEqual(list(predictions['recent']),plan['control_slots'])
        for name,sequence in predictions['triplet'].items():
            first = sequence[replay.KEYS[0]]['call']
            for pair,score in zip(sequence.values(),scores['triplet'][name],strict=True):
                self.assertEqual(pair['value'],replay.predict_pair(first,pair['call'],model,axis))
                self.assertEqual(pair['value'],score['value'])
                self.assertEqual(pair['call']['result']['digest'],score['digest'])
                self.assertEqual(replay.terminal(pair['value']),score['window'])
                self.assertEqual(pair['adverse']['result']['surface'],'UNKNOWN')
        for name,item in read(replay.SECOND/'predictions.json')['fixed'].items():
            pair = [item['frames'][key]['image'] for key in replay.NEW]
            self.assertEqual(replay.predict_pair(*pair,model,axis),predictions['recent'][name])
            self.assertEqual(predictions['recent'][name],scores['recent'][name]['value'])
        stats = replay.summarize(scores['triplet'],scores['recent'],model)
        for k,v in stats.items():
            self.assertEqual(v,summary[k],k)
        self.assertEqual([stats[k] for k in ('intact','gap','adverse','accurate','covered','intervals',
                                             'terminal_windows','partial_windows','recent')],
                         [8,32,40,25,25,21,0,0,3])
        self.assertFalse(stats['passed'] or stats['original_read_accepted'])


if __name__=='__main__':
    unittest.main()
