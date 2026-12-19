"""Lock the distinction between an optical width, a local shift and a material oracle."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import phase4_endpoint_motion_audit as analysis
import phase4_endpoint_reference as diagnostic
from phase4_endpoint_motion_audit import eye,read,sha,HOME,SLOTS


def example(dx,dy):
    rgb = np.zeros((420,510,3),np.uint8)
    rgb[143+dy:265+dy,148+dx:345+dx] = [220,103,120]
    z = np.full(rgb.shape[:2],.13,np.float32)
    return rgb,z


class EndpointMotion(unittest.TestCase):
    def test_shift_reverses_and_static_repeats(self):
        a,b = example(0,0),example(6,-3)
        p = np.array([160.,159.])
        for dst,offset in ((b,[6,-3]),(a,[0,0])):
            hit = eye.local.track(a,dst,p,'stock',eye.SCALE)
            self.assertTrue(eye.supported(hit))
            self.assertEqual(hit['forward']['uv'],offset)
            self.assertEqual(hit['backward']['uv'],[-x for x in offset])
            self.assertEqual(hit['cycle_hd'],0.)
            for key in ('forward','backward'):
                for name in ('gap','score'):
                    trial = dict(hit,**{key:dict(hit[key],**{name:0.})})
                    self.assertFalse(eye.supported(trial))
            self.assertFalse(eye.supported(dict(hit,valid=False)))

    def test_no_response_from_flat_or_missing_data(self):
        a,b = example(0,0),example(-2,3)
        blank = (np.full_like(a[0],[220,103,120]),a[1])
        p = np.array([160.,159.])
        self.assertIsNone(eye.local.track(blank,b,p,'stock',eye.SCALE))
        self.assertTrue(eye.inspect(a,p)['uniform'])
        self.assertIsNone(eye.inspect(a,np.zeros(2)))
        xyz = np.tile(np.r_[(eye.K[2:]-p)/eye.K[:2],1.]*.13,(4,2,1))
        bad = (a[0],np.zeros_like(a[1]))
        for left,right in ((bad,b),(a,bad)):
            event = eye.pair(left,right,xyz)
            self.assertFalse(any(v['accepted'] for v in event['evidence']))
        for value in (np.zeros_like(xyz),xyz[:2],xyz*np.nan):
            with self.assertRaises(ValueError):
                eye.pair(a,b,value)

    def test_width_has_its_own_thresholds(self):
        for delta,action in ((.12,'in_band'),(-.12,'in_band'),(.121,'would_pull'),(-.121,'overstretch_veto')):
            self.assertEqual(analysis.policy([delta]*3+[np.nan])['action'],action)
        self.assertEqual(analysis.policy([np.nan,np.nan,.5,.5])['action'],'missing')
        self.assertEqual(analysis.policy([-.2,-.2,.2,.2])['action'],'dispersion')
        a = np.zeros((4,2,3))
        a[:,:,2] = .13
        a[:,1,0] = [.007,.009,.017,.019]
        self.assertEqual(np.isfinite(analysis.width(a)).tolist(),[False,True,True,False])
        a[1,0,2] = np.nan
        with self.assertRaises(ValueError):
            analysis.width(a)

    def test_archived_two_ended_comparison(self):
        p = HOME/analysis.ID
        self.assertEqual(sha(p/'summary.json'),'cdfb2fc0897f464accf4db6089c6278365cd10a7a3b4e840a0dff27507e976a5')
        self.assertEqual(sha(p/'lock.json'),'ef5c71199d7cfe5422cadb3fd9ceb1c926281dcb46c606731bc0eb72a82ee4a2')
        self.assertEqual(sha(p/'start.json'),'a9451f44ad348a2d533681b146000e97240b94e7f71293c972d7347a1b688072')
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'start.json'),analysis.plan())
        rows = read(p/'scores.json')
        result = analysis.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(result,lock=sha(p/'lock.json'),
                         parent=analysis.PIN,scores=sha(p/'scores.json')))
        self.assertEqual((result['observations'],result['controls']),(28,56))
        self.assertFalse(result['new_trials'] or result['authority'] or result['qualification'])
        self.assertFalse(any(result['retain'].values()))
        scores = result['widths']
        self.assertEqual([scores['inward'][k]['correct'] for k in analysis.METHODS],[0,3,3])
        self.assertEqual([scores['loaded'][k]['correct'] for k in analysis.METHODS],[11,9,5])
        self.assertEqual([scores['loaded'][k]['missed'] for k in analysis.METHODS],[5,5,5])
        self.assertEqual([scores['loaded'][k]['false_pull'] for k in analysis.METHODS],[0,2,2])
        self.assertEqual([scores['static'][k]['correct'] for k in analysis.METHODS],[4,4,4])
        for side,col in (('left','1'),('right','14')):
            m = result['rays'][side][col]
            self.assertLess(m['native_px'],m['baseline_px'])
        rows[SLOTS[1]][0]['loaded']['native']['action'] = 'would_pull'
        with self.assertRaises(ValueError):
            analysis.summarize(rows)

    def test_wrong_temporal_pair_is_not_a_repeat(self):
        rows = read(HOME/analysis.ID/'scores.json')
        rows[SLOTS[0]][-1]['ticks'] = [382,382]
        with self.assertRaises(ValueError):
            analysis.summarize(rows)

    def test_no_single_change_restores_the_loaded_decisions(self):
        p = HOME/diagnostic.ID
        self.assertEqual(sha(p/'summary.json'),'9c8c2185926c5db4000724156449d3c824d47cd808a9ae104350791e13c3681c')
        self.assertEqual(sha(p/'start.json'),'e05ddb051d610e6dcded979a32a40666886b9f0124eef32ca30e1a57a82f7c8e')
        self.assertEqual(read(p/'start.json'),diagnostic.plan())
        rows = read(p/'scores.json')
        result = diagnostic.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(result,parent=diagnostic.PIN,
                         scores=sha(p/'scores.json'),protocol=sha(p/'start.json')))
        self.assertFalse(result['new_trials'] or result['authority'] or result['qualification'])
        centres = result['centres']
        self.assertEqual(centres['1']['possible'],80)
        self.assertEqual(centres['1']['metal'],40)
        self.assertEqual(centres['1']['same_column'],0)
        self.assertEqual(centres['14']['face'],80)
        self.assertEqual(centres['14']['same_column'],80)
        self.assertGreater(centres['1']['pixel_range'][0],centres['14']['pixel_range'][2])
        for key,counts in (('original',[11,9,14,13]),('ideal',[11,10,16,16])):
            self.assertEqual([result['scores'][key][v]['correct'] for v in diagnostic.CHANGES],counts)
        self.assertTrue(all(frame['prior'][key]['action']=='in_band'
                        for order in rows.values() for frame in order[:1] for key in diagnostic.ANCHORS))
        rows[SLOTS[-1]][0]['points'][0]['nearest'] = [14,0]
        with self.assertRaises(ValueError):
            diagnostic.summarize(rows)


if __name__=='__main__':
    unittest.main()
