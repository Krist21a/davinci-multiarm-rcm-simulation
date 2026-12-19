"""Ray support, continuity and exposure identity are mandatory for the strip comparison."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','analysis','vision','learn')]
import phase4_visible_strip_audit as study
from phase4_visible_strip_audit import eye,read,sha


class VisibleStrip(unittest.TestCase):
    def test_unique_visible_sequence(self):
        labels = np.zeros(eye.T.size,int)
        labels[30:40] = 2
        labels[40:81] = 1
        labels[81:96] = 3
        valid = np.ones(eye.T.size,bool)
        self.assertEqual(eye.bounds(labels,valid),(-24.5,16.5))
        for k in (39,41,60,81):
            blank = valid.copy()
            blank[k] = False
            self.assertIsNone(eye.bounds(labels,blank))
            damaged = labels.copy()
            damaged[k] = 0
            self.assertIsNone(eye.bounds(damaged,valid))
        labels[98:104] = 2
        labels[104:119] = 1
        labels[119:] = 3
        self.assertIsNone(eye.bounds(labels,valid))

    def test_reprojection_is_reversible(self):
        for t in (.15,.45,.81):
            for a,b in [((.105,.145),(.13,.122)),((.12,.106),(.16,.12))]:
                f = eye.transfer(t,a,b)
                self.assertAlmostEqual(eye.transfer(f,b,a),t)
                self.assertAlmostEqual(eye.transfer(t,a,a),t)
                # Normalized 3-D distance along the two corresponding planar segments.
                self.assertAlmostEqual(t*a[0]/((1.-t)*a[1]+t*a[0]),f*b[0]/((1.-f)*b[1]+f*b[0]))
        with self.assertRaises(ValueError):
            eye.transfer(.3,(.12,.13),(0.,.14))

    def test_new_ray_requires_both_edges(self):
        centre = np.array([91.,89.])
        tangent = np.array([0.,1.])
        rgb = np.zeros((196,196,3),np.uint8)
        rgb[50:66] = [156,61,76]
        rgb[66:110] = [224,107,122]
        rgb[110:145] = [70,72,95]
        depth = np.full(rgb.shape[:2],.13,np.float32)
        frame = rgb,depth,depth>0
        s = eye.section(frame,centre,tangent)
        self.assertEqual(s,dict(start=-23.5,end=20.5,support=5))
        np.testing.assert_allclose(eye.plane(frame,centre,tangent,s),[.13,.13],atol=1.e-7)
        for a,b in ((50,66),(110,145),(90,93)):
            bad = rgb.copy()
            bad[a:b] = 0
            self.assertIsNone(eye.section((bad,*frame[1:]),centre,tangent))
        one = frame[2].copy()
        one[93,91] = False
        self.assertIsNone(eye.section((rgb,depth,one),centre,tangent))

    def test_current_outer_and_nonoptical_channels_rejected(self):
        f = dict(axes=np.eye(2,3))
        for i in range(2):
            f.update({k+'_'+str(i):np.ones((4,2,3)) for k in eye.FIELDS})
        for data in (f,dict(f,slot=np.array(3))):
            with np.load(BytesIO(self.packet(data)),allow_pickle=False) as raw,patch.object(
                    eye.jaw,'inspect',side_effect=['a','b']),self.assertRaises(ValueError):
                eye.evaluate(raw)

    @staticmethod
    def packet(d):
        buf = BytesIO()
        np.savez(buf,**d)
        return buf.getvalue()

    def test_chord_first_normalization(self):
        import phase4_visible_strip_order as order
        fields = {k:{'id':i} for i,k in enumerate(order.ORDER)}
        item = dict(outputs=[dict(methods=fields)])
        fixed = order.normalize(item)
        self.assertEqual(fixed,item)
        self.assertEqual(tuple(fixed['outputs'][0]['methods']),eye.METHODS)
        self.assertEqual(tuple(item['outputs'][0]['methods']),order.ORDER)
        with self.assertRaises(ValueError):
            order.normalize(fixed)
        fields.pop('translation_transverse')
        with self.assertRaises(ValueError):
            order.normalize(item)

    def test_reconstruct_including_failures(self):
        import phase4_visible_strip_order as order
        p = study.HOME/study.ID
        self.assertEqual(sha(p/'start.json'),'0ef13f1ce5b0b90e9d4811f47b9d473ddb59fd2e35bcd163a94d6f6ebe1b8d8b')
        self.assertEqual(sha(p/'lock.json'),order.PIN)
        self.assertEqual(sha(p/'order.json'),'398b0928f50473457b8f513fce438a665e735695460a9f7fc9bd7065f4c69b4f')
        self.assertEqual(sha(p/'summary.json'),'7a68ef109a171d2fbb52ae307eca41dada7550ec4c09f1f7313eccdc63d42cbd')
        spec = study.plan()
        self.assertEqual(read(p/'start.json'),spec)
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertEqual(read(p/'order.json'),order.spec())
        rows = read(p/'scores.json')
        s = study.summarize(rows,spec)
        self.assertEqual(dict(s,lock=order.PIN,order=sha(p/'order.json'),scores=sha(p/'scores.json')),
                         read(p/'summary.json'))
        self.assertEqual([s[k] for k in ('attempts','reached','n','negatives')],[48,47,365,730])
        self.assertEqual(s['sections']['stops']['metrics']['fraction_transverse']['correct'],7)
        self.assertEqual(s['sections']['active']['metrics']['fraction_transverse']['new_risks'],5)
        self.assertFalse(s['authority'] or s['new_trials'] or s['qualification'] or s['eligible'])
        rows[study.EXTRA][study.SLOTS[2]]['frames'].pop()
        with self.assertRaisesRegex(ValueError,'missing observation'):
            study.summarize(rows,spec)


if __name__=='__main__':
    unittest.main()
