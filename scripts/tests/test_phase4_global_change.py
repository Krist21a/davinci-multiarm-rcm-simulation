"""Optical sum, signed direction, missing features and repeated material histories."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import phase4_global_change_audit as audit
from phase4_global_change_audit import eye,HOME,read,sha


def motion(left,right):
    return {side:{k:dict(mm=v) for k in ('texture','outline')}
            for side,v in zip(('left','right'),(left,right),strict=True)}


class GlobalChange(unittest.TestCase):
    def test_symmetric_contraction_and_common_translation(self):
        for a,b,state in ((.10,.10,'inward'),(-.08,-.08,'outward'),(-.45,.45,'quiet'),(.12,0.,'quiet')):
            row = eye.estimate(0.,a,motion(a,b))
            for value in row.values():
                self.assertAlmostEqual(value['mm'],a+b)
                self.assertEqual(value['state'],state)
        row = eye.estimate(-.1,.25,motion(.35,0.))
        self.assertAlmostEqual(row['jaw_texture']['mm'],.35)

    def test_unknown_is_not_zero_and_no_one_sided_fallback(self):
        wide = motion(.3,.2)
        m = eye.estimate(None,.1,wide)
        self.assertIsNone(m['jaw_texture']['mm'])
        self.assertIsNone(m['agreement']['bounds'])
        self.assertEqual(m['wide_texture']['state'],'inward')
        wide['right']['texture']['mm'] = None
        m = eye.estimate(0.,.3,wide)
        self.assertEqual(m['agreement']['state'],'unresolved')
        self.assertIsNone(m['jaw_texture']['mm'])
        wide = motion(.05,0.)
        m = eye.estimate(0.,.21,wide)
        self.assertIsNone(m['agreement']['mm'])
        self.assertEqual(m['agreement']['bounds'],[.05,.21])
        with self.assertRaises(ValueError):
            eye.estimate(0.,float('nan'),wide)

    def test_separate_change_from_absolute_and_detect_tamper(self):
        def target(action,mm):
            return {k:dict(action=action,mm=mm) for k in ('left','right','full')}
        row = dict(results=eye.estimate(0.,0.,motion(0.,0.)),missing=4,ms=206.,history='duplicate',
                   absolute=target('overstretch_veto',-.18),relative=target('in_band',0.))
        rows = [dict(frames=[row,deepcopy(row)],unpaired=['hd'])]
        r = audit.stats(rows)
        self.assertEqual((r['unique'],r['comparisons'],r['hd_only'],r['within_200_ms']),(1,2,1,0))
        self.assertEqual(r['origin_changes_class'],2)
        self.assertEqual(r['relative']['jaw_texture']['correct'],2)
        self.assertEqual(r['absolute']['jaw_texture']['false_quiet'],2)
        row['results']['agreement']['mm'] = .05
        with self.assertRaisesRegex(ValueError,'changed agreement'):
            audit.stats(rows)

    def test_cotimed_schedule_and_missing_images(self):
        name = 'probe_0_0'
        files = {name+'/'+k+'.npz':'a' for k in ('field_reference','field_1','second_park',
                                                     'recovery_0','recovery_1')}
        x = audit.schedule('history',files,name)
        self.assertEqual(x['unpaired'],['recovery_1'])
        self.assertEqual(x['pairs'],[['second_park','field_reference'],['recovery_0','field_1']])
        files.pop(name+'/field_1.npz')
        with self.assertRaisesRegex(ValueError,'unpaired'):
            audit.schedule('history',files,name)

    def test_eight_sealed_cohorts_and_summary(self):
        p = HOME/audit.ID
        self.assertEqual(sha(p/'summary.json'),'93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6')
        self.assertEqual(sha(p/'lock.json'),'7d23297ec1a6c74197752db01eb312c7c40e33b54b63bcb80c5d2cff1c6f97f6')
        self.assertEqual(sha(p/'third/lock.json'),'df742be4a5da3edde7b3a923b430ac83542e947b12e2899b5dc1c722d853bff8')
        self.assertEqual(read(p/'start.json'),audit.plan())
        self.assertEqual(read(p/'third/start.json'),audit.plan('0d43596af1c4249abc36f5171eaf872d2a88577f51448d103e0909d993e486c9'))
        for folder in (p,p/'third'):
            self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        scores = read(p/'scores.json')
        summary = audit.summarize(scores)
        self.assertEqual(dict(summary,lock=sha(p/'lock.json'),third=sha(p/'third/lock.json'),
                              scores=sha(p/'scores.json')),read(p/'summary.json'))
        t = summary['total']
        self.assertEqual((t['slots'],t['comparisons'],t['hd_only'],t['negatives']),(32,104,21,416))
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['autonomous_completions'])
        for batch,cases in scores.items():
            config = read((p/'third' if batch==audit.NEW else p)/'start.json')
            for name,x in cases.items():
                self.assertEqual(len(x['images']),1+2*(len(x['frames'])+1))
                self.assertEqual(len(x['images']),len(set(x['images'])))
                self.assertEqual(len(config['frames'][batch][name]['pairs']),len(x['frames'])+1)
                self.assertEqual(x['origin'],463 if batch==audit.NEW else 353)
        scores.pop(audit.NEW)
        with self.assertRaisesRegex(ValueError,'missing cohort'):
            audit.summarize(scores)
