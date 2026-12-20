"""Cross-check the two archived screens and reject invalid terminal evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_rim_transfer_audit as audit
from phase4_rim_transfer_audit import prior,ROOT,HOME,read,sha,transfer

KEY = 'phase4_passive_resume_v1/probe_2_0/fifth'


class TransferTests(unittest.TestCase):
    def archive(self,module,pin):
        p = HOME/module.ID
        cfg,summary,rows = [read(p/(k+'.json')) for k in ('start','summary','scores')]
        self.assertEqual(sha(p/'summary.json'),pin)
        self.assertEqual(summary['scores'],sha(p/'scores.json'))
        self.assertEqual(summary['lock'],sha(p/'lock.json'))
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for key,digest in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/key),digest)
        report = module.summarize(rows,cfg)
        self.assertEqual(report,{k:summary[k] for k in report})
        self.assertFalse(summary['authority'] or summary['new_trials'] or summary['qualification'])
        return cfg,summary,rows

    def test_fixed_face_alone_is_not_an_endpoint(self):
        cfg,s,rows = self.archive(prior,audit.PIN)
        self.assertEqual((s['shots'],s['checks'],s['prior_fields']),(60,1020,408))
        i = cfg['fields'].index([.70,'p00'])
        self.assertEqual(s['report']['partial'][i]['original'],3)
        raw = rows[KEY]['rows']
        self.assertEqual(raw[prior.PRIMARY]['aperture']['reason'],prior.worker.VETO)
        self.assertEqual(raw[i]['stage'],'revised:BELOW_CERT')
        self.assertLess(raw[i]['original']['interval'][1],9.)
        raw[i]['aperture']['accepted'] = True
        with self.assertRaises(Exception):
            prior.summarize(rows,cfg)

    def test_transfer_uses_only_preterminal_calibration(self):
        cfg,s,rows = self.archive(audit,'4d665cf06c3bdb9d30f6765d500dac7ec674a6440bb7181644004df0b66e0309')
        self.assertEqual((s['shots'],s['selected'],s['departures']),(97,'rim',27))
        self.assertEqual([s['methods'][m]['covered'] for m in audit.MODES],[45,45,45,47,47])
        self.assertEqual([s['methods'][m]['agree'] for m in audit.MODES],[41,41,41,43,43])
        self.assertTrue(all(not v['partial'] and not v['earlier'] for v in s['methods'].values()))
        self.assertEqual([sum(v['group']==k for v in rows.values()) for k in ('full','partial','earlier')],
                         [47,5,45])
        self.assertEqual(cfg['calibration'],audit.calibration())
        for mode in ('baseline','response','rim_only'):
            self.assertIsNone(audit.choose(rows[KEY],mode))
        self.assertAlmostEqual(audit.choose(rows[KEY],'rim')['mm'],8.927707,places=5)
        cfg['calibration']['widths'][0] += .1
        with self.assertRaises(Exception):
            audit.summarize(rows,cfg)

    def test_both_native_faces_and_all_folds_required(self):
        shot = read(HOME/audit.ID/'scores.json')[KEY]
        for field in ('missing','wall','calibration','fold','original','displacement','aperture'):
            t = deepcopy(shot)
            proof = t['rows'][1]['rim']
            if field=='missing':
                t['front']['banks'].pop()
            elif field=='wall':
                t['front']['banks'][1]['lip_px'] += 2.
            elif field=='calibration':
                proof['measured']['banks_mm'][0] += .1
            elif field=='fold':
                proof['measured']['fold_mm'][2] = 10.
            elif field=='original':
                proof['original']['status'] = 'BELOW_CERT'
            elif field=='displacement':
                proof['delta_px'] = 1.01
            else:
                t['rows'][1]['aperture']['blocked'] = [[250,265]]
            with self.subTest(field=field),self.assertRaises(Exception):
                audit.choose(t,'rim')
        with self.assertRaises(ValueError):
            transfer.measure(shot['front']['banks'],dict(transfer.projection.CAL,gradient=0.))


if __name__=='__main__':
    unittest.main()
