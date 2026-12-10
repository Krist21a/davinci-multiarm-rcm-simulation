from pathlib import Path
import sys, unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
import s2u3b_protocol as cfg
from s2u3b_uncertainty_conformal_v5 import FEATURES, Optical, certificate, issue, observation, order, scale, vector


class CertificateAndScaleTests(unittest.TestCase):
    def test_registered_certificate_examples(self):
        self.assertNotEqual(certificate(8.49,8.99,True,True),'TARGET_CERT')
        self.assertEqual(certificate(8.51,9.01,True,True),'TARGET_CERT')
        self.assertEqual(certificate(9.99,10.49,True,True),'TARGET_CERT')
        self.assertNotEqual(certificate(10.01,10.51,True,True),'TARGET_CERT')
        self.assertNotEqual(certificate(9.,9.51,True,True),'TARGET_CERT')

    def test_strict_endpoints_missing_evidence_and_nan(self):
        self.assertNotEqual(certificate(8.5,9.,True,True),'TARGET_CERT')
        self.assertNotEqual(certificate(10.,10.5,True,True),'TARGET_CERT')
        self.assertNotEqual(certificate(9.,9.4,True,False),'TARGET_CERT')
        self.assertNotEqual(certificate(9.,9.4,False,True),'TARGET_CERT')
        self.assertEqual(certificate(float('nan'),9.4,True,True),'UNKNOWN')
        self.assertEqual(certificate(9.,float('nan'),True,True),'UNKNOWN')

    def test_order_statistic_support_threshold(self):
        self.assertIsNone(order(range(18))['q'])
        self.assertEqual(order(range(19)),{'n':19,'k':19,'q':18})

    def test_closed_optical_vector_and_scale_floor(self):
        opt=Optical(*([.5]*15))
        np.testing.assert_array_equal(vector(opt,None)[-2:],[0,0])
        np.testing.assert_allclose(vector(opt,.4)[-2:],[1,.4],rtol=0,atol=0)
        base={n:.5 for n in Optical.__dataclass_fields__}
        for extra in ('label_prefix_mm','guide_band','closures','sigma'):
            with self.assertRaises(TypeError):
                Optical(**base,**{extra:1})
        head={'features':FEATURES,'mean':[0.]*17,'std':[1.]*17,'weights':[0.]*17+[-1000.]}
        self.assertGreaterEqual(scale(head,vector(opt)),.05)

    def test_dual_conflict_and_uncut_have_no_numeric_window(self):
        opt=Optical(*([.5]*15))
        primary={'uncut':False,'mm':10.,'optical':opt,'reason':None}
        secondary={'uncut':False,'mm':10.81,'optical':opt,'reason':None}
        conflict=observation(primary,secondary)
        self.assertEqual(conflict['reason'],'dual_view_conflict')
        self.assertIsNone(conflict['mm'])
        self.assertIsNone(conflict['phi'])
        out=issue(conflict,None,None)
        self.assertEqual(out['status'],'UNKNOWN')
        self.assertNotEqual(out['status'],'TARGET_CERT')
        self.assertIsNone(out['interval'])
        uncut=observation({'uncut':True,'mm':0.,'optical':opt,'reason':None})
        self.assertEqual(uncut['status'],'UNCUT')
        self.assertIsNone(uncut['mm'])
        self.assertIsNone(uncut['phi'])
        out=issue(uncut,None,None)
        self.assertEqual(out['status'],'UNCUT')
        self.assertIsNone(out['interval'])
        self.assertIsNone(out['u'])


class GuardAndParentTests(unittest.TestCase):
    def test_locked_and_cross_split_paths_without_traversal(self):
        for mode in ('fit','cal','oof'):
            g=cfg.Boundary(mode)
            for k in ('H1_holdout','H2_confirm'):
                with self.assertRaises(PermissionError):
                    g('open',(str(cfg.io.DATA/k/'mock'),'rb',0))
            with self.assertRaises(PermissionError):
                g('open',(str(cfg.io.DATA/'D2_val'/'mock'),'rb',0))

    def test_three_parent_manifest_hashes(self):
        for p,h in list(cfg.PINS.items())[:3]:
            self.assertEqual(cfg.sha(p),h)


if __name__=='__main__':
    unittest.main()
