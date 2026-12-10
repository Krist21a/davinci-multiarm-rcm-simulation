from pathlib import Path
import sys, unittest
HERE=Path(__file__).resolve().parents[1]/'learn'
sys.path.insert(0,str(HERE))
import s2u3a1_protocol as cfg


class Integrity(unittest.TestCase):
    def test_frozen_parents_and_row_lock(self):
        for p,h in cfg.PINS.items():self.assertEqual(cfg.sha(p),h)
        pr=cfg.read(cfg.PROTO);self.assertEqual(pr['physics_sha256'],cfg.sha(cfg.PHYS));self.assertEqual(pr['locked_rows'],[4,5,6,7]);self.assertEqual(pr['physical']['pairs'],[[1,22],[1,14],[9,22]])

    def test_split_isolation(self):
        for mode in ('physics','train','cal','probe','probe_score','val'):
            g=cfg.Boundary(mode)
            for k in ('H1_holdout','H2_confirm'):
                with self.assertRaises(PermissionError):g.resolve(k)
                with self.assertRaises(PermissionError):g('open',(str(cfg.DATA/k/'mock'),'rb',0))
            if mode!='val':
                with self.assertRaises(PermissionError):g.resolve('D2_val')


if __name__=='__main__':
    unittest.main()
