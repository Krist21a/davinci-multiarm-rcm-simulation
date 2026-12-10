from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/tests'))
sys.path.insert(0,str(ROOT/'scripts/learn'))

from test_stage2_u3b_v1 import CertificateAndScaleTests, GuardAndParentTests

if __name__=='__main__':
    unittest.main()
