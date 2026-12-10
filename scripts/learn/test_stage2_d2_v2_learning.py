"""Learning-suite discovery wrapper for the stage-2 D2 v2 tests."""
import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'scripts/tests', ROOT/'scripts/learn', ROOT/'scripts/task'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SOURCE = ROOT/'scripts/tests/test_stage2_d2_v2.py'
MODULE_NAME = 'stage2_d2_v2_tests_learning'
spec = importlib.util.spec_from_file_location(MODULE_NAME, SOURCE)
module = importlib.util.module_from_spec(spec)
sys.modules[MODULE_NAME] = module
spec.loader.exec_module(module)

for _name in ('RegistrationTests', 'GuardAndEnvelopeTests', 'PersistedPlanTests'):
    globals()[_name] = getattr(module, _name)

del _name


if __name__ == '__main__':
    unittest.main()
