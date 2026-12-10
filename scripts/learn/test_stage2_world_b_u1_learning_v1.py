"""Learning-suite discovery wrapper for the stage-2 world B U1 tests."""
import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'scripts/tests', ROOT/'scripts/learn'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SOURCE = ROOT/'scripts/tests/test_stage2_world_b_u1.py'
MODULE_NAME = 'stage2_world_b_u1_tests_learning_v1'
spec = importlib.util.spec_from_file_location(MODULE_NAME, SOURCE)
module = importlib.util.module_from_spec(spec)
sys.modules[MODULE_NAME] = module
spec.loader.exec_module(module)

for _name in ('ProtocolTests', 'SheetAndAssignmentTests', 'StagingSourceTests', 'LuaMatrixTests'):
    globals()[_name] = getattr(module, _name)

del _name


if __name__ == '__main__':
    unittest.main()
