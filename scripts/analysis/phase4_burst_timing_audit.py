"""Reapply the original independent scoring rules to the later stationary shutters."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_optical_bursts_v2 as trial
import phase4_optical_bursts_audit as audit
from phase4_burst_receipts import score


if __name__=='__main__':
    audit.check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply live or optical seal')
    with patch.multiple(audit,trial=trial,REPORT=trial.REPORT,task=trial.task):
        (audit.predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
