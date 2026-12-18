"""Reconstruct V5 registration in its own scope, never change the active V6 pixel reader."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_relax_probe_v6 as exp
from run_phase4_relax_probe_v6 import check,sha,read,audit,action,visual

RAW = '222d689841d04c10037ce9f313dd6656b29c2e1967509bc52df5cc35589634ff'
HISTORICAL = visual.terminal.WORKER
PARENT = exp.previous.inputs


def historical():
    # Only the legacy manifest constructor must resolve the unmodified V16 dependency.
    with patch.object(visual.terminal,'WORKER',HISTORICAL):
        return PARENT()


@contextmanager
def bound():
    with (patch.object(exp.previous,'inputs',historical),exp.optics(),action.paused.development()):
        check(visual.terminal.WORKER==exp.study.WORKER,'missing current adapter')
        check(exp.registration()==read(exp.OUT/'registration.json'),'changed registration')
        with exp.study.paused.distal.optical():
            check(exp.study.channel()[1]==exp.study.WORKER,'different optical process')
        yield


def predict():
    check(sha(exp.OUT/'lock.json')==RAW and all(not (exp.OUT/p).exists()
          for p in ('audit','continuation','chain','recovery')),'already read or changed capture')
    with bound():
        audit.predict(exp,RAW)


if __name__=='__main__':
    check(sys.argv[1:]==['--predict'],'expected --predict')
    predict()
