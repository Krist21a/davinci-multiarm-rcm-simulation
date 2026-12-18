"""Resolve the frozen V9 reader only while reconstructing its historical source manifest."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_support_resume_v2 as exp
from run_phase4_support_resume_v2 import read,sha,check,bridge,route,independent

RAW = 'bf9bc9d6e19888b7db64574177936e8d62ed75da5091b9646682704e36308353'
v9 = exp.previous.base.prior
HISTORICAL = route.original.optical
PARENT = v9.inputs


def historical():
    with patch.object(route.original,'optical',HISTORICAL):
        return PARENT()


@contextmanager
def bound():
    check(sha(exp.OUT/'lock.json')==RAW,'changed physical seal')
    actual = read(exp.OUT/'registration.json')
    check(exp.registration()==actual,'changed original registration')
    with (bridge.optics(),route.development(),patch.object(v9,'inputs',historical)):
        check(exp.registration()==actual and route.original.optical is route.optical
              and route.original.combined is route.combined and route.original.select is route.select
              and all(actual['acquisition_sources'][Path(m.__file__).relative_to(exp.ROOT).as_posix()]
                      ==sha(Path(m.__file__)) for m in (HISTORICAL,route,route.optical)),'wrong active reader')
        yield


def predict():
    check(all(not (exp.OUT/k).exists() for k in ('audit','continuation','chain','recovery')),
          'already inspected')
    with bound():
        independent.predict(exp,RAW)


if __name__=='__main__':
    check(sys.argv[1:]==['--predict'],'expected --predict')
    predict()
