"""Isolate the original prefix reader from the score dispatch. Keep both optical seals intact."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_confirmed_rows_v1 as exp
import phase4_confirmed_rows_audit as audit

ORIGINAL = audit.baseline.prefix
CHECK = audit.prefix
PIN = 'a520c3240e0811f4a28007b9fca71d320b2e1cf1b8360605bcd2f9152ab1c689'


def paired(module,name,d):
    # The inherited dispatcher replaces baseline.prefix while evaluating the new arm.
    # During the comparison itself call the original function once on the unmodified shadow.
    with patch.object(audit.baseline,'prefix',ORIGINAL):
        return CHECK(module,name,d)


def run():
    out = exp.OUT
    check = exp.check
    check(exp.read(out/'registration.json')==exp.registration() and exp.sha(out/'dual/lock.json')==PIN
          and exp.sha(out/'lock.json')=='cd1d91654e632c8daa4179d60141beb69178f517bd17d0f7ec67e6873a233e84' and
          not (out/'recovery/scores.json').exists(),'changed acquisition or duplicate score')
    with (exp.optics(),exp.route.development(),
          patch.object(exp.evaluation.prior.v9,'inputs',exp.evaluation.prior.historical),
          patch.object(exp.bridge,'conditions',exp.conditions),patch.object(audit,'prefix',paired)):
        check(exp.registration()==exp.read(out/'registration.json') and
              exp.bridge.transverse.optical is exp.route.optical,'different optical channel')
        audit.score(exp,PIN)
    exp.emit(out/'recovery/dispatch.json',dict(original=exp.sha(Path(audit.__file__)),
             adapter=exp.sha(Path(__file__)),optical=PIN,summary=exp.sha(out/'recovery/summary.json')))


if __name__=='__main__':
    run()
