"""Run the sealed physical scorer using the registered WORK window for shutters 21 to 24."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_bite_v2 as trial
import phase4_field_bite_retry_audit as audit
import phase4_field_bite_replay as optics


def score(pin):
    trial.check(pin=='24fc55cc8aa068c2cac120192ed75a21a52225423048d565073c0dfb0184a351'
                and trial.sha(optics.OUT/'lock.json')=='b027521cd2739d40c18d0061d53f15e48068153728e9f49ddffe45548987d4d0'
                and trial.sha(trial.OUT/'lock.json')=='9413187a40807f4d5f2abb9d6612c31e5909fdb31fdd44547e2015e4343e5273'
                and audit.old.window.VIEW[:2]==(1152,1088),'unregistered scoring inputs')
    # The older stage scorer ran inside the window context. Keep the separate native
    # image and the original full-frame profile unchanged everywhere outside this call.
    work = audit.prior.work
    def window(*args):
        with patch.dict(audit.old.shutter.VIEWS,work=audit.old.window.VIEW):
            return work(*args)
    with patch.object(audit.prior,'work',window):
        audit.score(trial,pin)


if __name__=='__main__':
    trial.check(len(sys.argv)==3 and sys.argv[1]=='--score','supply the sealed optical prefix')
    score(sys.argv[2])
