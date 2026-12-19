"""Bind the inherited optical origin helper after a precheck missing its exported name."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_static_retry_audit as audit
from phase4_static_retry_audit import ROOT,OUT,read,sha,trial,check

ORIGINAL = audit.plan
PRECHECK = audit.REPORT
REPORT = OUT/'review_v2'
PIN = '43a7d636db9b75e3a340fbc69d325030e1e3d089dca2dc9b6f1f82e75100bca9'


def plan(pin):
    params = ORIGINAL(pin)
    check(sha(PRECHECK/'start.json')==PIN and read(PRECHECK/'start.json')==params and
          {p.name for p in PRECHECK.iterdir()}=={'start.json'} and
          trial.origin_frames is audit.previous.trial.origin_frames,'unexpected precheck')
    return dict(params,precheck=PIN,adapter=sha(Path(__file__)),
                correction='The V2 fixture inherits the V1 origin selector without exporting it. '
                'Bind that identical function to the separate review. The first review stopped '
                'before the first pair and created only its start file. Keep every original input.')


def review(predict,score):
    with (patch.object(trial,'origin_frames',trial.first.origin_frames,create=True),
          patch.multiple(audit,REPORT=REPORT,plan=plan)):
        audit.predict(predict) if predict else audit.score(score)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    review(args.predict,args.score)
