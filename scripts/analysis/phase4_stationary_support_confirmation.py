"""Use the repaired acquisition for the already locked stationary-support hypotheses."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_stationary_support_audit as study
from phase4_stationary_support_audit import ID,OUT,DATA,HOME,ROOT,check,read,sha,lock

LIVE = 'phase4_dual_confirmation_v2'
PROTOCOL = ROOT/'config/task'/(LIVE+'.json')
PIN = 'ab610a5240f5bdc2a43ca7b9c2af2fb9a4c9045604ad0141753d62127c9b871f'
HISTORY = 'cb75d36f8109d9c174b58d9686236d31916e8056f7fb1f8ad70cb23176d98628'


def transfer():
    historical = study.plan()
    prior = read(study.PROTOCOL)
    cfg = read(PROTOCOL)
    stopped = HOME/study.LIVE/'interruption.json'
    check(sha(PROTOCOL)==PIN and cfg==dict(prior,id=LIVE,repeat_of=study.LIVE,
          interruption=sha(stopped),correction=cfg['correction']) and not read(stopped)['eligible']
          and sha(stopped)==sha(DATA/study.LIVE/'interruption.json')
          and read(OUT/'start.json')==historical and sha(OUT/'lock.json')==HISTORY
          and read(OUT/'lock.json')==lock(OUT),'different hypotheses or invalid transfer')
    return historical


def summarize(rows):
    with patch.object(study,'LIVE',LIVE):
        return study.summarize(rows)


def evaluate(method,*pins):
    original = study.live_setup
    historical = transfer()
    def provenance(pin):
        return dict(original(pin),adapter=sha(Path(__file__)),protocol=sha(PROTOCOL),
                    interruption=read(PROTOCOL)['interruption'])
    with patch.multiple(study,LIVE=LIVE,PROTOCOL=PROTOCOL,plan=lambda:historical,live_setup=provenance):
        method(*pins)
    check(transfer()==historical,'changed historical manifest')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score',nargs=2)
    args = parser.parse_args()
    if args.predict:
        evaluate(study.predict,args.predict)
    else:
        evaluate(study.score,*args.score)
