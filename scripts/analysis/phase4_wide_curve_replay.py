"""Repeat native-wide diagnostics under an explicit new optical model and the same criteria."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import phase4_native_gap_replay as prior
from phase4_native_gap_replay import ROOT,rig,sha,read,require,KEYS,evaluate,summarize
import phase4_wide_curve as sensor

ID = 'phase4_wide_curve_v2'
STOP = rig.DATA/'phase4_wide_curve_v1'
ABORTED = '22651155bd88baa5bd66abc5611831724c1e5dc0e2eb6bb2c88c982d4e5a654d'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/prior.ID
PIN = '6d0b61fd7ad6dfccd6c81b8c7a44e08356eaacca2bcdbd118a0c6ef26bbf534e'
original = prior.registration
previous = prior.OUT


def registration():
    with patch.multiple(prior,sensor=sensor.first,registration=original,OUT=previous):
        stats = read(HOME/'summary.json')
        require(sha(HOME/'summary.json')==PIN==sha(previous/'summary.json')
                and sha(HOME/'lock.json')==stats['lock'] and sha(HOME/'scores.json')==stats['scores']
                and sha(HOME/'start.json')==read(HOME/'lock.json')['start']
                and stats['intact']==7 and stats['gap']==26 and not stats['passed'],'changed control')
        prior.verified(stats['lock'])
        plan = original()
    paths = [Path(__file__),Path(sensor.__file__),*(HOME/k for k in
                                 ('start.json','lock.json','summary.json','scores.json'))]
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    require(sha(STOP/'start.json')==ABORTED and list(STOP.glob('*.json'))==[STOP/'start.json']
            and read(STOP/'start.json')['criteria']==plan['criteria'],'unexpected first attempt')
    return dict(plan,id=ID,prior_wide=PIN,aborted=ABORTED,
                correction='Expose the same sensor.F intrinsic constant. Prior run stopped before inference.',
                amendment='Post-hoc engineering comparison after observing all prior failures. '
                          'Use the outermost visible corner to centre the strip, with the dense edge '
                          'orientation unchanged. Jointly fit measured face and adjacent rim rays on each '
                          'bank independently with quadratic curvature penalty 0.5 and intercept penalty 2. '
                          'Keep all raw 2 mm, width, speed and consistency tests. Reject nonmonotone fit '
                          'or intercept offset beyond 0.45 mm. Same slots, all controls, no new families.')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    with patch.multiple(prior,sensor=sensor,registration=registration,OUT=OUT):
        if args.lock:
            prior.score(args.lock)
        else:
            prior.acquire()
