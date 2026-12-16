"""Recheck native mouth depth against adjacent fixed-end face rays on known P1 shutters."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import phase4_wide_mouth_replay as previous
from phase4_wide_mouth_replay import ROOT,rig,read,sha,require,compare,summarize
import phase4_wide_anchor as sensor

ID = 'phase4_wide_anchor_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/previous.ID
PIN = '52cd1fa6bb872095d163c86e586327d33a94be0ba4661264ed67ee362e51b8af'
ORIGINAL = dict(OUT=previous.OUT,registration=previous.registration,sensor=previous.sensor)


def registration():
    with patch.multiple(previous,**ORIGINAL):
        prior = previous.registration()
        lock = read(HOME/'lock.json')
        summary = read(HOME/'summary.json')
        require(sha(HOME/'summary.json')==PIN==sha(previous.OUT/'summary.json')
                and summary['lock']==sha(HOME/'lock.json') and summary['scores']==sha(HOME/'scores.json')
                and lock['start']==sha(HOME/'start.json') and prior==read(HOME/'start.json')
                and all(sha(previous.OUT/k)==v for k,v in lock['files'].items())
                and not summary['passed'],'changed mouth trial')
    paths = [Path(__file__),Path(sensor.__file__),*(HOME/k for k in
             ('start.json','lock.json','scores.json','summary.json'))]
    prior['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(prior,id=ID,previous=PIN,mouth_parent=prior['previous'],
                anchor='Designed after seeing five failed depth fits. Keep the observed mouth, fixed '
                       'reference and every classification and refusal limit. Add the adjacent four '
                       'same-side columns at distances [0.5,3.5) px from the fixed edge to each bank fit. '
                       'Require at least nine real face samples there and no missing or foreign rays. '
                       'Check the unchanged 0.45 mm offset, monotonicity, noise and 2 mm peak limits on '
                       'the expanded data and recheck the original strip noise and peak separately. No '
                       'fallback. Compare at identical exposure hashes to the moving-mouth study. '
                       'Require 180/180 and 40/40 correct, all 220 controls rejected, all calls <=200 ms.')


def against(rows):
    lookup = {r['digest']:r for r in rows}
    require(len(lookup)==len(rows)==220,'missing previous observation')
    def paired(item,original,expected):
        old = lookup[item['digest']]
        require(old['stamp']==original['stamp'] and old['digest']==original['digest']
                and old['adverse']['digest']==item['adverse']['digest']
                and old['shutter']==item['shutter'] and old['expected']==expected
                and old['timely'],'incompatible previous observation')
        return compare(item,old,expected)
    return paired


def run(pin=None):
    with patch.multiple(previous,registration=registration,OUT=OUT,sensor=sensor):
        if pin is None:
            previous.acquire()
        else:
            require(sha(HOME/'summary.json')==PIN
                    and sha(HOME/'scores.json')==read(HOME/'summary.json')['scores'],'changed scores')
            earlier = read(HOME/'scores.json')
            with patch.object(previous,'compare',against(earlier['poses']+earlier['triplets'])):
                previous.score(pin)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--lock')
    run(cli.parse_args().lock)
