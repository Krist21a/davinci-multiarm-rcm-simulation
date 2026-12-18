"""Same-image agreement of direct and surface depth at the re-calibrated metal tip."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_closed_pair_replay as prior
from phase4_closed_pair_replay import (ROOT,HOME,DATA,SLOTS,read,sha,check,replay,previous,SHIFT)
import phase4_dual_front as dual

ID = 'phase4_current_surface_v5'
OUT = DATA/ID
CONTROL = HOME/prior.ID
PIN = 'ed0ce37d3d42af060ca92f9582469ff9205e6649a1ab4f37ac21577c28c51b51'
BASE = prior.registration
COMPARE = prior.compare


def registration():
    old = read(CONTROL/'summary.json')
    with patch.object(prior,'ID',CONTROL.name):
        plan = BASE()
    check(sha(CONTROL/'summary.json')==PIN and not old['passed']
          and old['scores']==sha(CONTROL/'scores.json') and old['lock']==sha(CONTROL/'lock.json')
          and read(CONTROL/'start.json')==plan,'changed bias study')
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in
          (Path(__file__),Path(dual.__file__),CONTROL/'summary.json',CONTROL/'fit.json')})
    return dict(plan,id=ID,blade=PIN,design=plan['design']+
        ' In the surface arm require BOTH the direct wall and the curved surface to satisfy '
        'the original full position and direction checks against both the calibrated metal and '
        'encoder poses per exposure. Retain raw tip clearance as a separate veto. Only this '
        'intersection may advance. No averaging or single-view fallback.')


def compare(obs,measures,model,start,end,ref,axes,bias):
    cases = COMPARE(obs,measures,model,start,end,ref,axes,bias)
    for test in cases:
        shift = test['shift']
        latest = [dict(o,front=o['front']-.001*shift*o['v'],target=o['target']-.001*shift*o['v'])
                  for o in obs[2:]]
        try:
            dual.check_pair(obs[:2]+latest,measures,bias,model,start,end,ref,axes)
        except ValueError:
            test['surface'] = test['interval'] = False
        else:
            check(test['surface'],'bypassed original position check')
    return cases


def summarize(rows):
    baseline = read(CONTROL/'scores.json')
    for key,row in rows.items():
        check(bool(row)==bool(baseline[key]),'different denominator')
        if not row:
            continue
        check(row['shots']==baseline[key]['shots'],'different calibrated readings')
        for new,old in zip(row['tests'],baseline[key]['tests'],strict=True):
            check(all(new[k]==old[k] for k in ('shift','raw','valid','paired'))
                  and all(not new[k] or old[k] for k in ('surface','interval')),
                  'changed original comparison or relaxed veto')
    report = BASE_SUMMARY(rows)
    return dict(report,passed='surface' in report['eligible_methods'])


BASE_SUMMARY = prior.summarize


if __name__=='__main__':
    with patch.multiple(prior,ID=ID,OUT=OUT,registration=registration,compare=compare,summarize=summarize):
        if sys.argv[1:]==['--predict']:
            prior.predict()
        else:
            check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
            prior.score(sys.argv[2])
