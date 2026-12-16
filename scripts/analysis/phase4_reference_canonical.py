"""Local optical calibration on two exposed series, evaluated as development only."""
from ast import Assign,literal_eval,parse
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_reference_horizontal as prior
from phase4_reference_horizontal import (trial,ROOT,HOME,rounding,diag,NAMES,SLOTS,read,sha,emit,check)

ID = 'phase4_reference_canonical_v1'
WORKER = ROOT/'scripts/learn/phase4_reference_canonical_worker.py'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = '697ce5735149f3c97522603c07f4979114e83e16eab96959bb7ff9f00aee067d'
PARENT = prior.registration
SUMMARY = prior.summary
CALIBRATION = [m.ID for m in diag.STUDIES]


def calibrate(offsets):
    # Treat each distinct observed optical location equally. No frame IDs, decisions,
    # measured depths, synthetic inputs, latent state or motion are calibration inputs.
    points = {tuple(p) for p in offsets}
    check(len(offsets)==8 and all(len(p)==2 and all(type(v) is int and 0<=v<=384 for v in p)
                                for p in points),'invalid tile')
    pairs = sorted((x,y) for x,y in points if (x+1,y) in points)
    check(2*len(pairs)==len(points) and points=={(x+i,y) for x,y in pairs for i in (0,1)},
          'ambiguous or unsupported calibration')
    return tuple(pairs)


def registration():
    with patch.object(prior,'WORKER',ROOT/'scripts/learn/phase4_reference_horizontal_worker.py'):
        plan = PARENT()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'scores.json')==report['scores']
          and sha(BASE/'lock.json')==report['lock']==sha((trial.DATA/plan['id'])/'lock.json')
          and read(BASE/'start.json')==plan and not report['passed'] and
          read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
              predictions=sha(trial.DATA/plan['id']/'predictions.json')),'changed global trial')
    archive = HOME/rounding.ID
    source = archive/'observations.json'
    check(sha(source)==read(archive/'lock.json')['observations'],'changed optical tiles')
    data = read(source)
    pairs = calibrate([data[n][key]['offset'] for n in SLOTS for key in ('old_old','new_new')])
    values, = [literal_eval(s.value) for s in parse(WORKER.read_bytes()).body if isinstance(s,Assign)
               and s.targets[0].id=='PAIRS']
    check(pairs==values,'unregistered tile map')
    files = [Path(__file__),WORKER,source,*(BASE/(k+'.json') for k in ('start','lock','scores','summary'))]
    sources = dict(plan['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,parent=PIN,sources=sources,calibration=CALIBRATION,anchors=[list(x) for x in pairs],
                names=plan['names'],missing=plan['missing'],controls=plan['controls'],
                design='Replace only the horizontal operator of the failed global trial. Map the two '
                       'endpoints of each observed one-pixel horizontal jitter pair to the lower endpoint. '
                       'No change elsewhere. One forward, no search or fallback. Same real inputs, '
                       'narrow readiness, committed state, joint veto and intact challenge design. Report '
                       'the eight calibration frames separately from the 24 previously reviewed frames. '
                       'No independent sample claim, second bite, new qualification or authority.',
                criteria=plan['criteria'],authority=False,qualification=False,new_families=0)


def describe(rows):
    report = SUMMARY(rows)
    for role,inside in (('calibration',True),('earlier',False)):
        group = [v for k,v in rows.items() if (k.split('/')[0] in CALIBRATION)==inside]
        observed = [x['observed'] for x in group]
        controls = [x['uncut'] for x in group]
        report[role] = dict(count=len(group),accepted=sum(x[0]['accepted'] for x in observed),
                            posts=sum(len(x)==2 for x in observed),
                            joint=sum(len(x)==2 and x[1]['accepted'] and x[1]['accurate'] for x in observed),
                            controls=sum(len(x)==2 for x in controls),
                            false_progress=sum(len(x)==2 and x[1]['raw'] not in ('UNCUT','UNKNOWN') for x in controls))
    return report


def run(args):
    with patch.multiple(prior,OUT=OUT,WORKER=WORKER,registration=registration):
        if args==['--predict']:
            prior.predict()
        else:
            check(len(args)==2 and args[0]=='--score','expected --predict or --score PIN')
            with patch.object(prior,'summary',describe):
                prior.score(args[1])


if __name__=='__main__':
    run(sys.argv[1:])
