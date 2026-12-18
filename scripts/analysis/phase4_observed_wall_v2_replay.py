"""Re-run the unchanged direction challenge with an independent local-only corroboration."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_observed_wall_replay as prior
from phase4_observed_wall_replay import ROOT,HOME,DATA,read,sha,check,replay
import phase4_wall_consensus as local

ID = 'phase4_observed_wall_v2'
OUT = DATA/ID
PARENT = HOME/prior.ID
START,SUMMARY = prior.registration,prior.summarize


def registration():
    with patch.object(prior,'ID',PARENT.name):
        info = START()
    report = read(PARENT/'summary.json')
    check(sha(PARENT/'summary.json')=='232fa375584a4194fe941a042e4e1ae57bc04f30fbf2e849268b2570d7003620' and
          sha(PARENT/'scores.json')==report['scores'] and sha(PARENT/'lock.json')==report['lock']
          and info==read(PARENT/'start.json'),'different original study')
    info['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in
        [Path(__file__),Path(local.__file__),PARENT/'summary.json',PARENT/'scores.json']})
    return dict(info,id=ID,design=info['design']+
                ' After one remaining common negative counterexample, require the four current '
                'near observations alone to also support the original two-degree reference '
                'constraint. Retain all six-view and raw spread tests, require exact reproduction '
                'of all original votes and geometry and zero invalid approvals. Retrospective only.')


def summarize(rows):
    stats = SUMMARY(rows)
    reference = read(PARENT/'scores.json')
    for key,row in rows.items():
        first = reference[key]
        check(bool(row)==bool(first),'changed availability')
        if not row:
            continue
        check(row['shots']==first['shots'] and row['prepared']['raw']==first['prepared']['raw']
              and (not row['prepared']['wall']['ok'] or first['prepared']['wall']['ok']),
              'changed measurement or control')
        for a,b in zip(row['tests'],first['tests'],strict=True):
            check(all(a[k]==b[k] for k in ('shift','raw','true_deg','valid')) and
                  (not a['wall'] or a==b),'new direction permission')
    return dict(stats,passed=stats['passed'] and stats['stats']['wall']['false_accepts']==0)


if __name__=='__main__':
    with patch.multiple(prior,ID=ID,OUT=OUT,material=local.estimate,registration=registration,
                        summarize=summarize):
        if sys.argv[1:]==['--predict']:
            prior.predict()
        else:
            check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
            prior.score(sys.argv[2])
