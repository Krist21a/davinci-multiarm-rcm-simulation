"""Re-run the unchanged direction challenge with an independent leave-one-pose-out test."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_observed_wall_replay as prior
from phase4_observed_wall_replay import ROOT,HOME,DATA,read,sha,check,replay
import phase4_wall_pose_support as local
import phase4_observed_wall_v2_replay as previous

ID = 'phase4_observed_wall_v3'
OUT = DATA/ID
PARENT = HOME/previous.ID
START,SUMMARY = previous.registration,previous.summarize


def registration():
    with patch.object(prior,'ID',PARENT.name):
        info = START()
    report = read(PARENT/'summary.json')
    check(sha(PARENT/'summary.json')=='3330523190e5a2690caf39fbdaa9f54c56ce5ec42502a58cd0833a17cbda398f' and
          sha(PARENT/'scores.json')==report['scores'] and sha(PARENT/'lock.json')==report['lock']
          and info==read(PARENT/'start.json'),'different original study')
    info['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in
        [Path(__file__),Path(local.__file__),Path(local.previous.__file__),PARENT/'summary.json',PARENT/'scores.json']})
    return dict(info,id=ID,design=info['design']+
                ' Retain the local and six-view checks. Also require reference drift <=2 degrees '
                'after holding out each near pair in turn, grouping correlated exposures at '
                'the same pose. Freeze this test before replaying every perturbation. No extra '
                'acceptance, loss of any original preparation, or invalid approval allowed.')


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
