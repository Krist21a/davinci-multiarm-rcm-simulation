"""Matched source-ray parallax, over the unchanged station and field evidence."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_parallax_screen as parent
from phase4_parallax_screen import HOME,ROOT,DATA,KEYS,read,sha,check,lock,emit
import phase4_parallax_rays as eye

ID = 'phase4_ray_parallax_v2'
OUT = DATA/ID
PIN = 'dba7f5c69110f0cdd668420ba85bc0b29b550a6699b83248caf5f400c24e21b3'


def plan():
    p = HOME/parent.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and s==dict(original_summary(read(p/'scores.json')),
          scores=sha(p/'scores.json'),lock=sha(p/'lock.json'),measurements=sha(p/'images_lock.json'))
          and not s['directional_screen'] and s['groups']['away']['complete']==63,
          'changed prior comparison')
    with patch.object(parent,'eye',original):
        previous = original_plan()
    check(previous==read(p/'start.json'),'changed parent')
    return dict(id=ID,parent=PIN,protocol=previous,
        interrupted='2912d7a02931521c0b97bcf1c8ce87850a578d712d777e4ae039b357b0143511',
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),Path(eye.__file__),Path(parent.__file__))},
        design='Post hoc after inspecting the 57 missing forecasts. Change only the source depth '
          'comparison to the physical intersection between the optical chart and the original '
          'image ray. Reuse the same samples, 5 mm foreground test, edge continuity and criteria. '
          'Require every actual reading and every independently scored material classification '
          'identical to the previous run. No new exposure. A pass permits consideration of '
          'a paired development experiment only.')


original = parent.eye
original_plan = parent.plan
original_summary = parent.summarize


def summarize(rows):
    prior = read(HOME/parent.ID/'scores.json')
    for key,record in rows.items():
        for new,old in zip(record['views'],prior[key]['views'],strict=True):
            check(dict(new,edge=old['edge'])==old,'different view or physical evidence')
    report = original_summary(rows)
    return dict(report,paired=True)


def run(args):
    # The first registration stopped before any prediction due to an absent SIZE export.
    # Change only the projected source-ray calculation, keeping the existing reader intact.
    with (patch.object(original,'predict',eye.predict),
          patch.multiple(parent,OUT=OUT,plan=plan,summarize=summarize)):
        if args==['--predict']:
            parent.predict()
        else:
            check(len(args)==2 and args[0] in ('--replay','--score'),'expected --predict, --replay or --score')
            (parent.replay if args[0]=='--replay' else parent.score)(args[1])


if __name__=='__main__':
    run(sys.argv[1:])
