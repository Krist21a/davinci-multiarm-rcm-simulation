"""Cross the two original reference times and the two independent motion models."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_outer_consensus_screen as prior
from phase4_outer_consensus_screen import (ROOT,DATA,HOME,check,read,sha,emit,lock,clock,candidate,reader)
import phase4_matched_outer as matched

ID = 'phase4_matched_outer_v1'
OUT = DATA/ID
PIN = '3c641b958b026ddfa4ad3dbcd0ae51807f2c479e711b87d537c7356b61a7973f'
PREDICT,SCORE = prior.predict,prior.score


def plan():
    p = prior_root
    s = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(HOME/prior.ID/'summary.json') and
          s['scores']==sha(p/'scores.json') and s['lock']==sha(p/'lock.json') and
          read(p/'lock.json')==lock(p) and read(p/'start.json')==original_plan(),'different parent')
    files = (Path(__file__),Path(matched.__file__),Path(prior.__file__))
    return dict(id=ID,previous=PIN,criteria=original_plan(),authority=False,qualification=False,
        independent_trials=0,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Cross both reference pairs for the two motions on all six previously sealed shots. '
        'Compare the maximum distance between the four optical rays of each type, with and without '
        'visible direct rays. Per reference pair and each row report disagreements and missing values. '
        'The only candidate uses the fixed approach pair for both methods, reserving both placements '
        'and the opening for the original two-scale registration. Evaluate every near path and its '
        'centre, without choosing a source. Keep all original tests. All six must be verified before '
        'a separate challenge. Same images, no independent or deployment claim.')


def examine(loaded,refs,now,observed,axis,near):
    tag = near['images'][-1]
    stored = next(x for slots in read(prior_root/'predictions.json').values() for x in slots if x['images'][0]==tag)
    known = next(x for slots in read(clock.prior.OUT/'predictions.json')[candidate.ID].values()
                 for x in slots if x['images'][0]==tag)
    placed = known['surface']['placed']
    test = matched.register(loaded,refs,now,observed,axis,near)
    old = stored['test']
    check(test['images']==old['images'] and placed['images']==[test['images'][i] for i in (0,3,4,6)]
          and near==known['surface']['approach'],'wrong pairing')
    test['estimate']['crossed'] = {
        k+'_'+h:matched.residuals(observed,v,t)
        for k,v in [('near',near),('placed',placed)]
        for h,t in [('near',test['estimate']),('placed',old['estimate'])]}
    return test


def summarize(rows):
    report = original_summary(rows)
    counts = {}
    for seq in rows.values():
        for item in seq:
            keys = ['near_near','near_placed','placed_near','placed_placed']
            crossed = item['estimate']['crossed']
            check(list(crossed)==keys,'unreported references')
            for k,data in crossed.items():
                check([v['row'] for v in data]==[s['row'] for s in item['estimate']['stations']],'different rows')
                for v in data:
                    group = counts.setdefault(k,Counter())
                    group['rows'] += 1
                    if v['complete']:
                        check(0.<=max(v['one'],v['two'],*v['paired'])<=v['cross']<=v['full'],
                              'inconsistent ray diameter')
                        group['complete'] += 1
                        group['within'] += int(v['full']<=1.)
                        group['visible'] += int(v['measured'])
                        group['visible_within'] += int(v['measured'] and v['full']<=1.)
    return dict(report,crossed=counts)


prior_root = prior.OUT
original_plan,original_summary = prior.plan,prior.summarize


def run(args):
    # Only redirect the output and comparison. The parent plan needs its original globals.
    with (patch.multiple(prior,OUT=OUT,plan=plan,summarize=summarize),patch.object(reader,'examine',examine)):
        if args==['--predict']:
            PREDICT()
        else:
            check(args[:1]==['--score'] and len(args)==2,'expected sealed predictions')
            SCORE(args[1])


if __name__=='__main__':
    run(sys.argv[1:])
