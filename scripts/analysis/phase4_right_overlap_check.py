"""Post hoc sensitivity of a fixed right-jaw screen. No substitute selection criterion."""
import sys
from pathlib import Path

import phase4_right_footprint as trial
from phase4_right_footprint import HOME,OUT,ID,CASES,PHASES,SHIFTS,read,sha,emit,check


def compare(data,replay):
    check(trial.select(data)==replay['choice'] and replay['choice']['alternative'] is None,
          'different screen')
    cases = {}
    for label,stages,n in [('nominal',PHASES,1),('all',PHASES,len(SHIFTS)),
                           *((s,[s],len(SHIFTS)) for s in PHASES)]:
        sizes = []
        for i in range(len(trial.grid())):
            patches = [set(r['deep']) for k in CASES for phase in stages for r in data[k][phase][i][:n]]
            common = set.intersection(*patches)
            sizes.append([len(common),min(map(len,patches))])
        cases[label] = dict(common_three=sum(a>=3 for a,b in sizes),each_three=sum(b>=3 for a,b in sizes),
                            best_common=max(a for a,b in sizes),best_each=max(b for a,b in sizes))
    gaps = [r['terminal_mm']['original']-r['terminal_mm']['measured'] for group in
            replay['replay'].values() for r in group.values()]
    return dict(positions=len(trial.grid()),stages=cases,replays=len(gaps),
                terminal_delta_range_mm=[min(gaps),max(gaps)],
                below_alarm=sum(r['terminal_mm']['original']<.15 for group in
                                replay['replay'].values() for r in group.values()),
                new_selections=0,authority=False)


def compute():
    root = HOME/ID
    summary = read(root/'summary.json')
    check(sha(OUT/'lock.json')==sha(root/'lock.json')==summary['lock']
          and trial.lock(OUT)==read(root/'lock.json') and read(OUT/'start.json')==trial.plan()
          and sha(root/'scores.json')==summary['scores'],'different geometry')
    replay = read(root/'scores.json')
    check(summary==dict(trial.summarize(replay),scores=summary['scores'],lock=summary['lock']),
          'changed histories')
    data = read(OUT/'predictions.json')['patches']
    return dict(compare(data,replay),parent=sha(root/'summary.json'),source=sha(Path(__file__)))


if __name__=='__main__':
    check(sys.argv[1:]==['--describe'],'expected --describe')
    result = compute()
    emit(OUT/'sensitivity.json',result)
    print(result,flush=True)
