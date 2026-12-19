"""Bind both versions of the local surface reading, retaining the sealed motion experiment."""
from pathlib import Path
import sys

import phase4_stationary_peaks_audit as audit
from phase4_stationary_peaks_audit import (OUT,HOME,DATA,read,sha,check,emit,lock,original,prior,PREVIOUS,
                                         CURRENT,CONFLICT,assess,summarize)

REFRESH = 'phase4_stage_support_v2'
SUPPORT = 'bc35a628c0a06c04d687ff43fa11fd8b30691fc6dfacb507fe4b6588ad0c86bd'
MOTION = '986e4d84caec1edc13f6fe5db3d7f965baa8dae453474a428e0e6b7c60367048'


def inputs():
    p = HOME/REFRESH
    check(sha(p/'summary.json')==SUPPORT==sha(DATA/REFRESH/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(DATA/REFRESH/'scores.json')
          and sha(OUT/'lock.json')==MOTION and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==audit.plan(),'changed optical record')
    return dict(scorer=sha(Path(__file__)),lock=MOTION,support=SUPPORT,
                correction='Initial score stopped because the earliest joint reading and the later '
                'refreshed local reading differed on the same pictures. Retain and recompute both. '
                'Use the refreshed reading for the comparison with the previous conflict study. '
                'No optical replay, changed exposure, action, or threshold.')


def evaluate(predictions):
    old = read(HOME/PREVIOUS/'fixture/scores.json')
    refreshed = read(HOME/REFRESH/'scores.json')[PREVIOUS]
    reviews = read(HOME/CONFLICT/'scores.json')[PREVIOUS]
    current = read(HOME/CURRENT/'review/scores.json')
    radii = read(HOME/PREVIOUS/'fixture/start.json')['config']['radii']
    check(radii==read(HOME/CURRENT/'review/start.json')['radii'],'changed uncertainty calibration')
    rows = {}
    for g,cases in predictions.items():
        legacy = g==PREVIOUS
        rows[g] = {}
        for n,seq in cases.items():
            c = old[n] if legacy else current[g.split('/')[1]][n]
            check(c['complete'] and (c['pair'] if legacy else c['prefix'])['matched'],'unpaired input')
            group = c['order'] if legacy else g.split('/')[1]
            out = rows[g][n] = []
            for i,(x,y) in enumerate(zip(seq,c['rows'][int(legacy):],strict=True)):
                if legacy:
                    source = reviews[n][i+1]
                    readings = y['readings']
                    ids = [c['rows'][0]['images'][1],y['images'][1]]
                    other = refreshed[n][i]
                    def verify(local):
                        return original.stationary.assess(readings,local,radii)['consistent']['joint']
                    early,joint = verify(y['local']),verify(other['local'])
                    check(early==y['consistent']['joint'] and other['tick']==y['tick']==source['tick']
                          and joint==other['tests']['interval_local']==source['tests']['interval']
                          and source['wide']==ids[1] and other['wide']==ids
                          and other['hd'][1]==y['images'][0]==source['hd']
                          and y['reference']==other['reference']==source['reference'],'unbound prior reading')
                else:
                    source = y['previous']
                    view = y['pairs']['restart']
                    readings = view['measurements']
                    ids = [view['images'][2],view['images'][4]]
                    original.validate(y,radii)
                    early,joint = None,y['tests']['both']
                check(x['images']==ids and x['tick']==y['tick'],'different images')
                v = assess(x,readings)
                tests = dict(joint=joint,center=joint and v['center'],bracket=joint and v['bracket'])
                request = {k:prior.propose(source['accepted'],source['cause'],ok) for k,ok in tests.items()}
                out.append(dict(group=group,tick=x['tick'],images=ids,reference=y['reference'],earliest=early,
                    readings=readings,previous=source['accepted'],cause=source['cause'],tests=tests,
                    proposed=request,repeat={k:bool(out) and ok and out[-1]['proposed'][k]
                                             for k,ok in request.items()},observation=x))
    return rows


def result(rows):
    changed = sum(x['earliest']!=x['tests']['joint'] for seq in rows[PREVIOUS].values() for x in seq)
    return dict(summarize(rows),changed_local_readings=changed)


def score(pin):
    check(pin==MOTION and not (OUT/'scores.json').exists(),'changed or already scored')
    spec = inputs()
    rows = evaluate(read(OUT/'predictions.json'))
    report = result(rows)
    check(inputs()==spec,'changed during scoring')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,**spec,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    score(sys.argv[1])
