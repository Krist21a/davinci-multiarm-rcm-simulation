"""Post-hoc stillness check on both frozen sets. No control actions, fitting or relabeling."""
import argparse
from pathlib import Path

import numpy as np

import phase4_recovered_stage_audit as original
from phase4_recovered_stage_audit import (capture,HOME,ROOT,BRANCHES,SLOTS,HD,WIDE,dual,stage,emit,read,
                                          sha,check,lock,prior)
import phase4_stationary_peaks as eye

ID = 'phase4_stationary_peaks_v1'
DATA = capture.DATA
OUT = DATA/ID
PREVIOUS = 'phase4_stage_views_v1'
CONFLICT = 'phase4_stage_conflict_v2'
CURRENT = original.ID
PINS = {PREVIOUS+'/fixture':'9428c9e51ad5e248848400783ff8271a2a5fc68e89e6a4575ee41ea443d2483a',
        CONFLICT:'f07ecdcd5e7f77d2b12c73b5471fde7ca470b590e2d17777fcda7df3d092e2a1',
        CURRENT+'/review':'9b017b60cce0bf2a06d843e183cb625872a3f3b60b69c36bdf0bf16943c706e1'}
METHODS = ('joint','center','bracket')


def plan():
    for group,pin in PINS.items():
        p = HOME/group
        check(sha(p/'summary.json')==pin==sha(DATA/group/'summary.json') and
              sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(DATA/group/'scores.json'),
              'changed parent')
    groups = {PREVIOUS:read(HOME/PREVIOUS/'fixture/summary.json')['physical']}
    groups.update({CURRENT+'/'+k:v for k,v in read(HOME/CURRENT/'review/summary.json')['physical'].items()})
    for g,pin in groups.items():
        check(sha(HOME/g/'lock.json')==pin==sha(DATA/g/'lock.json'),'changed acquisition')
    sources = [Path(__file__),*(Path(m.__file__) for m in (eye,eye.change,eye.shaft,original,dual,prior))]
    return dict(id=ID,parents=PINS,physical=groups,authority=False,qualification=False,
        design='Post hoc, all parent outcomes known. No refit. Test both wide instruments between '
        'third placement and later observations in earlier controls, and between the final restart '
        'and each current observation after large relaxation. Require both directions of texture '
        'and outline to retain the central integer maximum. Separately require at least one channel '
        'per side to bracket zero across match directions. A missing measurement vetoes both. '
        'Report abstentions on normal moving cases. Compare two successive positive recheck '
        'hypotheses only on the previously refused histories. No override of a stop.',
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources})


def observe(root,n,legacy):
    path = root/n
    files = read(root/'lock.json')
    d = read(dual.evidence(path,files,'run.json'))
    axis = np.array(d['observations']['arrival']['call']['result']['u'],float)
    def image(tag):
        return dual.image(path,files,tag,d[tag]['digest'])
    ref = WIDE[0] if legacy else 'split_wide_5'
    anchor = image(ref)
    rows = []
    for i in range(int(legacy),3):
        key = WIDE[i]
        check(d[key]['stamp']==d[HD[i]]['stamp'] and d[key]['steps']==d[HD[i]]['steps'],
              'different clocks')
        measured = eye.observe(anchor,image(key),axis)
        rows.append(dict(measured,tick=d[key]['steps']))
    return rows


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    rows = {}
    for g in spec['physical']:
        legacy = g==PREVIOUS
        rows[g] = {n:observe(DATA/g,n,legacy) for n in (stage.SLOTS if legacy else SLOTS)}
        print('observed',g,flush=True)
    check(spec==plan(),'changed analysis')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(x,measurements):
    verdict = eye.screen(x['pairs'],np.asarray(x['axis']))
    check(all(x[k]==v for k,v in verdict.items()) and x['negative_controls']==4 and x['ms']>0.
          and len(set(x['images']))==2 and all(
          measurements['wide_'+k]['sides']==[x['pairs'][s][k]['mm'] for s in eye.shaft.SIDES]
          for k in eye.FEATURES),'changed optical measurement')
    return verdict


def evaluate(predictions):
    old = read(HOME/PREVIOUS/'fixture/scores.json')
    reviews = read(HOME/CONFLICT/'scores.json')[PREVIOUS]
    current = read(HOME/CURRENT/'review/scores.json')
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
                    joint = y['consistent']['joint']
                    check(joint==source['tests']['interval'] and source['wide']==ids[1]
                          and y['reference']==source['reference'],'changed earlier classification')
                else:
                    source = y['previous']
                    view = y['pairs']['restart']
                    readings = view['measurements']
                    ids = [view['images'][2],view['images'][4]]
                    joint = y['tests']['both']
                check(x['images']==ids and x['tick']==y['tick'],'different images')
                v = assess(x,readings)
                tests = dict(joint=joint,center=joint and v['center'],bracket=joint and v['bracket'])
                request = {k:prior.propose(source['accepted'],source['cause'],ok) for k,ok in tests.items()}
                out.append(dict(group=group,tick=x['tick'],images=ids,reference=y['reference'],
                    readings=readings,previous=source['accepted'],cause=source['cause'],tests=tests,
                    proposed=request,repeat={k:bool(out) and ok and out[-1]['proposed'][k]
                                             for k,ok in request.items()},observation=x))
    return rows


def metrics(rows):
    normal = sum(x['reference'] for x in rows)
    def stats(key):
        counts = {}
        for k in METHODS:
            accepted = [x for x in rows if x[key][k]]
            true = sum(x['reference'] for x in accepted)
            counts[k] = dict(true=true,false=len(accepted)-true,missed=normal-true)
        return counts
    return dict(n=len(rows),normal=normal,abnormal=len(rows)-normal,comparison=stats('tests'),
                suggestions=stats('proposed'),two_readings=stats('repeat'),
                within_200_ms=sum(x['observation']['ms']<=200. for x in rows))


def summarize(data):
    check(list(data)==[PREVIOUS,*[CURRENT+'/'+name for name in BRANCHES]],'missing batch')
    earlier,now = [],[]
    for g,cases in data.items():
        legacy = g==PREVIOUS
        check(list(cases)==list(stage.SLOTS if legacy else SLOTS),'missing trajectory')
        for n,seq in cases.items():
            group = BRANCHES[stage.SLOTS.index(n)] if legacy else g.split('/')[1]
            check([x['tick'] for x in seq]==list(stage.TICKS[1:] if legacy else original.TIMES)
                  and len({x['images'][0] for x in seq})==1 and len({x['images'][1] for x in seq})==len(seq),
                  'stale observations')
            for i,x in enumerate(seq):
                v = assess(x['observation'],x['readings'])
                t = x['tests']
                check(x['group']==group and x['images']==x['observation']['images'] and
                      x['tick']==x['observation']['tick'] and
                      t==dict(joint=t['joint'],center=t['joint'] and v['center'],bracket=t['joint'] and v['bracket'])
                      and x['proposed']=={k:prior.propose(x['previous'],x['cause'],a) for k,a in t.items()}
                      and x['repeat']=={k:i>0 and a and seq[i-1]['proposed'][k] for k,a in x['proposed'].items()},
                      'invalid stationary comparison')
                (earlier if legacy else now).append(x)
    post = [x for x in now if x['tick']>515]
    return dict(earlier=metrics(earlier),current=metrics(now),post=metrics(post),
        hold=metrics([x for x in post if x['group']=='hold']),
        moving=metrics([x for x in post if x['group']!='hold']),
        endpoints=metrics([x for x in post if x['tick']==527]),
        negative_controls=4*(len(earlier)+len(now)),authority=False,qualification=False,
        independent_trials=0,autonomous_completions=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'invalid optical seal')
    rows = evaluate(read(OUT/'predictions.json'))
    report = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),'changed sources')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = p.parse_args()
    predict() if args.predict else score(args.score)
