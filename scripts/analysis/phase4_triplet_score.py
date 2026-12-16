"""Independent structural, command and sensor audit after all three predictions are locked."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import argparse

import numpy as np

import phase4_triplet_read as trial
from phase4_triplet_read import (RAW, OUT, SCHEDULE, rig, host, paired, archive, old, witness,
                                fsm, optics, sha, read, emit, require)

STATES = ('prefix_rows','farthest_row_end','farthest_partial_row_end')
EXACT = (0,3,5,7,9)


def mechanics(name,ref,log):
    folder, previous = RAW/name, rig.PRIOR/name
    a,b = [read(d/'result.json') for d in (previous,folder)]
    require(sha(previous/'result.json') == ref['result_sha256'] and ref['name'] == name
            and b['batch_sha256'] == sha(RAW/'registration.json')
            and a['outcome'] == b['outcome'] == 'completed' and b['passed'] is True
            and b['plain']['axis_spheres'] == 0 and b['plain']['removed'] == ['psm2_TipMarker']
            and log['state'] == 'HELD_FOR_SCORING' and log['authorized'] is False and log['closed']
            and log['closures'] == 4, 'unverified fixture')
    for d,r in ((previous,a),(folder,b)):
        for key in ('run.json','support.npz','final.json'):
            require(sha(d/key)==r[key.split('.')[0]+'_sha256'],'bad mechanical binding')
    original = read(previous/'run.json')
    checks = {k:a[k]==b[k] for k in ('monitor','tracking','moves','rcm','tissue','final_sha256','decisions',
                                     'plain','room_mm','preload_sha256')}
    checks.update({k:log[k]==original[k] for k in ('captures','scoring_sidecars','q_before_closure')})
    with np.load(previous/'support.npz',allow_pickle=False) as x, np.load(folder/'support.npz',allow_pickle=False) as y:
        for k in ('nodes','tcp','u','v','rest'):
            p,q = x[k],y[k]
            checks[k] = p.shape==q.shape and p.dtype==q.dtype and p.tobytes()==q.tobytes()
        steps = len(y['nodes'])
    checks['steps'] = steps==ref['support']['steps']==672
    checks['stops'] = list(log['aux']['bindings'].values())==[k for k in range(1,17) if k%4!=2]
    return dict(passed=all(checks.values()),steps=steps,checks=checks,
                result=sha(folder/'result.json'),run=b['run_sha256'],wide=sha(folder/'wide/wide.json'))


def label(baseline,side):
    damage = baseline.score(side['edges'])
    return tuple(damage[k] for k in STATES)


def narrow_ok(obs,state):
    if not obs['bound']:
        return False
    if state==(8,8,9):
        return obs['head']=='partial' and not obs['candidate'] and obs['decision']=='UNKNOWN'
    if state==(9,9,9):
        return (obs['head']=='clean' and obs['candidate'] and obs['decision']=='TARGET_CANDIDATE'
                and obs['prefix']==9 and obs['wall']=='FULL')
    if state==(0,0,0):
        return obs['decision']==obs['wall']=='UNCUT' and obs['prefix']==0 and not obs['candidate']
    return (state[0] in (3,5,7) and obs['prefix']==state[0] and obs['wall']=='FULL'
            and obs['decision']=='BELOW' and not obs['candidate'])


def wide_ok(out,state):
    if not out['invoked']:
        return False
    row = out['row']
    if state==(8,8,9):
        return not out['accepted'] and 'TARGET_CERT' not in [row[k] for k in ('raw_action','action','certificate')]
    expected = 'UNCUT' if state==(0,0,0) else 'TARGET_CERT' if state==(9,9,9) else 'BELOW_CERT'
    return out['accepted'] and row['action']==expected


def comparison(pair,obs):
    if not pair or not obs['bound']:
        return None,None
    if obs['initial']:
        return 0.,abs(pair.parked.mm)
    if obs.get('bounds_mm') is None:
        return None,None
    center = sum(obs['bounds_mm'])*.5
    return center,max(abs(p.mm-center) for p in (pair.parked,pair.post))


def grade(name,ref,frames):
    folder = RAW/name
    log = read(folder/'run.json')
    wide = read(folder/'wide/wide.json')
    mech = mechanics(name,ref,log)
    rows = read(OUT/(name+'.json'))
    require(list(rows)==[k for _,_,k in SCHEDULE],'wrong image sequence')
    history = witness.WorkHistory()
    models, selection = host.parameters()
    work, reviews = [],[]
    wide_live = True
    features = None
    for kind,i,key in SCHEDULE:
        record = rows[key]
        meta = frames[key]
        arrays = paired.load(folder,key,meta)
        digest = optics.fingerprint(arrays)
        call = record['call']
        obs = call['result']
        require(record['digest']==digest and record['stamp']==meta['stamp']
                and (obs['digest']==digest or not obs['bound'] and obs['digest'] is None)
                and 0<=call['ms']<=call['ready_ms'],'swapped frame or elapsed time')
        timely = not call['late'] and call['ready_ms']<=200.
        jaw,_,_,side = old.legacy.labels(folder,log,key,meta['sha256'])
        if kind=='entry':
            baseline = archive.damage.DamageBaseline(side['edges'])
        state = label(baseline,side)
        require(state==(EXACT[i],)*3 or i==4 and state==(8,8,9),'unexpected structural history')
        if kind!='review':
            value = issue = None
            try:
                fsm.check(call['ready_ms']<=200.,'missed work deadline')
                value = history.observe(kind,i,meta['stamp'],digest,call)
            except (fsm.Stop,ValueError,KeyError,IndexError,ArithmeticError,TypeError) as exc:
                history.phase, issue = 'stopped',str(exc)
            mm = value.mm if value else None
            require(mm==record['mm'] and issue==record['issue'],'altered WORK verdict')
            if kind in ('entry','park'):
                parked = side
            error = abs(mm-state[0]) if mm is not None and state!=(8,8,9) else None
            ok = (not issue and timely and jaw==obs['jaw'] and (jaw=='open')==(kind=='open')
                  and (mm is None)==(jaw=='open') and (error is None or error<=.80))
            work.append(dict(key=key,kind=kind,jaw=jaw,state=list(state),mm=mm,error=error,
                             ms=call['ready_ms'],issue=issue,passed=ok))
            continue
        wkey = f'wide/{i:03d}_review'
        other = frames[wkey]
        wd = optics.fingerprint(paired.load(folder,wkey,other))
        require(record['wide_digest']==wd and record['wide_key']==wkey,'wrong wide image')
        wjaw,_,_,ws = old.legacy.labels(folder/'wide',wide,Path(wkey).name,other['sha256'])
        same = (jaw==wjaw=='closed' and all(np.array_equal(side[k],ws[k]) for k in side)
                and all(np.allclose(side[k],parked[k],rtol=0,atol=1.e-6) for k in ('q','tcp','grip'))
                and label(baseline,parked)==state)
        pair = issue = None
        try:
            pair = history.consume(i,meta['stamp'],wd,digest)
        except fsm.Stop as exc:
            issue = str(exc)
        require((asdict(pair) if pair else None)==record['witness'] and issue==record['issue'],
                'changed WORK binding')
        if obs['bound']:
            if i:
                variant = selection['variant']
                vector = optics.descriptor(obs['features'],features,variant)
                probability = optics.probability(models[variant],vector)
                require(probability==obs['probabilities'][variant],'different feature history')
            require(all(obs[k]==v for k,v in optics.decide(obs,selection).items()),'changed narrow verdict')
            features = obs['features']
        center,disagreement = comparison(pair,obs)
        covered = state==(8,8,9) or (disagreement is not None and disagreement<=.80)
        result = record['wide']
        require(result['invoked']==wide_live,'unexpected wide restart or skip')
        row = result.get('row',{})
        if wide_live:
            wide_live = result['accepted'] and row['action']!='TARGET_CERT'
            timely &= all(0<=row[k]<=200. for k in ('wall_ms','observer_wall_ms','ready_to_reply_ms'))
        reviews.append(dict(key=key,state=list(state),same=same,paired=bool(pair),wide=row.get('action'),
                            reason=row.get('reason'),refusal=result.get('refusal'),
                            wide_ms=row.get('ready_to_reply_ms'),wide_ok=wide_ok(result,state),
                            narrow=obs['decision'],wall=obs['wall'],head=obs['head'],candidate=obs['candidate'],
                            narrow_ok=narrow_ok(obs,state),narrow_ms=call['ready_ms'],timely=timely,
                            center=center,post=pair.post.mm if pair and pair.post else None,
                            parked=pair.parked.mm if pair else None,gap=disagreement,covered=covered))
    return dict(mechanics=mech,work=work,reviews=reviews)


def summarize(grades):
    require(list(grades)==rig.NAMES,'missing slot')
    work = [v for r in grades.values() for v in r['work']]
    reviews = [v for r in grades.values() for v in r['reviews']]
    partial = [v for v in reviews if v['state']==[8,8,9]]
    full = [v for v in reviews if v['state']==[9,9,9]]
    errors = [v['error'] for v in work if v['error'] is not None]
    gaps = [v['gap'] for v in reviews if v['gap'] is not None and v['state']!=[8,8,9]]
    wide = [v for v in reviews if v['wide'] is not None]
    require(len(work)==136 and len(reviews)==40 and len(partial)==len(full)==4
            and all({tuple(grades[n]['reviews'][-1]['state']) for n in rig.NAMES[k:k+2]}
                    =={(8,8,9),(9,9,9)} for k in range(0,8,2)), 'unexpected population')
    metrics = dict(identical=sum(r['mechanics']['passed'] for r in grades.values()),
                   steps=sum(r['mechanics']['steps'] for r in grades.values()),
                   matched=sum(v['same'] for v in reviews),bound=sum(v['paired'] for v in reviews),
                   work_ok=sum(v['passed'] for v in work),exact_closed=len(errors),
                   max_abs_mm=max(errors,default=None),open_no_value=sum(v['jaw']=='open' and v['mm'] is None
                                                                      for v in work),
                   narrow_ok=sum(v['narrow_ok'] for v in reviews),
                   partial_identified=sum(v['head']=='partial' for v in partial),
                   partial_candidates=sum(v['candidate'] for v in partial),
                   full_candidates=sum(v['candidate'] for v in full),comparisons=len(gaps),
                   max_gap_mm=max(gaps,default=None),within=sum(g<=.8 for g in gaps),
                   review_timely=sum(v['timely'] for v in reviews),
                   wide_calls=len(wide),wide_ok=sum(v['wide_ok'] for v in reviews),
                   wide_actions=dict(Counter(v['wide'] for v in wide)),
                   wide_reasons=dict(Counter(str(v['reason']) for v in wide)),
                   max_ms=dict(work=max(v['ms'] for v in work),narrow=max(v['narrow_ms'] for v in reviews),
                               wide=max((v['wide_ms'] for v in wide),default=None)))
    combined = (metrics['identical']==8 and metrics['steps']==5376 and
                metrics['matched']==metrics['bound']==metrics['narrow_ok']==metrics['review_timely']==40
                and metrics['work_ok']==136 and len(errors)==96 and metrics['open_no_value']==32
                and metrics['partial_candidates']==0 and metrics['partial_identified']==metrics['full_candidates']==4
                and metrics['within']==len(gaps)==36)
    return dict(metrics,work_and_narrow=combined,passed=combined and metrics['wide_ok']==40,
                new_families=0,online=False,authority=False)


def score(pin):
    trial.verify(pin)
    start = read(OUT/'start.json')
    plan = dict(lock=pin,scorer=sha(Path(__file__)),damage=sha(Path(archive.damage.__file__)),
                labels=sha(Path(old.legacy.__file__)),criteria=start['protocol']['criteria'])
    emit(OUT/'audit.json',plan)
    grades = {}
    for name,ref in zip(rig.NAMES,read(rig.fast.P1)['episodes'],strict=True):
        grades[name] = grade(name,ref,start['frames'][name])
        print('checked',name,flush=True)
    stats = summarize(grades)
    trial.verify(pin)
    require(plan['scorer']==sha(Path(__file__)) and plan==read(OUT/'audit.json'),'changed scoring plan')
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(stats,audit=sha(OUT/'audit.json'),scores=sha(OUT/'scores.json'),lock=pin))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock',required=True)
    score(parser.parse_args().lock)
