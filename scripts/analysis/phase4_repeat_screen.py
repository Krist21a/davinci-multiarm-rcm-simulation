"""Compare the extra stationary check with the identical calibrated reader on archived near pairs."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_flow_depth as study
from phase4_flow_depth import (ROOT,HOME,DATA,SLOTS,read,sha,emit,lock,check,base,source,frame,io,
                               SHAPE,CHOICE,physical)
from phase4_recovery_reentry import photo
import phase4_second_reserve as earlier
import run_phase4_support_resume_v3 as exp
import phase4_repeat_support as optical
from phase4_repeat_support import chain,primary

ID = 'phase4_repeat_support_v1'
OUT = DATA/ID
PIN = '9e042c667a5be5c4a5fd27fb14e58f3b77e2af0e1ffb661645bfdbe0b5b69a37'
GROUPS = {k:v for k,v in earlier.GROUPS.items() if v[0]=='resume'}
GROUPS[exp.ID] = ['recovery',PIN]
KEYS = [k+'/'+s for k in GROUPS for s in SLOTS]
CONTROLS = ('repeat','different_source','missing_depth','moved','short','long','veto','pull','dispersion',
            'conflict','lost_first','wrong_rows','changed_contour','no_motion_match')


def plan():
    parents = {}
    for k,(section,pin) in GROUPS.items():
        p = HOME/k
        q = p/section
        s = read(q/'summary.json')
        check(sha(q/'summary.json')==pin and s['physical']==sha(p/'lock.json')
              and sha(q/'scores.json')==s['scores'] and sha(q/'lock.json')==s['lock']
              and sha(p/'registration.json')==read(p/'lock.json')['registration.json'],'changed source')
        parents[k] = s['physical']
    paths = [Path(__file__),exp.integration.optical.WORKER]
    paths.extend(Path(m.__file__) for m in (exp,study,base,source,physical,earlier,optical,primary,
                 optical.terminal,optical.original,chain,exp.integration.optical,exp.integration.optical.wall))
    return dict(id=ID,groups=GROUPS,parents=parents,slots=list(SLOTS),controls=list(CONTROLS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Post hoc, all third and fourth closed near pairs of V12 to V16 and support V3. '
          'No crossover of an early near refusal. Recompute both policies with the V3 calibrated '
          'reader on identical frames. Separate earlier runs from the known V3 failure. No '
          'override of an observation, veto or conflict. Only when a first near bridge was accepted '
          'and all subsequent support comparisons are missing, use that same correspondence source '
          'once on the new shot. Require the same three or four rows on all five metrics, one-pixel '
          'ray agreement, distinct exposures, unmodified motion, dispersion and width tests. '
          'Report old and new decisions, same-row checks against loaded, preceding staged and near '
          'positions, and rejected counterexamples. Advance only to matched development if at least '
          'one newly accepted pair is correct on all five comparisons, no loss, false addition or '
          'accepted counterexample. Do not infer any new motion, timing credit or qualification.')


def negative(first,second,again,kind):
    a,b,c = deepcopy((first,second,again))
    now = c['reply']['current']
    if kind=='repeat':
        c['ids'][1] = a['ids'][1]
    elif kind=='different_source':
        c['ids'][0] = a['ids'][0]
    elif kind=='changed_contour':
        now['points'][1][0] += 2.
    elif kind=='no_motion_match':
        c['accepted'] = False
    elif kind=='lost_first':
        a['timing']['functional'] = False
    elif kind=='conflict':
        b['supplement']['cross']['action'] = 'would_pull'
    elif kind in ('veto','pull','dispersion'):
        b['initial_reply']['current']['measurement']['action'] = {
            'veto':'overstretch_veto','pull':'would_pull','dispersion':'dispersion'}[kind]
    else:
        xyz = np.asarray(now['facts']['xyz'])
        if kind=='missing_depth':
            xyz[:,0] = 0.
        elif kind=='wrong_rows':
            xyz[now['measurement']['rows'][0]-4,0] = 0.
        elif kind=='moved':
            xyz[:,:2,0] += .001
            xyz[:,2,0] += .001
        else:
            check(kind in ('short','long'),'unknown counterexample')
            rows = np.asarray(now['measurement']['rows'])-4
            diff = xyz[rows,2]-xyz[rows,0]
            xyz[rows,2] += (.0007 if kind=='long' else -.0007)*diff/np.linalg.norm(diff,axis=1)[:,None]
        now['facts']['xyz'] = xyz.tolist()
        now['measurement'] = primary.span(c['reply'],now)
        c['anchored'] = dict(now,measurement=primary.span(b['initial_reply'],now))
    try:
        return not optical.proof(a,b,c)
    except ValueError:
        return True


def checks(first,again):
    x,y = first['adjacent'],again
    return dict(first=x['anchored']['measurement'],second=y['anchored']['measurement'],
                staged_first=x['reply']['current']['measurement'],staged_second=y['reply']['current']['measurement'],
                consecutive=primary.span(x['anchored'],y['anchored']))


def replay(ask,key):
    p,files,d = base.history(key)
    result = {}
    for n in (2,3):
        near,confirm = chain.tags(n)[:2]
        if near not in d:
            continue
        prior = chain.adjacent(n,0)
        anchor = frame(p,files,'arrival',d['observations']['arrival'])
        staged = frame(p,files,prior,d[prior])
        reader = optical.Sequence()
        reader.anchor,reader.index = source.sensor.optics.fingerprint(anchor),8*(n-2)
        raw = photo(p,files,near,d[near]['digest'])
        _,before,first = reader(ask,anchor,staged,raw,True)
        logged = d['cycles'][str(n)]['hold']
        def identical(item,tag):
            old = logged[tag]
            return all(item.get(k)==old.get(k) for k in ('ids','initial_reply','reply','adjacent','supplement')
                      ) and item['timing']['functional']==old['timing']['functional']
        if p.parent.name==exp.ID:
            check(identical(first,near),'different V3 first')
        row = result[str(n)] = dict(first=first['timing']['functional'],original=confirm in d,second=None)
        if not row['first'] or confirm not in d:
            continue
        raw = photo(p,files,confirm,d[confirm]['digest'])
        _,_,old = optical.READ(ask,anchor,before,raw,True)
        _,_,new = reader(ask,anchor,before,raw,True)
        if p.parent.name==exp.ID:
            check(identical(old,confirm),'different V3 second')
        active = 'repeat' in new
        keep = all(new.get(k)==old.get(k) for k in ('ids','initial_reply','reply','adjacent','supplement'))
        extra = active and new['repeat']['accepted']
        check((keep and not extra) or (extra and optical.authorized(first,old)),'changed baseline')
        second = row['second'] = dict(previous=old['timing']['functional'],now=new['timing']['functional'],
            unchanged=keep,attempted=active,added=extra,action=old['reply']['current']['measurement']['action'],
            result=new['reply']['current']['measurement']['action'],ids=new['ids'])
        if extra:
            again = new['repeat']['again']
            second.update(metrics=checks(first,again),rejected={k:negative(first,old,again,k) for k in CONTROLS})
    return result


def predict():
    spec = plan()
    check(not OUT.exists(),'already registered')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    rows = {}
    with (exp.optics(),exp.route.development(),
          patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),
          exp.integration.optical.hold.warm(source.sensor.ADAPTER.v.optical.PY,
                                           exp.integration.optical.hold.WORKER) as ask):
        for key in KEYS:
            rows[key] = replay(ask,key)
            print(key,len(rows[key]),flush=True)
    check(plan()==spec,'changed experiment')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(metrics,nodes,d,n):
    near,confirm = chain.tags(n)[:2]
    a,b,c = [d[t]['steps']-1 for t in (chain.adjacent(n,0),near,confirm)]
    check(143<a<b and b+1==c<len(nodes) and d[near]['q']==d[confirm]['q']
          and d[near]['jaws']==d[confirm]['jaws']==[0.,0.] and d[near]['digest']!=d[confirm]['digest'],
          'missing stationary geometry')
    pairs = dict(first=(143,b),second=(143,c),staged_first=(a,b),staged_second=(a,c),consecutive=(b,c))
    check(list(metrics)==list(pairs),'incomplete support checks')
    return {k:physical.grade(metrics[k],nodes[i],nodes[j]) for k,(i,j) in pairs.items()}


def grade(rows):
    check(list(rows)==KEYS,'missing history')
    for key,cycles in rows.items():
        p,files,d = base.history(key)
        check(list(cycles)==[str(n) for n in (2,3) if chain.tags(n)[0] in d],'omitted pair')
        for k,r in cycles.items():
            s = r['second']
            if s and s['added']:
                path = p/'support.npz'
                check(sha(path)==files[p.name+'/support.npz'],'changed geometry')
                with np.load(path,allow_pickle=False) as pack:
                    s['material'] = compare(s['metrics'],pack['nodes'],d,int(k))
    return rows


def summarize(rows):
    check(list(rows)==KEYS,'missing histories')
    def counts(group):
        cycles = [r for key,v in rows.items() if key.split('/')[0] in group for r in v.values()]
        pairs = [r['second'] for r in cycles if r['second']]
        gains = [p for p in pairs if p['added']]
        check(all(bool(r['second'])==bool(r['original'] and r['first']) for r in cycles)
              and all((p['unchanged'] and p['previous']==p['now'] and p['action']==p['result']) if not p['added']
                      else (p['attempted'] and not p['previous'] and p['now'] and p['action']=='missing'
                            and p['result']=='in_band' and list(p['rejected'])==list(CONTROLS)
                            and len(p['material'])==5) for p in pairs),'inconsistent gains')
        return dict(near=len(cycles),pairs=len(pairs),baseline=sum(p['previous'] for p in pairs),
            candidate=sum(p['now'] for p in pairs),attempted=sum(p['attempted'] for p in pairs),
            added=len(gains),correct=sum(all(x and x['agrees'] for x in p['material'].values()) for p in gains),
            negatives=len(gains)*len(CONTROLS),rejected=sum(sum(p['rejected'].values()) for p in gains))
    total = counts(GROUPS)
    eligible = (total['correct']==total['added']>0 and total['negatives']==total['rejected'])
    return dict(histories=len(rows),total=total,earlier=counts(set(GROUPS)-{exp.ID}),known=counts([exp.ID]),
                eligible=eligible,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed or graded')
    scores = grade(read(OUT/'predictions.json'))
    result = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,scores=sha(OUT/'scores.json'),lock=pin))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
