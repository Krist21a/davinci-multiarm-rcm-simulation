"""Shadow test of row identity under two preceding WORK views and the loaded view."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_repeat_screen as parent
from phase4_repeat_screen import (ROOT,HOME,DATA,SLOTS,read,sha,emit,lock,check,base,source,frame,io,
                                  SHAPE,CHOICE,physical,chain,primary,optical)
import run_phase4_repeat_paired_v1 as exp
from phase4_return_projection import SHIFTS

ID = 'phase4_row_agreement_v1'
OUT = DATA/ID
PIN = '87bafb025a05f937be91ac8c9e80cf612cce89c684eec6c31166fcb6394c059a'
GROUPS = {k:v for k,v in parent.GROUPS.items() if k!=parent.exp.ID}
GROUPS[exp.ID] = ['recovery',PIN]
KEYS = [k+'/'+s for k in GROUPS for s in SLOTS]
MODES = ('self','loaded','earlier','later','agreement')
PHASES = ('approach','placed','return')


def plan():
    p = HOME/exp.ID
    s = read(p/'recovery/summary.json')
    check(sha(p/'recovery/summary.json')==PIN and sha(p/'lock.json')==s['physical']
          and sha(p/'recovery/scores.json')==s['scores'] and sha(p/'recovery/lock.json')==s['lock']
          and sha(p/'registration.json')==read(p/'lock.json')['registration.json']
          and s['matched']==4 and s['independent_trials']==0 and s['paired_effect'],'different paired run')
    paths = [Path(__file__),Path(parent.__file__),Path(exp.__file__),ROOT/'scripts/analysis/phase4_return_projection.py']
    return dict(id=ID,parent=parent.plan(),groups=GROUPS,offsets=list(SHIFTS),methods=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Post hoc after inspecting the stage conflict. Use the longer paired run instead of '
          'its duplicate V3 prefix. All available third and fourth stroke near, placed and closed '
          'return frames, no missing exposure imputation. Compare frame-only outer locations with '
          'independent calibrated transport from arrival and both prior same-phase images. Fix '
          'current contour depths, loaded reference and original rows for each source. Agreement '
          'requires the identical set of at least three rows, direct paired depths at both prior '
          'views, every outer ray within one HD pixel and unanimous categorical votes. No fitting '
          'or row trimming. Report the isolated observer and its conflicts with existing rejections. '
          'After optical lock check actual width on the exact material rows. Stress each valid '
          'current span by adding or subtracting 0.10, 0.15, 0.25 or 0.35 mm along that span, applying '
          'the same displacement to material widths. These are decision tests only. Compare with '
          'loaded transport, require no loss of correct calls and no new false normal, false pull '
          'or missed veto, and at least one actual or synthetic risk blocked before transfer. '
          'Agreement is an uncertainty indicator only and cannot add coverage. No authority, veto bypass, '
          'independent cohort, physical intervention or qualification.')


def schedule(d):
    for n in (2,3):
        prev = (('staged','staged_confirm','second_post','second_park') if n==2 else
                tuple(chain.tags(2)[j] for j in (2,3,6,7)))
        for i in (0,1,2,3,6,7):
            tag = chain.tags(n)[i]
            if tag in d:
                origins = prev[:2] if i<4 else prev[2:]
                check(all(d[k]['steps']<d[tag]['steps'] for k in origins),'future correspondence')
                yield tag,(PHASES[min(i//2,2)],origins,d['cycles'][str(n)]['hold'][tag])


def pixels(obs):
    xyz = np.asarray(obs['facts']['xyz'],float)
    check(xyz.shape==(4,4,3) and np.isfinite(xyz).all(),'bad stations')
    return {str(i+4):optical.ray(row[0]).tolist() for i,row in enumerate(xyz) if row[0,2]>0.}


def separation(a,b):
    return {k:float(np.linalg.norm(np.subtract(v,b[k]))) for k,v in a.items() if k in b}


def classify(mm,mad):
    return 'dispersion' if mad>.15 else 'would_pull' if mm>.12 else 'overstretch_veto' if mm<-.12 else 'in_band'


def shifted(m,offset):
    if not m['rows']:
        return 'missing'
    check(offset in SHIFTS and m['pair']==[1,14],'unsupported shift')
    if not all(8.<=v+offset<=18. for v in m['cur_mm']):
        return 'missing'
    diff = np.asarray(m['ref_mm'])-(np.asarray(m['cur_mm'])+offset)
    value = float(np.median(diff))
    return classify(value,float(np.median(abs(diff-value))))


def consensus(measurements,rays,full):
    rows = measurements['loaded']['rows']
    if (len(rows)<3 or any(measurements[k]['rows']!=rows for k in MODES[2:4])
            or any(m['rows']!=rows for m in full)):
        return 'rows'
    for i,j in (('loaded','earlier'),('loaded','later'),('earlier','later')):
        distances = separation(rays[i],rays[j])
        if any(distances.get(str(r),np.inf)>1. for r in rows):
            return 'rays'
    return 'supported'


def compare(anchor,current,replies):
    independent = replies['self']
    check(independent['current'] is None and all(r['current']['points']==independent['points']
          for k,r in replies.items() if k!='self'),'not the same contour')
    views = {k:optical.original.paired(r['current'] or r,independent) for k,r in replies.items()}
    measured = {k:primary.span(anchor,v) for k,v in views.items()}
    rays = {k:pixels(v) for k,v in views.items()}
    full = [primary.span(anchor,replies[k]['current']) for k in ('earlier','later')]
    for k,m in zip(('earlier','later'),full,strict=True):
        check(not m['rows'] or m['rows']!=measured[k]['rows'] or m==measured[k],'inner depth changed')
    status = consensus(measured,rays,full)
    decisions = []
    for mm in SHIFTS:
        votes = {k:shifted(m,mm) for k,m in measured.items()}
        same = len({votes[k] for k in MODES[1:4]})==1
        votes['agreement'] = votes['loaded'] if same and status=='supported' else 'missing'
        decisions.append(votes)
    check(all(decisions[0][k]==m['action'] for k,m in measured.items()),'changed original gate')
    return dict(measurements=measured,rays=rays,full=full,status=status,decisions=decisions,
                digest=source.sensor.optics.fingerprint(current))


def replay(ask,key):
    p,files,d = base.history(key)
    cache = {}
    def image(tag):
        if tag not in cache:
            row = d['observations']['arrival'] if tag=='arrival' else d[tag]
            cache[tag] = frame(p,files,tag,row)
        return cache[tag]
    packets = {}
    for tag,(section,origins,event) in schedule(d):
        now = image(tag)
        replies = {k:ask(CHOICE,(image(t),now)) for k,t in
                   zip(MODES[:4],(tag,'arrival',*origins),strict=True)}
        input_ids = [source.sensor.optics.fingerprint(image(t)) for t in ('arrival',*origins,tag)]
        item = compare(replies['loaded'],now,replies)
        check(len(set(input_ids))==4 and event['ids']==[input_ids[0],item['digest']],'changed exposure')
        if p.parent.name==exp.ID:
            check(replies['loaded']==event.get('initial_reply',event['reply']),'different calibrated direct')
        packets[tag] = dict(item,section=section,ids=input_ids,origins=list(origins),
                            original=event['timing']['functional'])
    return packets


def predict():
    spec = plan()
    check(not OUT.exists(),'already registered')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    rows = {}
    with (parent.exp.optics(),exp.route.development(),
          patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),
          parent.exp.integration.optical.hold.warm(source.sensor.ADAPTER.v.optical.PY,
                                           parent.exp.integration.optical.hold.WORKER) as ask):
        for key in KEYS:
            rows[key] = replay(ask,key)
            print(key,len(rows[key]),flush=True)
    check(plan()==spec,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    check(list(rows)==KEYS,'missing histories')
    results = {}
    for key,frames in rows.items():
        p,files,d = base.history(key)
        path = p/'support.npz'
        expected = dict(schedule(d))
        check(list(frames)==list(expected) and sha(path)==files[p.name+'/support.npz'],'changed steps')
        with np.load(path,allow_pickle=False) as pack:
            nodes = pack['nodes']
        scores = results[key] = {}
        for tag,v in frames.items():
            section,origins,event = expected[tag]
            check(section==v['section'] and list(origins)==v['origins'] and event['ids'][1]==v['digest'],
                  'different measurement')
            step = d[tag]['steps']
            ref,now = nodes[143],nodes[step-1]
            methods = v['measurements']
            observations = {}
            for mode,m in methods.items():
                t = physical.grade(m,ref,now)
                observations[mode] = dict(rows=m['rows'],mm=m['e_out_mm'],material=t)
            tests = []
            for mm,actions in zip(SHIFTS,v['decisions'],strict=True):
                modified = now.copy()
                vector = now[4:8,1]-now[4:8,14]
                modified[4:8,1] += mm*.001*vector/np.linalg.norm(vector,axis=1)[:,None]
                actual = {}
                for mode,m in methods.items():
                    grade = physical.grade(m,ref,modified)
                    actual[mode] = grade and grade['action']
                actual['agreement'] = actual['loaded']
                tests.append(dict(predicted=actions,actual=actual))
            delta = separation(v['rays']['self'],v['rays']['loaded'])
            scores[tag] = dict(step=step,section=section,original=v['original'],status=v['status'],
                differences_px=delta,observations=observations,tests=tests)
    return results


def stats(cases,method):
    counts = Counter()
    for item in cases:
        actual,predicted = item['actual'][method],item['predicted'][method]
        if predicted=='missing':
            counts['missing'] += 1
            continue
        check(actual is not None,'no material support')
        counts['correct'] += int(predicted==actual)
        counts['false_normal'] += int(predicted=='in_band' and actual!='in_band')
        counts['false_pull'] += int(predicted=='would_pull' and actual!='would_pull')
        counts['missed_veto'] += int(predicted in ('would_pull','in_band') and actual=='overstretch_veto')
    return dict(total=len(cases),**{k:counts[k] for k in ('missing','correct','false_normal','false_pull','missed_veto')})


def summarize(rows):
    check(list(rows)==KEYS,'incomplete comparison')
    frames = [v for h in rows.values() for v in h.values()]
    check(all(len(f['tests'])==len(SHIFTS) and all(list(t[k])==list(MODES) for t in f['tests']
              for k in ('predicted','actual')) for f in frames),'missing stress cases')
    def result(group):
        valid = [f for f in frames if group=='all' or f['section']==group]
        cases = [f['tests'][0] for f in valid]
        stress = [c for f in valid for c in f['tests'][1:]]
        errors = [max(f['differences_px'].values()) for f in valid if f['differences_px']]
        return dict(count=len(valid),comparable=len(errors),above_one_px=sum(z>1. for z in errors),
             status=dict(Counter(f['status'] for f in valid)),
             shadow_normal_at_refusal=sum(not f['original'] and f['tests'][0]['predicted']['agreement']=='in_band'
                                          for f in valid),
             observed={m:stats(cases,m) for m in MODES},shifted={m:stats(stress,m) for m in MODES})
    sections = {k:result(k) for k in (*PHASES,'all')}
    # Unanimity is a strict subset of the loaded votes, so this check also exposes lost decisions.
    tests = [v for f in frames for v in f['tests']]
    check(all(t['predicted']['agreement'] in ('missing',t['predicted']['loaded']) and
              t['actual']['agreement']==t['actual']['loaded'] for t in tests),'unanchored consensus')
    outcomes = [sections['all'][k] for k in ('observed','shifted')]
    losses = [v['loaded']['correct']-v['agreement']['correct'] for v in outcomes]
    def hazard(t):
        action = t['predicted']['loaded']
        return action in ('in_band','would_pull') and action!=t['actual']['loaded']
    blocked = sum(hazard(t) and t['predicted']['agreement']=='missing' for t in tests)
    return dict(sections=sections,histories=len(rows),lost_correct=losses,blocked=blocked,
                eligible=not any(losses) and blocked>0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed or scored')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report['sections']['all'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
