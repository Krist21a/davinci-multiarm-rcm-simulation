"""Explain the measured wide reading using original image coordinates and measured bank stations."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from phase4_surface_reference import (HOME,trial,host,base,previous,SETTING,REFERENCE,native,SLOTS,
                                       check,read,sha,emit,ROOT)
import run_phase4_surface_review as live
from run_phase4_surface_review import optics as study

ID = 'phase4_frontier_trace_v1'
OUT = trial.DATA/ID
PIN = '5061c7803adc269ba3f31b0b4dcbca884e9642e6466c707a0dbf35cf5d89e70c'
WORKER = ROOT/'scripts/learn/phase4_frontier_trace_worker.py'
GROUPS = (*study.GROUPS[-5:],live.ID)
NAMES = [(k,n) for k in GROUPS for n in SLOTS]
MISSING = [(k,n) for k,n in study.MISSING if k in GROUPS]
BASE = HOME/live.ID
CONTROL = GROUPS[0]


def registration():
    summary = read(BASE/'audit/summary.json')
    check(sha(BASE/'audit/summary.json')==PIN and not summary['passed'] and summary['verified_bites']==4
          and summary['second_verified']==3 and summary['pipeline']['matched']==8,'changed refusal')
    sources = dict(read(BASE/'registration.json')['acquisition_sources'])
    check(len(set(NAMES))==24 and len(set(MISSING))==2 and len(set(GROUPS))==6,'changed cohort')
    files = [Path(__file__),WORKER,study.WORKER,live.SPEC,Path(live.__file__),Path(study.__file__),
             WORKER.with_name('s2u3b1_slit_reader_v5_1.py'),WORKER.with_name('s2u3b_slit_reader_v5.py')]
    for k in GROUPS:
        folder = HOME/k
        report = read(folder/'audit/summary.json')
        check(report['physical']==sha(folder/'lock.json') and report['scores']==sha(folder/'audit/scores.json')
              and report['lock']==sha(folder/'audit/lock.json')
              and read(folder/'lock.json')['registration.json']==sha(folder/'registration.json'),
              'changed review')
        for key in ('registration','lock','audit/scores','audit/lock','audit/summary'):
            p = folder/(key+'.json')
            check(sha(p)==sha(trial.DATA/k/(key+'.json')),'different archive')
            files.append(p)
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==p for k,p in sources.items()),'source changes')
    return dict(id=ID,source=PIN,sources=sources,names=[list(p) for p in NAMES],missing=[list(p) for p in MISSING],
                authority=False,new_families=0,qualification=False,
                design='Retrospective attribution on all six disjoint P1 post-bite cohorts since the aligned '
                       'wide calibration. Preserve two pre-bite stops. A passive geometry tap reads the exact '
                       'unmodified frontier, tile, optical station midpoints and depths. Require all 22 existing '
                       'post-bite measurements, intervals, actions and joint decisions to match live records. '
                       'Recover each measured segment and depth projection independently. Compare to the first '
                       'available aligned image of the same mount. Split the signed displacement equally over '
                       'the two orders of substituting the measured frontier and the measured station map. '
                       'Extrapolated values explain a fixed segment only and can never issue a decision. '
                       'Keep the original 0.80 mm interlock, its actual projected midpoint and both WORK reads. '
                       'No image corrections, changes to vetoes, outcomes, permission, re-exposures or motion.')


def images(k,n):
    if k!=live.ID:
        return study.images(k,n)
    with patch.object(trial.camera,'VIEWS',native.camera.VIEWS):
        return previous.prior.history(k,n)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    with (study.channel(WORKER)() as pipe,
          patch.multiple(previous,SETTINGS=[REFERENCE,SETTING],compact=base.response)):
        for k,n in NAMES:
            log,frames = images(k,n)
            check(('second' not in frames)==((k,n) in MISSING),'different available frames')
            station = read(HOME/k/'registration.json')['station']
            records[k+'/'+n] = previous.series(pipe,models,selection,station,(model,limits),(log,frames),SETTING)
            print(k,n,flush=True)
    check(registration()==plan,'different plan')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def project(chart,point):
    a,b = np.asarray(chart['uv'],float)
    u,v = chart['depth']
    i,j = chart['stations']
    line = b-a
    check(np.isfinite([a,b,point]).all() and 0.<u<.30 and 0.<v<.30 and line@line>=.25
          and type(i) is int and type(j) is int and 0<=i<j<=5,'bad segment')
    f = float((np.asarray(point)-a)@line/(line@line))
    den = (1.-f)/u+f/v
    check(den>0.,'invalid projection')
    mm = 2.*(i+(f/v)/den*(j-i))
    return mm,float(np.linalg.norm(point-a-f*line)),f


def segment(t):
    ids = t['stations']
    check(len(ids)==len(t['uv'])==len(t['depth'])>=3 and sorted(set(ids))==ids
          and np.allclose(np.mean(t['lips'],axis=0),t['target'],atol=1.e-5,rtol=0.),'invalid frontier')
    options = []
    for i in range(len(ids)-1):
        chart = {key:t[key][i:i+2] for key in ('uv','depth','stations')}
        mm,lateral,f = project(chart,t['target'])
        if (0.<=f<=(1.08 if ids[i+1]==5 else 1.) and abs(mm-t['mm'])<1.e-5
                and abs(lateral-t['lateral'])<1.e-5):
            options.append(chart)
    check(len(options)==1,'missing or ambiguous projection')
    return options[0]


def attribute(old,new):
    a,b = segment(old),segment(new)
    p,q = old['target'],new['target']
    previous_mm,cross_a = (project(a,v)[0] for v in (p,q))
    cross_b,current = (project(b,v)[0] for v in (p,q))
    frontier = .5*((cross_a-previous_mm)+(current-cross_b))
    stations = .5*((cross_b-previous_mm)+(current-cross_a))
    check(abs(frontier+stations-(new['mm']-old['mm']))<2.e-5,'unexplained change')
    return dict(segment=b,delta_mm=new['mm']-old['mm'],frontier_mm=frontier,stations_mm=stations,
                shift_px=(np.asarray(q)-p).tolist())


def comparison(second):
    w = second['wide']['s_hat_mm']
    obs = second['narrow']['result']
    narrow = sum(obs['bounds_mm'])/2.
    work,post = second['work']['mm'],second['work']['post_mm']
    check(np.isfinite([w,narrow,work,post]).all(),'missing witness')
    residual = max(abs(x-y) for x in (w,narrow) for y in (w,work,post))
    return dict(primary=w,narrow_midpoint=narrow,narrow_point=obs['mm'],work=work,post=post,
                max_gap=residual,conflict=residual>.80)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed trace')
    records = read(OUT/'predictions.json')
    check(list(records)==[k+'/'+n for k,n in NAMES],'wrong observations')
    rows,originals = {},{}
    for (k,n),(key,seq) in zip(NAMES,records.items(),strict=True):
        log,frames = images(k,n)
        check(list(seq)==list(frames) and seq['pair']['accepted'],'untraced exposure or missing reference')
        audit = read(HOME/k/'audit/scores.json')[n]
        if (k,n) in MISSING:
            check(not audit['bite'] and not audit['second'],'changed pre-bite refusal')
            rows[key] = None
            continue
        event = seq['second']
        row = event['row']
        t, = row['trace']
        second = log['second']
        q = audit['second']
        c = comparison(second)
        check(audit['bite']['exact_three'] and audit['bite']['passed'] and q['matched']
              and event['digest']==second['wide_hash'] and event['accepted']==q['accepted']==second['accepted']
              and row['action']==q['wide'] and row['s_hat_mm']==t['mm']==q['wide_mm']==c['primary']
              and row['interval_mm']==q['interval_mm'] and c['narrow_point']==q['narrow_mm']
              and c['conflict']==(not q['accepted']) and event.get('refusal')==q['refusal'],
              'changed live measurement')
        if k==CONTROL:
            originals[n] = t
        rows[key] = dict(trace=t,comparison=c,accepted=event['accepted'],refusal=event.get('refusal'),
                         **attribute(originals[n],t))
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


def summarize(rows):
    check(list(rows)==[k+'/'+n for k,n in NAMES] and
          {k for k,v in rows.items() if v is None}=={k+'/'+n for k,n in MISSING},'wrong denominator')
    present = {k:v for k,v in rows.items() if v is not None}
    conflicts = []
    for k,v in present.items():
        reference = rows[CONTROL+'/'+k.split('/')[1]]['trace']
        check(all(v[name]==value for name,value in attribute(reference,v['trace']).items())
              and v['accepted'] is (not v['comparison']['conflict'])
              and v['comparison']['conflict']==(v['comparison']['max_gap']>.80),'changed attribution')
        if v['comparison']['conflict']:
            conflicts.append(k)
    return dict(traced=len(present),missing=len(MISSING),conflicts=conflicts,authority=False,
                qualification=False,new_families=0,
                largest_change=max(present,key=lambda k:abs(present[k]['delta_mm'])))


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
