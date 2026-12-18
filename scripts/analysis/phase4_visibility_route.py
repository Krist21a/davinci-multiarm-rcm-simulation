"""Isolated integrated READ audit. Zoom is a visibility decision before any geometric permission."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_fixed_zoom_audit as extra
import phase4_preload_noise as noise
import phase4_reference_route as bench
import phase4_distal_series as series
import run_phase4_visual_resume_v16 as exp
from phase4_reference_route import paused,host,channel,route
from phase4_fixed_zoom_audit import (ROOT,HOME,DATA,base,window,screen,SLOTS,KEYS,read,sha,check,emit,lock)

ID = 'phase4_visibility_route_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_visibility_route_worker.py'
PINS = ('6e0476cc3b95b95f012fab3297a56d3d411ecbaf91796d121327fa8903208c3b','8da0139c376bd381f2ff626c4f2b4cbcc4d0d9e1a4aa37c60eda72d694487e76')
BLOCK = 733921
N = 16


def plan():
    files = [Path(__file__),WORKER,Path(bench.__file__),Path(route.__file__),Path(paused.__file__),
        Path(exp.__file__),Path(series.__file__),Path(series.original.__file__),Path(series.live.__file__)]
    files.extend(WORKER.with_name(n+'.py') for n in ('phase4_bank_route_worker','phase4_reference_route_worker',
        'phase4_paused_review_worker','s2c_online_perception_v1','s1b_reader_v4_1','s1b_reader_v3_1'))
    for mod,pin in zip((extra,noise),PINS,strict=True):
        p = HOME/mod.ID
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and s['scores']==sha(p/'scores.json')
              and s['lock']==sha(p/'lock.json') and read(p/'start.json')==mod.plan(),'unverified support')
        files.extend([Path(mod.__file__),p/'summary.json',p/'scores.json',p/'lock.json',p/'start.json'])
    keys = screen.plan()['keys']+extra.CASES
    sources = extra.plan()['sources']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(len(keys)==len(set(keys))==368 and BLOCK>=noise.BLOCK+4*noise.REPEATS,'invalid cohort')
    return dict(id=ID,keys=keys,parents=list(PINS),sources=sources,noise_block=BLOCK,draws=N,
        design='Development only. One original exposure. Before depth testing route only a missing '
               'entry landmark among the first three pairs with all native paired masks supported '
               'and no native connected gap of two or more pixels. Otherwise retain native. Use '
               'one geometric test, all original checks, native depth, one raw unscaled token and '
               'no zoom on post-cut measurements. Exercise all 368 historical frames as references. '
               'Require no lost positive, no false intact on the 244 post-cut frames and an initial '
               'gain. Preserve unsupported refusals. Replay the four complete V16 histories including '
               'the narrow observer and compare all optical outputs except clocks and routing metadata. '
               'Reapply 16 fresh matched noise draws per band on the original V16 and V5 images for '
               'sensitivity only. No new trajectory, action, qualification or 200 ms veto.')


def frames():
    for key in screen.archive.KEYS:
        for tag,pair,pixels in screen.archive.observations(key):
            yield key+'/'+tag,pair,pixels
    for name in window.CASES+extra.CASES:
        key,tag = name.rsplit('/',1)
        p,files,d = base.history(key)
        yield name,d[tag],window.image(p,files,d,tag)[0]


def repeats():
    for key in KEYS:
        n,slot = key.split('/')
        pair = base.history(key)[2]['pair']
        (rgb,z),_,seed = noise.frame(key)
        for j in range(N):
            draw = BLOCK+N*list(SLOTS).index(slot)+j
            yield key+'/'+str(draw),pair,(rgb,noise.render(z,seed,draw))


def query(pipe,pair,pixels):
    check(pipe.request(dict(reset=True))==dict(reset=True),'stale observer')
    R,t = exp.sensor.validate_camera(pair)
    start = perf_counter_ns()
    row = host.wide_read(pipe,pixels,(0,4),True,dict(R=R,t=t))
    elapsed = (perf_counter_ns()-start)*1.e-6
    check(pipe.request(dict(commit=False,tick=4,state='READ'))==dict(committed=False),'retained token')
    return dict(report=row,digest=host.optics.fingerprint(pixels),ms=elapsed)


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    rows,draws,chronology = {},{},{}
    with (patch.object(paused,'WORKER',WORKER),paused.development(),paused.distal.optical(),
          channel()[0]() as pipe):
        check(channel()[1]==WORKER,'wrong optical worker')
        for name,pair,pixels in frames():
            check(name==spec['keys'][len(rows)],'changed input order')
            rows[name] = query(pipe,pair,pixels)
            if len(rows)%100==0:
                print('frames',len(rows),flush=True)
        for key,pair,pixels in repeats():
            draws[key] = query(pipe,pair,pixels)
        print('repeat exposures',len(draws),flush=True)
        models,selection = series.paired.host.parameters()
        with (patch.object(exp.sensor,'OUT',exp.OUT),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS),
              series.narrow.channel(models,selection) as camera):
            for slot in SLOTS:
                p,files,_ = base.history(exp.ID+'/'+slot)
                chronology[slot] = series.pixels(exp,p,files,pipe,camera)
    check(plan()==spec and list(rows)==spec['keys'] and len(draws)==N*8,'incomplete sweep')
    emit(OUT/'predictions.json',dict(frames=rows,repeats=draws,history=chronology))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(proof):
    check(isinstance(proof,dict) and set(proof)=={'visible','banks','gap','scale'}
          and all(type(proof[k]) is bool for k in ('visible','banks','gap')),'invalid optical receipt')
    routed = not proof['visible'] and proof['banks'] and not proof['gap']
    check(type(proof['scale']) is float and proof['scale']==(1.125 if routed else 1.),'invalid scale')
    return routed


def measure(item,h):
    r = item['report']
    route.verify(r)
    check(item['digest']==h and r['reference'] and r['state']=='READ' and (r['epoch'],r['tick'])==(0,4)
          and r['attempt_at_pause']==1 and r['retry_cause'] is None and r['sampling']['calls']==1
          and r['action']==r['raw_action']==r['certificate'] and r['action'] in
          ('UNCUT','UNKNOWN','BELOW_CERT','TARGET_CERT'),'bad observation')
    if r['action']=='UNCUT':
        check(r['sampling']['rays']>0 and r['interval_mm'] is None and r['s_hat_mm'] is None,
              'missing depth or unexpected localization')
    verify(r['visibility_route'])
    return dict(digest=h,intact=r['action']=='UNCUT',proof=r['visibility_route'],
                ms=max(item['ms'],r['wall_ms'],r['ready_to_reply_ms']))


def compare(slot,views):
    _,_,d = base.history(exp.ID+'/'+slot)
    check(list(views)==list(window.VISITS),'lost sequential reading')
    def core(row):
        return {k:v for k,v in row.items() if not k.endswith('_ms') and k not in ('post_bite_mm','visibility_route')}
    summary = {}
    for tag,obs in views.items():
        actual,old = obs['wide'],d[tag]
        route.verify(actual)
        if tag=='pair':
            check(not verify(actual['visibility_route']),'unexpected baseline route')
        else:
            check('visibility_route' not in actual,'changed post-cut reader')
        summary[tag] = dict(wide=obs['wide_hash']==old['wide_hash'] and core(actual)==core(old['wide']),
            narrow=obs['narrow_hash']==old['narrow_hash'] and obs['narrow']['result']==old['narrow']['result'],
            action=actual['action'],mm=actual['s_hat_mm'],interval=actual['interval_mm'])
    return summary


def grade(raw):
    reference = read(HOME/screen.ID/'scores.json')
    others = read(HOME/extra.ID/'scores.json')['frames']
    scored = {}
    check(list(raw['frames'])==list(reference)+list(others) and list(raw['history'])==list(SLOTS),
          'incomplete history')
    for k,v in raw['frames'].items():
        if k in reference:
            parent = reference[k]
            native,zoom = [parent['intact'][i] for i in (2,4)]
        else:
            parent = others[k]
            native,zoom = parent['native'],parent['zoom']
        r = measure(v,parent['digest'])
        check(r['intact']==(zoom if verify(r['proof']) else native),'isolated read disagreement')
        scored[k] = dict(r,native=native)
    draws = {k:measure(raw['repeats'][k],host.optics.fingerprint(pixels)) for k,_,pixels in repeats()}
    check(list(draws)==list(raw['repeats']),'unmatched repeats')
    return dict(frames=scored,repeats=draws,history={k:compare(k,v) for k,v in raw['history'].items()})


def summarize(rows):
    frames,draws,history = rows['frames'],rows['repeats'],rows['history']
    check(list(frames)==plan()['keys'] and list(history)==list(SLOTS)
          and len({v['digest'] for v in [*frames.values(),*draws.values()]})==368+N*8,'incomplete inputs')
    for v in [*frames.values(),*draws.values()]:
        verify(v['proof'])
        check(type(v['intact']) is bool and np.isfinite(v['ms']) and v['ms']>0.,'invalid observation')
    groups = {}
    for key in KEYS:
        i = list(SLOTS).index(key.split('/')[1])
        series_keys = [key+'/'+str(BLOCK+N*i+j) for j in range(N)]
        check([k for k in draws if k.startswith(key+'/')]==series_keys,'missing noise draw')
        values = [draws[k] for k in series_keys]
        groups[key] = dict(zoom=sum(verify(v['proof']) for v in values),intact=sum(v['intact'] for v in values))
    entries = [v for k,v in frames.items() if k.endswith('/pair')]
    cuts = [v for k,v in frames.items() if not k.endswith('/pair')]
    check((len(entries),len(cuts))==(124,244) and all(type(v['native']) is bool for v in frames.values())
          and all(list(h)==list(window.VISITS) for h in history.values()),'missing image class')
    same = sum(v['wide'] and v['narrow'] for sequence in history.values() for v in sequence.values())
    def count(group):
        return dict(n=len(group),zoom=sum(verify(v['proof']) for v in group),native=sum(v['native'] for v in group),
            intact=sum(v['intact'] for v in group),lost=sum(v['native'] and not v['intact'] for v in group))
    first,post = count(entries),count(cuts)
    ms = [v['ms'] for v in frames.values()]
    return dict(entry=first,post=post,same_history=same,sensitivity=groups,
        eligible=same==20 and not first['lost'] and first['intact']>first['native'] and post['intact']==0,
        within_200_ms=sum(t<=200. for t in ms),p95_ms=float(np.percentile(ms,95)),max_ms=max(ms),
        authority=False,qualification=False,new_trajectories=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed route')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print(s,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(sys.argv[2])
