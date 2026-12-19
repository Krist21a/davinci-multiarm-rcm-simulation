"""Blind optical replay, followed by a separate mechanical audit of the locked stage."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_recovered_stage_v1 as capture
from run_phase4_recovered_stage_v1 import (OUT,ID,ROOT,HOME,parent,trial,BRANCHES,SLOTS,check,sha,emit,read)
import phase4_stage_views_audit as stage
from phase4_stage_views_audit import base,dual,stationary,wide,lock,spans,HD,WIDE,ARMS
import phase4_stage_conflict as prior
from phase4_stage_conflict_cross import exp,flow,detector

REPORT = OUT/'review'
INSTALL = '2835a001baf0d09ac4eb28d490df81dc08d88f66a208908e0caaeeff7521bed5'
TIMES = trial.TIMES
ORIGINS = dict(park=353,restart=484)
METHODS = ('previous','local','park','restart','both')


def plan(pins):
    batch = capture.registration()
    receipt = capture.INSTALL/'check.json'
    check(sha(receipt)==INSTALL and read(receipt)['start']==sha(capture.INSTALL/'registration.json')
          and read(capture.INSTALL/'registration.json')==batch and read(receipt)['exited']
          and parent.seal()==read(parent.OUT/'lock.json'),'changed source trial')
    groups = dict(zip(BRANCHES,pins,strict=True))
    sweeps = {}
    for group,pin in groups.items():
        root = OUT/group
        check(read(root/'registration.json')==capture.scheduled(batch,group)
              and sha(root/'lock.json')==pin and read(root/'lock.json')==capture.seal(root),'unsealed group')
        # The acquisition manifest covers room frames. Bind nested sweep packets separately.
        sweeps[group] = {p.relative_to(root).as_posix():sha(p) for n in SLOTS
                         for p in sorted((root/n/'sweep').glob('*.npz'))}
    modules = (capture,trial,stage,base,dual,stationary,stationary.eye,prior,prior.diagnostic,detector,
               exp,flow,wide,wide.field,wide.camera,stage.lab.policy)
    sources = [Path(__file__),flow.WORKER,flow.CALIBRATED,*(Path(m.__file__) for m in modules)]
    return dict(id=ID,physical=groups,installation=INSTALL,sweeps=sweeps,config=read(capture.SPEC),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                radii=batch['binding']['dual_confirmation']['radii'],authority=False,qualification=False)


def without_ms(item):
    if isinstance(item,dict):
        return {k:without_ms(v) for k,v in item.items() if k!='ms'}
    if isinstance(item,list):
        return [without_ms(v) for v in item]
    return item


def confirmed_report(report,radii):
    check(not report['authority'] and report['local']['ms']>0.,'bad report')
    verdict = trial.observer.decide(report['local'],report['pairs'],radii)
    check(all(report[k]==v for k,v in verdict.items()),'changed comparison')
    for key,pair in report['pairs'].items():
        measures = pair['measurements']
        x = stationary.assess(measures,report['local']['local'],radii)
        check(x==dict(report['states'][key],local=report['local']['local'],negative_controls=8)
              and pair['ms']>0. and pair['uncertainty']==stationary.eye.uncertainty.screen(
              {k:measures[k]['mm'] for k in stage.METHODS},radii),'inconsistent evidence')
    return verdict


def observe(ask,root,n,radii):
    files = read(root/'lock.json')
    folder = root/n
    d = read(dual.evidence(folder,files,'run.json'))
    if not d.get('fixture',{}).get('complete'):
        return None
    old = read(dual.evidence(parent.OUT/n,read(parent.OUT/'lock.json'),'run.json'))
    anchor = d['observations']['arrival']
    axes = anchor['call']['result']
    check(anchor['steps']==144 and axes['digest']==anchor['digest'] and
          list(d['stationary'])==list(HD),'unverified reference')
    keys = ('arrival','second_park','split_wide_0','recovery_4','split_wide_5','third_confirm')
    frames = {k:dual.image(folder,files,k,(anchor if k=='arrival' else d[k])['digest']) for k in keys}
    origin,loaded = exp.adjacent.PRIMARY(ask,None,frames['arrival'])
    check(all(loaded[k]==d['hold']['arrival'][k] for k in ('ids','reply')) and
          'flow_receipt' in loaded['reply'],'different reference')
    origins = trial.origin_frames(d,frames)
    prev = detector.source.select(frames['third_confirm'][:2],detector.source.axes(detector.CHOICE))
    result = {}
    for i,(tag,aux,tick) in enumerate(zip(HD,WIDE,TIMES,strict=True)):
        images = [dual.image(folder,files,k,d[k]['digest']) for k in (tag,aux)]
        _,_,event = detector.read(ask,origin,prev,images[0],True)
        if i==0:
            stopped = old['cycles']['2']['hold'][tag]
            def branches(x):
                return {k:v for k,v in x.items() if k not in ('timing','original','prior_timing')}
            check(branches(stopped)==branches(event) and not stopped['timing']['functional']
                  and not event['timing']['functional'],'original refusal not reproduced')
        _,direct = exp.adjacent.PRIMARY(ask,None,images[0])
        value = trial.observer.measure(trial.active.read_pair,axes,loaded['reply'],frames['arrival'],
                                       origins,images,direct['reply'],radii)
        live = d['stationary'][tag]
        check(live['tick']==tick==d[tag]['steps']==d[aux]['steps'] and live['ms']>0.
              and without_ms(live)==without_ms(dict(value,direct=direct['reply'],ids=direct['ids'],tick=tick))
              and confirmed_report(value,radii)==confirmed_report(live,radii),'live and replay disagree')
        result[tag] = dict(report=value,previous=prior.evidence(event),tick=tick,live_ms=live['ms'])
    return result


def predict(pins):
    params = plan(pins)
    REPORT.mkdir(exist_ok=False)
    emit(REPORT/'start.json',params)
    hd = exp.hd
    predictions = {}
    with (exp.wall.development(),patch.object(hd.hold,'WORKER',flow.CALIBRATED),flow.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for group in BRANCHES:
            predictions[group] = {}
            for n in SLOTS:
                predictions[group][n] = observe(ask,OUT/group,n,params['radii'])
                print('replayed',group,n,predictions[group][n] is not None,flush=True)
    check(params==plan(pins),'changed during replay')
    emit(REPORT/'predictions.json',predictions)
    emit(REPORT/'lock.json',lock(REPORT))
    print('seal',sha(REPORT/'lock.json'),flush=True)


def prefix(root,name,d,r,a,images,sweeps):
    x,b,old,old_images = base.read_case(parent.OUT,name)
    trial.active.confirmed(d)
    capture.bridge.confirmation(d)
    c,y = d['cycles']['2'],x['cycles']['2']
    rec = d['recovery']
    check(not x[HD[0]]['consumed'] and d[HD[0]]['passive'] and b['outcome']=='rejected'
          and len(b['tracking'])==len(b['monitor'])==TIMES[0] and rec['steps']==484
          and rec['requests']==3 and rec['travel_m']==.0015 and rec['epoch']==63
          and len(rec['events'])==32 and len(rec['increments'])==126,'not the recovered checkpoint')
    extra = {k+'.npz' for k in HD[1:]+WIDE[1:]}
    check(extra.issubset(images),'incomplete stage views')
    shots = {k:v for k,v in images.items() if k not in extra}
    shots['dual_third_stage.npz'] = shots.pop(WIDE[0]+'.npz')
    for k,v in sweeps.items():
        if k.startswith(name+'/'):
            check(sha(root/k)==v,'changed sweep')
            shots[k.split('/',1)[1]] = v
    match = dict(seed=x['seed']==d['seed'],pictures=shots==old_images,
        controller=r['physics_sha256']==r['controller_sha256']==b['physics_sha256']==b['controller_sha256'],
        axes=all(np.array_equal(old[k],a[k]) for k in ('u','v')),
        nodes=np.array_equal(old['nodes'],a['nodes'][:515]),tcp=np.array_equal(old['tcp'],a['tcp'][:515]),
        support=r['monitor'][:515]==b['monitor'],tracking=r['tracking'][:515]==b['tracking'],
        commands=bool(r['moves']) and r['moves']==b['moves'],
        recovery=all(rec[k]==x['recovery'][k] for k in ('events','increments','observed','requests','travel_m')),
        cycle=c['actions']==y['actions'] and len(c['actions'])==2,
        pairs=d['pair']['accepted'] and d['pair']['token']==x['pair']['token']==[0,4] and
              all(d[k]['accepted'] and x[k]['verdict']==d[k]['verdict'] for k in ('second','third')),
        observations=list(c['hold'])==list(y['hold'])[:2] and list(x['hold'])==list(d['hold'])
              and all(v[k]['reply']==w[k]['reply'] for v,w in
                      ((d['hold'],x['hold']),(c['hold'],y['hold'])) for k in v),
        views=all(d[k]['digest']==x[k]['digest'] for k in HD[:1]+('third_confirm',))
              and d[WIDE[0]]['digest']==x['dual_third_stage']['digest'])
    diff = sorted(k for k in shots.keys()|old_images.keys() if shots.get(k)!=old_images.get(k))
    return dict(flags=match,matched=all(match.values()),seed=d['seed'],images=len(shots),different=diff,
                motions=len(r['moves']),steps=515,confirmations=[d[k]['steps'] for k in rec['observed'][-2:]])


def shutters(d,r,root,files,i):
    tag,aux,tick = HD[i],WIDE[i],TIMES[i]
    hd,z = d[tag],d[aux]
    p,lens,stamp = z['before'],z['lens'],z['stamp']
    verify = d['third']
    check(z['serial']==22+i and z['closures']==2 and z['steps']==tick==hd['steps'] and z['anchor']==tag
          and stamp==hd['stamp']==r['monitor'][tick-1]['time_s'] and z['paired']==hd['digest']
          and abs(stamp-d[HD[0]]['stamp']-.05*(tick-515))<1.e-7
          and z['entropy']==[d['seed'],wide.fixture.START,22+i] and p==z['after']
          and z['clock']==wide.camera.assess(True,z['clock']['ms'])
          and sha(base.source(root,files,aux+'.npz'))==z['sha256']
          and sha(base.source(root,files,tag+'.npz'))==hd['sha256']
          and hd['shutter']['stamp']==stamp and hd['shutter']['sensor']==verify['sensor'],'unbound exposure')
    if i:
        check(hd['shutter']==dict(sensor=verify['sensor'],stamp=stamp,serial=5+i,
              role='support',entropy=[d['seed'],353,5+i]) and hd['capture_ms']>0.,'unbound supplemental HD')
        trial.fixture.lens.validate(hd['lens'],stamp)
    wide.validate(p,verify,stamp)
    mat = np.asarray(p['head']).reshape(3,4)
    trial.s.at((mat[:,:3],mat[:,3]),verify['returned'])
    check(lens['start']==stamp and lens['restored'] is True
          and wide.field.base.matches(lens['original'],wide.field.REVIEW)
          and wide.field.base.matches(lens['wide'],wide.field.FIELD)
          and lens['wide']==[*p['size'],p['angle']]
          and wide.field.base.matches(lens['final'],tuple(lens['original'])),'changed lens')
    return [hd['digest'],z['digest']]


def comparison(a,tick,origin,loaded):
    nodes,tcp,u = a['nodes'],a['tcp'],a['u']
    relative = spans(nodes[origin-1],nodes[tick-1])
    arms = (1000.*((tcp[tick-1,:,:,3]-tcp[origin-1,:,:,3])@u)*[1.,-1.]).tolist()
    required = dict(full_change=relative['full']['action']=='in_band',arms=all(abs(v)<=.12 for v in arms),
                    **{k:v['action']=='in_band' for k,v in loaded.items()})
    return dict(arms=arms,relative=relative,required=required,reference=all(required.values()))


def grade(group,n,pred,params):
    root = OUT/group
    files = read(root/'lock.json')
    if pred is None:
        r = read(base.source(root/n,files,'result.json'))
        check(r['outcome']!='completed','missing prediction')
        return dict(complete=False,steps=len(r.get('monitor',[])),reason=r.get('error',r['outcome']))
    d,r,a,images = base.read_case(root,n)
    check(list(pred)==list(HD) and d['state']=='RECOVERED_STAGE_FIXTURE_CLOSED','unexpected state')
    prior_match = prefix(root,n,d,r,a,images,params['sweeps'][group])
    with patch.multiple(stage,START=515,END=527,TICKS=TIMES):
        physical = stage.physical(SimpleNamespace(OUT=root),n,d,r,a,group)
    ids = [d['observations']['arrival']['digest']]
    anchors = {k:[d[tag]['digest'] for tag in tags] for k,tags in
               [('park',('second_park','split_wide_0')),('restart',('recovery_4','split_wide_5'))]}
    rows = []
    for i,(tag,tick) in enumerate(zip(HD,TIMES,strict=True)):
        current = shutters(d,r,root/n,files,i)
        x = pred[tag]
        v = x['report']
        result = confirmed_report(v,params['radii'])
        check(x['tick']==tick and x['live_ms']==d['stationary'][tag]['ms'] and
              v['local']['images']==[ids[0],current[0]] and
              all(v['pairs'][k]['images']==[ids[0],*pair,*current] for k,pair in anchors.items()),
              'wrong temporal alignment')
        ids.extend(current)
        loaded = spans(a['nodes'][143],a['nodes'][tick-1])
        actual = {k:comparison(a,tick,ref,loaded) for k,ref in dict(ORIGINS,entry=515).items()}
        digest = sha256()
        for k in ('nodes','tcp'):
            digest.update(a[k][:tick].tobytes())
        # Both candidates use the same pre-relaxation physical reference when scored.
        rows.append(dict(tick=tick,images=current,history=digest.hexdigest(),loaded=loaded,actual=actual,
            reference=actual['park']['reference'],tests=dict(previous=x['previous']['accepted'],**result['tests']),
            previous=x['previous'],states=result['states'],local=v['local']['local'],live_ms=x['live_ms'],
            pairs={k:without_ms(q) for k,q in v['pairs'].items()}))
    return dict(complete=True,steps=len(a['nodes']),prefix=prior_match,rows=rows,physical=physical)


def metrics(rows):
    normal = sum(x['reference'] for x in rows)
    methods = {}
    for k in METHODS:
        accepted = [x for x in rows if x['tests'][k]]
        true = sum(x['reference'] for x in accepted)
        methods[k] = dict(accepted=len(accepted),true=true,false=len(accepted)-true,missed=normal-true)
    return dict(n=len(rows),normal=normal,abnormal=len(rows)-normal,methods=methods,
                within_200_ms=sum(x['live_ms']<=200. for x in rows),
                reference_disagreement=sum(x['reference']!=x['actual']['restart']['reference'] for x in rows),
                distinct_histories=len({x['history'] for x in rows}))


def validate(row,radii):
    x = row
    check(list(x['tests'])==list(METHODS) and all(type(v) is bool for v in x['tests'].values())
          and x['previous']['accepted']==x['tests']['previous'] and not x['previous']['authority']
          and x['live_ms']>0. and len(x['history'])==64,'changed stage evidence')
    verdict = trial.observer.decide(dict(images=[x['pairs']['park']['images'][0],x['images'][0]],
           local=x['local'],negatives=2),x['pairs'],radii)
    check(x['states']==verdict['states'] and x['tests']==dict(previous=x['previous']['accepted'],
          **verdict['tests']) and x['reference']==x['actual']['park']['reference']
          and all(p['images'][-2:]==x['images'] for p in x['pairs'].values()),'changed decision')
    for ref in x['actual'].values():
        req = ref['required']
        check(len(ref['arms'])==2 and np.isfinite(ref['arms']).all() and
              req==dict(full_change=ref['relative']['full']['action']=='in_band',
                  arms=all(abs(v)<=.12 for v in ref['arms']),
                  **{k:v['action']=='in_band' for k,v in x['loaded'].items()})
              and ref['reference']==all(req.values()),'changed reference')
        for m in (*x['loaded'].values(),*ref['relative'].values()):
            check(np.isfinite([m['mm'],m['mad']]).all() and m['mad']>=0. and
                  m['action']==('dispersion' if m['mad']>.15 else 'would_pull' if m['mm']>.12
                  else 'overstretch_veto' if m['mm']<-.12 else 'in_band'),'unbound displacement')


def summarize(cases,radii):
    check(list(cases)==list(BRANCHES) and all(list(x)==list(SLOTS) for x in cases.values()),'missing cases')
    all_cases = [c for group in cases.values() for c in group.values()]
    complete = [c for c in all_cases if c['complete']]
    matched = [c for c in complete if c['prefix']['matched']]
    samples = []
    for c in complete:
        p = c['prefix']
        check(c['steps']==527 and p['matched']==all(p['flags'].values()) and p['confirmations']==[483,484]
              and len(c['physical']['edges'])==10 and [x['tick'] for x in c['rows']]==list(TIMES)
              and [s['tick'] for s in c['physical']['samples']]==list(range(516,528))
              and len({k for x in c['rows'] for k in x['images']})==6,'changed checkpoint')
        for i,row in enumerate(c['rows']):
            validate(row,radii)
            if i:
                mm = c['physical']['samples'][i*6-1]['mm']
                check(np.allclose(row['actual']['entry']['arms'],-np.asarray(mm),rtol=0.,atol=1.e-8),
                      'changed applied stimulus')
        samples.extend(s[a] for s in c['physical']['samples'] for a in ARMS)
    check(all(q['kept']>=3 and q['deep']>=2 and 0.<=q['drift_mm']<.15 and
              q['deepest_mm']>=2.5 for q in samples),'changed support')
    rows = [x for c in matched for x in c['rows']]
    paired = len(matched)==8 and all(len({tuple(cases[k][n]['rows'][0]['images']) for k in BRANCHES})==1
                                    for n in SLOTS)
    totals = metrics(rows)
    holds = [x for c in cases['hold'].values() if c['complete'] and c['prefix']['matched'] for x in c['rows']]
    eligible = {k:paired and totals['abnormal']>0 and totals['methods'][k]['false']==0 and
                 all(x['reference'] and x['tests'][k] for x in holds) for k in ('park','restart','both')}
    # Repeated starting exposures are shown separately from all post-intervention comparisons.
    return dict(attempts=len(all_cases),complete=len(complete),matched=len(matched),paired=paired,
        steps=sum(c['steps'] for c in all_cases),verified_bites=2*len(complete),pairs=6*len(complete),
        observations=len(complete)*3,negative_controls=len(complete)*3*(2+2*(4+8)),
        min_deep=min((v['deep'] for v in samples),default=None),
        min_retained=min((v['kept'] for v in samples),default=None),
        min_deepest_mm=min((v['deepest_mm'] for v in samples),default=None),
        worst_slip_mm=max((v['drift_mm'] for v in samples),default=None),
        all_frames=totals,post=metrics([r for r in rows if r['tick']>515]),
        times={str(t):metrics([x for x in rows if x['tick']==t]) for t in TIMES},
        endpoints={g:metrics([c['rows'][-1] for c in v.values() if c['complete'] and c['prefix']['matched']])
                   for g,v in cases.items()},hold=metrics(holds),further_review=eligible,
        authority=False,autonomous_completions=0,qualification=False,independent_trials=0)


def score(pin):
    params = read(REPORT/'start.json')
    check(sha(REPORT/'lock.json')==pin and lock(REPORT)==read(REPORT/'lock.json') and
          params==plan(params['physical'].values()) and not (REPORT/'scores.json').exists(),'changed replay')
    predictions = read(REPORT/'predictions.json')
    cases = {k:{n:grade(k,n,v,params) for n,v in seq.items()} for k,seq in predictions.items()}
    result = summarize(cases,params['radii'])
    check(params==plan(params['physical'].values()) and read(REPORT/'lock.json')==lock(REPORT),
          'changed inputs')
    emit(REPORT/'scores.json',cases)
    emit(REPORT/'summary.json',dict(result,lock=pin,scores=sha(REPORT/'scores.json'),physical=params['physical']))
    print('seal',sha(REPORT/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',nargs=4)
    mode.add_argument('--score')
    args = p.parse_args()
    predict(args.predict) if args.predict else score(args.score)
