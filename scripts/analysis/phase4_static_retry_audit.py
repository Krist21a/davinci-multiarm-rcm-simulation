"""Rebuild each independent optical repeat before opening the physical record."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_static_retry_v2 as run
from run_phase4_static_retry_v2 import (trial,parent,source,ROOT,HOME,DATA,SLOTS,OUT,ID,read,sha,emit,check)
import phase4_recovered_stage_audit as previous
from phase4_recovered_stage_audit import (stage,base,wide,dual,flow,exp,HD,WIDE,TIMES,ARMS,
                                          spans,lock,detector,prior,comparison,confirmed_report)
from phase4_static_retry import eye,extra_names,OFFSETS,ORDERS,SIGNS

REPORT = OUT/'review'
INSTALL = '4f3b387a61655aa0b4a016eec214dda13c3e17bab33ea1a09891217addf7f718'


def plan(pin):
    batch = run.registration()
    receipt = run.INSTALL/'check.json'
    check(read(run.INSTALL/'registration.json')==batch==read(OUT/'registration.json')
          and sha(receipt)==INSTALL and read(receipt)['start']==sha(run.INSTALL/'registration.json')
          and read(receipt)['exited'] and parent.seal()==read(parent.OUT/'lock.json')
          and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==run.seal(),'changed source')
    paths = [Path(__file__),flow.CALIBRATED,*(Path(q.__file__) for q in (run,trial,eye,previous,
             stage,base,dual,flow,exp,previous.stationary,previous.stationary.eye,prior,eye.peak,
             detector,stage.lab.policy))]
    return dict(id=ID,physical=pin,installation=INSTALL,config=read(run.SPEC),
                radii=batch['binding']['dual_confirmation']['radii'],
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False)


def core(event):
    return {k:v for k,v in event.items() if k not in ('timing','original','prior_timing')}


def rebuild(ask,folder,files,d,ref,prev,frames,loaded,origins,radii,tags,stored):
    hd,lo = [dual.image(folder,files,key,d[key]['digest']) for key in tags]
    axes = d['observations']['arrival']['call']['result']
    _,_,event = detector.read(ask,ref,prev,hd,True)
    _,photo = exp.adjacent.PRIMARY(ask,None,hd)
    check(core(event)==core(stored['event']) and prior.evidence(event)==stored['reading']['original']
          and photo['ids']==[event['ids'][1]]*2 and photo['reply']==stored['direct']
          and d[tags[0]]['stamp']==d[tags[1]]['stamp'] and stored['ms']>0.,'different HD branches')
    report = eye.observer.measure(trial.active.read_pair,axes,loaded,frames['arrival'],origins,
                                  [hd,lo],photo['reply'],radii)
    peaks = eye.peak.observe(origins['restart'][1],lo,np.array(axes['u'],float))
    check(previous.without_ms(report)==previous.without_ms(stored['optical'])
          and previous.without_ms(peaks)==previous.without_ms(stored['peaks'])
          and confirmed_report(report,radii)==confirmed_report(stored['optical'],radii),
          'optical replay not identical')
    decision = eye.evidence(report,peaks,prior.evidence(event),radii)
    check(decision==stored['reading'],'replay decision different')
    return dict(tags=list(tags),reading=decision,optical=report,peaks=peaks,live_ms=stored['ms'],
                rgb=[sha256(x[0].tobytes()).hexdigest() for x in (hd,lo)],
                depth=[sha256(x[1].tobytes()).hexdigest() for x in (hd,lo)])


def observe(ask,n,radii):
    files = read(OUT/'lock.json')
    folder = OUT/n
    d = read(dual.evidence(folder,files,'run.json'))
    if not d.get('fixture',{}).get('complete'):
        return None
    orig = read(dual.evidence(parent.OUT/n,read(parent.OUT/'lock.json'),'run.json'))
    a = d['observations']['arrival']
    check(a['steps']==144 and a['digest']==a['call']['result']['digest']
          and list(d['static_retry'])==list(HD),'different history')
    keys = ('arrival','second_park','split_wide_0','recovery_4','split_wide_5','third_confirm')
    frames = {k:dual.image(folder,files,k,(a if k=='arrival' else d[k])['digest']) for k in keys}
    ref,loaded = exp.adjacent.PRIMARY(ask,None,frames['arrival'])
    check(loaded['reply']==d['hold']['arrival']['reply'] and loaded['ids']==d['hold']['arrival']['ids']
          and 'flow_receipt' in loaded['reply'],'different loaded reference')
    prev = detector.source.select(frames['third_confirm'][:2],detector.source.axes(detector.CHOICE))
    origins = trial.origin_frames(d,frames)
    rows = []
    for i,(tag,aux,tick) in enumerate(zip(HD,WIDE,TIMES,strict=True)):
        v = d['static_retry'][tag]
        if i==0:
            stopped = orig['cycles']['2']['hold'][tag]
            check(core(stopped)==core(v['initial']['event']) and not stopped['timing']['functional']
                  and not v['initial']['event']['timing']['functional'],'refusal not reproduced')
        shots = [rebuild(ask,folder,files,d,ref,prev,frames,loaded['reply'],origins,radii,pair,record)
                 for pair,record in zip([(tag,aux),*extra_names(i)],[v['initial'],*v['fresh']],strict=True)]
        decision = eye.compare(shots[0]['reading'],[x['reading'] for x in shots[1:]])
        check(v['tick']==tick and decision==v['assessment'],'different review')
        rows.append(dict(tick=tick,shots=shots,assessment=decision))
    return rows


def predict(pin):
    params = plan(pin)
    REPORT.mkdir(exist_ok=False)
    emit(REPORT/'start.json',params)
    hd = exp.hd
    results = {}
    with (exp.wall.development(),patch.object(hd.hold,'WORKER',flow.CALIBRATED),flow.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for n in SLOTS:
            results[n] = observe(ask,n,params['radii'])
            print('replayed',n,results[n] is not None,flush=True)
    check(params==plan(pin),'changed inputs')
    emit(REPORT/'predictions.json',results)
    emit(REPORT/'lock.json',lock(REPORT))
    print('seal',sha(REPORT/'lock.json'),flush=True)


def shutters(root,files,d,r,i):
    tag,tick = HD[i],TIMES[i]
    stamp = d[tag]['stamp']
    state = d[tag]['arms'] if i else d['cycles']['2']['actions'][-1]['after']
    images = [previous.shutters(d,r,root,files,i)]
    for (key,aux),offset in zip(extra_names(i),OFFSETS,strict=True):
        hd,z = d[key],d[aux]
        seed = d['seed']+offset
        check(hd['steps']==z['steps']==tick and hd['stamp']==z['stamp']==stamp and hd['arms']==state
              and z['anchor']==key and z['paired']==hd['digest'] and z['closures']==2
              and z['serial']==22+i and z['entropy']==[seed,wide.fixture.START,22+i]
              and z['clock']==wide.camera.assess(True,z['clock']['ms']) and hd['capture_ms']>0.
              and z['before']==z['after']==d[WIDE[i]]['before'] and z['lens']==d[WIDE[i]]['lens']
              and hd['shutter']==dict(sensor=d['third']['sensor'],stamp=stamp,serial=i+6,role='support',
                                      entropy=[seed,353,i+6])
              and all(sha(base.source(root,files,k+'.npz'))==d[k]['sha256'] for k in (key,aux)),
              'changed paired view')
        trial.fixture.lens.validate(hd['lens'],stamp)
        wide.validate(z['before'],d['third'],stamp)
        images.append([hd['digest'],z['digest']])
    return images


def earlier(name,d,r,arrays,images):
    old,b,prior_arrays,old_images = base.read_case(run.failed.OUT,name)
    shots = {x for pair in extra_names(2)[1:] for x in pair}
    check(b['outcome']=='rejected' and b['error']=='missing or changed near exposure' and
          set(images)-set(old_images)=={x+'.npz' for x in shots} and set(old_images)<=set(images),
          'unexpected difference in prior picture identities')
    match = dict(optics=all(images[k]==v for k,v in old_images.items()),
                 support=b['monitor']==r['monitor'],tracking=b['tracking']==r['tracking'],
                 approach=b['moves']==r['moves'],commands=d['fixture']['events']==old['fixture']['events'],
                 arrays=all(np.array_equal(v,arrays[k]) for k,v in prior_arrays.items()),
                 completed_decisions=all(old['static_retry'][k]['assessment']==d['static_retry'][k]['assessment']
                                         for k in HD[:2]))
    return dict(flags=match,images=len(old_images),steps=len(b['monitor']),matched=all(match.values()))


def grade(name,order,prediction):
    folder = OUT/name
    files = read(OUT/'lock.json')
    if prediction is None:
        result = read(base.source(folder,files,'result.json'))
        check(result['outcome']!='completed','missing observations')
        return dict(complete=False,order=order,reason=result.get('error',result['outcome']),
                    steps=len(result.get('monitor',[])))
    d,r,a,images = base.read_case(OUT,name)
    extras = {k+'.npz' for i in range(3) for pair in extra_names(i) for k in pair}
    check(len(extras)==12 and extras.issubset(images) and len(prediction)==3 and
          d['state']=='RECOVERED_STAGE_FIXTURE_CLOSED','incomplete comparison')
    first = earlier(name,d,r,a,images)
    match = previous.prefix(OUT,name,d,r,a,{k:v for k,v in images.items() if k not in extras},{})
    with patch.multiple(stage,START=515,END=527,TICKS=TIMES,ORDERS=ORDERS,SIGNS=SIGNS):
        physical = stage.physical(run,name,d,r,a,order)
    rows = []
    for i,row in enumerate(prediction):
        tick = TIMES[i]
        shots = row['shots']
        ids = shutters(folder,files,d,r,i)
        check(ids==[[x['reading']['hd'],x['reading']['wide']] for x in shots] and
              row['tick']==tick and d['static_retry'][HD[i]]['assessment']==row['assessment']
              and [s['tags'] for s in shots]==[[HD[i],WIDE[i]],*[list(z) for z in extra_names(i)]],
              'different optical receipt')
        loaded = spans(a['nodes'][143],a['nodes'][tick-1])
        park = comparison(a,tick,353,loaded)
        start = comparison(a,tick,515,loaded)
        restart = comparison(a,tick,484,loaded)
        digest = sha256(a['nodes'][:tick].tobytes()+a['tcp'][:tick].tobytes()).hexdigest()
        rows.append(dict(row,history=digest,loaded=loaded,park=park,start=start,restart=restart,
                         reference=park['reference'],images=ids))
    return dict(complete=True,order=order,steps=len(a['nodes']),physical=physical,prefix=match,first=first,rows=rows)


def validate(x,radii):
    shots = x['shots']
    check(len(shots)==3 and len({k for pair in x['images'] for k in pair})==6
          and len({k for s in shots for k in s['depth']})==6,'stale exposure')
    for s,ids in zip(shots,x['images'],strict=True):
        v = s['reading']
        confirmed_report(s['optical'],radii)
        check(s['live_ms']>0. and [v['hd'],v['wide']]==ids and
              eye.evidence(s['optical'],s['peaks'],v['original'],radii)==v,'changed decision')
    check(eye.compare(shots[0]['reading'],[s['reading'] for s in shots[1:]])==x['assessment']
          and not x['assessment']['authority'] and x['reference']==x['park']['reference'],
          'wrong assessment')
    for c in (x['park'],x['restart'],x['start']):
        req = dict(full_change=c['relative']['full']['action']=='in_band',
                   arms=all(abs(a)<=.12 for a in c['arms']),
                   **{k:v['action']=='in_band' for k,v in x['loaded'].items()})
        check(c['required']==req and c['reference']==all(req.values()) and len(c['arms'])==2 and
              np.isfinite(c['arms']).all(),'wrong mechanical reference')
        for m in (*x['loaded'].values(),*c['relative'].values()):
            check(np.isfinite([m['mm'],m['mad']]).all() and m['mad']>=0. and
                  m['action']==('dispersion' if m['mad']>.15 else 'would_pull' if m['mm']>.12
                  else 'overstretch_veto' if m['mm']<-.12 else 'in_band'),'different displacement')


def metrics(rows):
    normal = sum(x['reference'] for x in rows)
    methods = {}
    for k in ('original','joint','stationary','recheck'):
        yes = [x for x in rows if x['assessment'][k]]
        true = sum(x['reference'] for x in yes)
        methods[k] = dict(yes=len(yes),true=true,false=len(yes)-true,missed=normal-true)
    return dict(n=len(rows),normal=normal,abnormal=len(rows)-normal,methods=methods,
                conflicts=sum(x['assessment']['trigger'] for x in rows),
                fresh_original_accepts=sum(s['reading']['original']['accepted'] for x in rows for s in x['shots'][1:]),
                full_review_under_200_ms=sum(sum(s['live_ms'] for s in x['shots'])<=200. for x in rows),
                distinct_histories=len({x['history'] for x in rows}))


def summarize(cases,radii):
    check(list(cases)==list(SLOTS) and [q['order'] for q in cases.values()]==list(ORDERS),'wrong cohort')
    done = [q for q in cases.values() if q['complete']]
    samples = []
    for q in done:
        p,trial_result = q['prefix'],q['physical']
        check(q['first']['matched']==all(q['first']['flags'].values()) and q['first']['steps']==527
              and p['matched']==all(p['flags'].values()) and p['confirmations']==[483,484]
              and q['steps']==527 and len(trial_result['edges'])==10 and
              [s['tick'] for s in trial_result['samples']]==list(range(516,528)) and
              [x['tick'] for x in q['rows']]==list(TIMES)
              and len({k for x in q['rows'] for pair in x['images'] for k in pair})==18,'bad sample sequence')
        samples.extend(s[a] for s in trial_result['samples'] for a in ARMS)
        for i,x in enumerate(q['rows']):
            validate(x,radii)
            if i:
                actual = -np.asarray(trial_result['samples'][i*6-1]['mm'])
                check(np.allclose(x['start']['arms'],actual,atol=1.e-8,rtol=0.),'different arm state')
    check(all(s['kept']>=3 and s['deep']>=2 and s['deepest_mm']>=2.5 and
              0.<=s['drift_mm']<.15 for s in samples),'unsupported pose')
    paired = [q for q in done if q['prefix']['matched'] and q['first']['matched']]
    rows = [r for q in paired for r in q['rows']]
    fresh = [s for x in rows for s in x['shots'][1:]]
    start = metrics([x for x in rows if x['tick']==515])
    motion = metrics([x for x in rows if x['tick']!=515])
    return dict(attempts=len(cases),complete=len(done),matched=len(paired),start=start,motion=motion,
        overall=metrics(rows),steps=sum(q['steps'] for q in cases.values()),verified_bites=2*len(done),
        fresh_pairs=len(fresh),fresh_images=len({v for s in fresh for v in (s['reading']['hd'],s['reading']['wide'])}),
        same_rgb_pairs=sum(s['rgb']==x['shots'][0]['rgb'] for x in rows for s in x['shots'][1:]),
        controls=len(rows)*3*(2+2*(4+8)+4),minimum_deep=min((s['deep'] for s in samples),default=None),
        worst_slip_mm=max((s['drift_mm'] for s in samples),default=None),
        screen_passed=(len(paired)==2 and start['methods']['recheck']['true']==2 and motion['abnormal']>0
                       and motion['methods']['recheck']['yes']==0 and motion['methods']['stationary']['false']==0),
        authority=False,qualification=False,autonomous_completions=0,independent_trials=0)


def score(pin):
    params = read(REPORT/'start.json')
    check(pin==sha(REPORT/'lock.json') and read(REPORT/'lock.json')==lock(REPORT)
          and params==plan(params['physical']) and not (REPORT/'scores.json').exists(),'unverified replay')
    pred = read(REPORT/'predictions.json')
    check(list(pred)==list(SLOTS),'missing case')
    cases = {n:grade(n,order,pred[n]) for n,order in zip(SLOTS,ORDERS,strict=True)}
    result = summarize(cases,params['radii'])
    check(params==plan(params['physical']) and read(REPORT/'lock.json')==lock(REPORT),'changed inputs')
    emit(REPORT/'scores.json',cases)
    emit(REPORT/'summary.json',dict(result,lock=pin,scores=sha(REPORT/'scores.json'),physical=params['physical']))
    print('seal',sha(REPORT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict(args.predict) if args.predict else score(args.score)
