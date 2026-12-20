"""Closed third-return comparisons from co-timed wide and cropped views. No actuator."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_bank_extension as eye
import phase4_shaft_transfer_audit as calibration
import phase4_terminal_residual as previous
from phase4_post_common_screen import (HOME,ROOT,DATA,read,emit,sha,check,lock,dual,material,
                                       PROBES,study,run,SLOTS,ALL,POST,PARK,FIXTURE)

ID = 'phase4_bank_extension_v1'
OUT = DATA/ID
PIN = '4f2b8c579ddbe7e84c0dff018f674b7aa3820148974909abade161d3e3e2a155'
TABLE = '363a2df5ae7221f4e262d370d65e1371a75a76d1847edb5ae22436eefd07ad94'
PINS = {run.ID:'c0a04286ad0aea15a50e33de9a0457fc9117a9158c60897c970f81a7be17746a',
        study.ID:'538bd453430e8d95abd7d20aef045cb2607bbb1d0ed07d483b297fdd9bfb1410',
        **{g:v for g,v in PROBES.items() if g!='phase4_third_fixture_v3'}}
WIDE = {PARK:'split_wide_0',POST:'dual_third_post',FIXTURE[0]:'third_fixture_wide_0',
        FIXTURE[1]:'third_fixture_middle_wide',FIXTURE[2]:'third_fixture_wide_1'}


def schedule():
    return {g:{n:({PARK:353,POST:587} if g not in PROBES else
                   {k:t for k,t in zip(FIXTURE,(463,469,475),strict=True) if t!=469 or 'feedback' in g})
               for n in (ALL if g in PROBES else SLOTS)} for g in PINS}


def frozen():
    p = calibration.OUT/'paired'
    check(sha(p/'lock.json')==TABLE==sha(HOME/calibration.ID/'paired/lock.json')
          and read(p/'lock.json')==calibration.lock(p),'unsealed motion estimates')
    model = read(p/'predictions.json')['spec']
    data = calibration.histories()
    data['new'] = {}
    check(model==calibration.calibrate(data,'new') and model['unique']==37,'changed calibration')
    ids = {tuple(x['ids']) for g in calibration.FIT for batch in data[g].values() for x in batch}
    check(len(ids)==37,'wrong calibration pairs')
    return model['models'],ids


def plan():
    p = previous.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/previous.ID/'summary.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/previous.ID/'scores.json')
          and read(p/'start.json')==previous.plan(),'unverified prior')
    for g,pin in PINS.items():
        k = 'fixture' if g in PROBES else 'recovery'
        r = read(DATA/g/k/'summary.json')
        check(sha(DATA/g/k/'summary.json')==pin==sha(HOME/g/k/'summary.json')
              and sha(DATA/g/k/'scores.json')==r['scores']==sha(HOME/g/k/'scores.json')
              and sha(DATA/g/'lock.json')==r['physical']==sha(HOME/g/'lock.json'),'changed source')
    files = [Path(__file__),*(Path(m.__file__) for m in (previous,dual,material,eye,eye.shaft,
             eye.motion,eye.transfer,eye.aperture,eye.aperture.aperture,eye.aperture.aperture.direct,calibration))]
    return dict(id=ID,parent=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        sources=PINS,slots=schedule(),models=frozen()[0],table=TABLE,modes=list(eye.MODES),scales=list(eye.SCALES),
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective paired optical support. At the third return compare to the second park, '
        'and at the fixtures compare to their own pre-motion third park. Retain every available '
        'same-time HD and wide pair. No simulation inputs or fitting. Require four shared native '
        'recess transects. Compare raw and frozen monotone wide shaft estimates for both outline '
        'and texture. Compare linear split with two harmonic extensions of the observed lip '
        'translation. Require both channels and all three spans within original limits. Score '
        'relative changes separately from the protected widths at loading. Keep failures if '
        'relative support conceals absolute overload. No reliance on the difference for movement.')


def observe(g,n,tags,models,train):
    p = DATA/g
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    first = d['observations']['arrival']
    axis = first['call']['result']
    check(axis['observed'] and axis['bound'] and axis['digest']==first['digest'] and first['steps']==144,
          'unbound optical axes')
    axes = {k:axis[k] for k in ('front_m','u','v','length_mm','half_mm')}
    results = {}
    for j,(k,tick) in enumerate(tags.items()):
        w = WIDE[k]
        a,b = d[k],d[w]
        meta = b.get('instant',b)
        check(a['steps']==tick==meta.get('tick',meta.get('steps')) and
              a['stamp']==b['before']['stamp']==b['after']['stamp'] and
              b.get('hd',b.get('anchor'))==k and b.get('paired_digest',b.get('paired'))==a['digest'],
              'unpaired exposure')
        views = [dual.image(p/n,f,tag,d[tag]['digest']) for tag in (k,w)]
        ids = [a['digest'],b['digest']]
        if j==0:
            ref,frames,base = ids,views,tick
            continue
        pair = (ref[1],ids[1])
        check(pair not in train and pair[::-1] not in train,'overlapping calibration pair')
        obs = eye.observe(frames+views,axes,models)
        check(obs['ids']==ref+ids and first['digest'] not in obs['ids'],'unverified camera identity')
        results[k] = dict(axes=first['digest'],ticks=[base,tick],observation=obs)
    return results


def predict(cfg):
    models,train = frozen()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    for g,group in cfg['slots'].items():
        rows[g] = {n:observe(g,n,tags,models,train) for n,tags in group.items()}
        print('camera',g,flush=True)
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,h):
    p = DATA/g
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    with np.load(dual.evidence(p/n,f,'support.npz'),allow_pickle=False) as z:
        nodes,tcp,u = (z[k] for k in ('nodes','tcp','u'))
    for k,q in h.items():
        a,b = (t-1 for t in q['ticks'])
        check(d[k]['steps']==b+1 and d[k]['digest']==q['observation']['ids'][2],'different exposure')
        move = 1000.*(tcp[b,:,:,3]-tcp[a,:,:,3])@u
        q.update(relative=material.spans(nodes[a],nodes[b]),loaded=material.spans(nodes[143],nodes[b]),
                 inward=[float(move[0]),float(-move[1])],
                 history=sha256(nodes[[143,a,b]].tobytes()).hexdigest())
    return h


def accepted(q,scale,mode):
    o = q['observation']
    if not o['available']:
        return False
    readings = o['fits'][scale][mode]
    return all(z['action']=='in_band' for seq in readings.values() for z in seq.values())


def summarize(rows,cfg):
    slots = schedule()
    check(list(rows)==list(slots) and slots==cfg['slots'],'wrong cohorts')
    values = []
    for g,group in rows.items():
        check(list(group)==list(slots[g]),'missing trajectory')
        for n,h in group.items():
            check(list(h)==list(slots[g][n])[1:],'missing pair')
            for k,q in h.items():
                o = q['observation']
                check(q['ticks']==[next(iter(slots[g][n].values())),slots[g][n][k]]
                      and len(set([q['axes'],*o['ids']]))==5 and not o['authority']
                      and list(q['relative'])==list(q['loaded'])==list(eye.NAMES),'different evidence')
                inputs = {key:[o['wide'][side][key[5:]]['mm'] for side in eye.shaft.SIDES] for key in eye.CHANNELS}
                check(o['proposals']==eye.transfer.estimate(inputs,cfg['models']) and o['available']==bool(
                      o['supported'] and o['lip'] and all(None not in v for v in inputs.values()))
                      and list(o['fits'])==(list(eye.SCALES) if o['available'] else []),'changed motion')
                for scale,v in o['fits'].items():
                    pair = o['proposals']['methods'][scale]['mm']
                    check(len(o['lip']['ids'])>=4 and list(v)==list(eye.MODES) and
                          max(o['lip']['mad'])<=.15,'missing boundary')
                    for mode,both in v.items():
                        check(list(both)==list(eye.CHANNELS),'missing channel')
                        for key,measurement in both.items():
                            ref = eye.estimate(pair[key],o['lip']['mm'][:2],o['pitch'],mode)
                            check(list(measurement)==list(eye.NAMES) and all(
                                ref[x]['action']==z['action'] and np.allclose(
                                [*ref[x]['rows'],ref[x]['mm'],ref[x]['mad']],[*z['rows'],z['mm'],z['mad']],
                                atol=1.e-9,rtol=0.) for x,z in measurement.items()),'different interpolation')
                values.append((g,q))
    result = {}
    for label,groups in (('reserved',[study.ID]),('symmetric',[run.ID]),('fixture',list(PROBES)),
                         ('all',list(slots))):
        batch = [q for g,q in values if g in groups]
        kept = [q for q in batch if q['observation']['available']]
        def adverse(v,tag):
            return any(x['action']!='in_band' for x in v[tag].values())
        scores = {}
        for scale in eye.SCALES:
            item = {}
            for method in eye.MODES:
                ok = [q for q in kept if accepted(q,scale,method)]
                item[method] = dict(admitted=len(ok),false_relative=sum(adverse(q,'relative') for q in ok),
                    false_loaded=sum(adverse(q,'loaded') for q in ok),
                    mae={side:float(np.mean([abs(q['observation']['fits'][scale][method][c][side]['mm']-
                        q['relative'][side]['mm']) for q in kept for c in eye.CHANNELS])) if kept else None
                         for side in eye.NAMES})
            motion = [abs(q['observation']['proposals']['methods'][scale]['mm'][c][i]-q['inward'][i])
                      for q in kept for c in eye.CHANNELS for i in (0,1)]
            scores[scale] = dict(motion=float(np.mean(motion)) if motion else None,span=item)
        result[label] = dict(n=len(batch),unique=len({tuple(q['observation']['ids']) for q in batch}),
            histories=len({q['history'] for q in batch}),valid=len(kept),
            adverse_loaded=sum(adverse(q,'loaded') for q in batch),
            adverse_relative=sum(adverse(q,'relative') for q in batch),scores=scores)
    return dict(groups=result,independent_trials=0,authority=False,qualification=False)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified predictions')
    rows = {g:{n:grade(g,n,v) for n,v in seq.items()} for g,seq in read(OUT/'predictions.json').items()}
    report = summarize(rows,cfg)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
