"""Check fixed open-arrival registration against synchronized real shutters. No commands."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_open_sync_v1 as trial
import phase4_open_sync_audit as audit
import phase4_symmetric_contour_screen as previous
import phase4_open_witness as eye
from phase4_open_support import (exp,still,dual,material,flow,core,select,repeat,lock,read,sha,emit,check,
                                 HOME,DATA,SLOTS,ROOT,TAGS,OPEN,END)
from phase4_confirmed_rows import origin_frames
from phase4_open_sync import names,TICKS

ID = 'phase4_open_witness_v1'
OUT = DATA/ID
PIN = 'f6cb3d13277965dc812d01ba760e65888a5c0a2db73475b081945093c34b0611'
METHOD = '2e61fa6f330591d81f86a73367b4c337c450919434de7458721c1de69684695b'


def plan():
    p = trial.OUT
    parent = read(p/'dual/summary.json')
    screen = read(previous.OUT/'summary.json')
    check(sha(p/'dual/summary.json')==PIN==sha(HOME/trial.ID/'dual/summary.json') and
          parent['same_control'] and parent['scores']==sha(p/'dual/scores.json') and
          parent['lock']==sha(p/'dual/lock.json') and read(p/'dual/lock.json')==lock(p/'dual') and
          read(p/'dual/start.json')['physical']==sha(p/'lock.json') and trial.seal()==read(p/'lock.json')
          and read(p/'chain/lock.json')==lock(p/'chain') and trial.registration()==read(p/'registration.json')
          and sha(previous.OUT/'summary.json')==METHOD==sha(HOME/previous.ID/'summary.json')
          and screen['results']['registered']['screen'] and previous.plan()==read(previous.OUT/'start.json')
          and read(previous.OUT/'lock.json')==lock(previous.OUT) and
          screen['scores']==sha(previous.OUT/'scores.json'),'changed trial or historical study')
    files = [Path(__file__),*(Path(m.__file__) for m in (trial,trial.dual,audit,previous,eye,eye.contour,
             eye.review.observer,eye.review.peak,eye.dual,still.wall.eye,trial.bridge.clock))]
    return dict(id=ID,physical=sha(p/'lock.json'),parent=PIN,previous=METHOD,slots=list(SLOTS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        authority=False,qualification=False,independent_trials=0,
        design='Fixed original five accepted observations, two simultaneous primary open frames '
        'and two fresh noise replicates per instant at unchanged poses. Never select a better '
        'replicate. Check all images, widths, each side, two reference intervals, motion, actual '
        'blade geometry, the original refusal and the conflicting outer row. Retain missing and '
        'uncertain estimates. Use only the primary opening as the deployment reference. Require '
        'both primary arrivals and all four repeats with no alarm, correct paired widths and no '
        'motion before an active comparison. Keep independent earlier optical decisions. '
        'Report repeated earlier images as sensitivity diagnostics. No new trials or commands.')


def geometry(d,camera,k,pixels,station,model,digest):
    camera.reset()
    chart = still.trial.s.live.eyes.capture(camera,pixels)
    check(chart['result']['digest']==digest,'different chart image')
    row = d[k]
    if digest!=row['digest']:
        # These are auxiliary exposures. They have no original controller shutter ticket.
        cam = trial.bridge.clock
        result = chart['result']
        check(any(d[names(k,j)[0]]['digest']==digest for j in range(2)),'unknown noise exposure')
        if not result['bound'] or result['jaw']!='open':
            return dict(good=False,reason='unbound open tip',authority=False)
        tip = cam.geo.orthogonal(station['cam_R'])@cam.geo.array(result['tip_m'],(3,))+np.asarray(station['cam_t'])
        error = cam.distance(tip,model.pose(np.asarray(row['q']))[:,3])
        targets = d['cycles']['2']['proof']['targets']
        return dict(good=bool(error<=.4 and (k==OPEN or all(cam.distance(tip,np.asarray(t))<=.4 for t in targets))),
                    mm=error,authority=False)
    with trial.bridge.timeline(d):
        try:
            result = still.chain.inspect(row,chart,d['cycles']['2']['proof'],2,TAGS.index(k),station,model)
            return dict(good=True,mm=result['encoder_mm'],authority=False)
        except ValueError as exc:
            return dict(good=False,reason=str(exc),authority=False)


def observe(n,ask,camera,station,radii):
    folder = trial.OUT/n
    files = read(trial.OUT/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    entry = d['observations']['arrival']
    axes = entry['call']['result']
    def frame(k):
        return dual.image(folder,files,k,(entry if k=='arrival' else d[k])['digest'])
    keys = ('second_park','split_wide_0','recovery_4','split_wide_5',*TAGS)
    views = {k:frame(k) for k in keys}
    held = read(trial.OUT/'chain/predictions.json')[n]['cycles']['2']['hold']
    loaded = frame('arrival')
    origin,initial = exp.adjacent.PRIMARY(ask,None,loaded)
    motion = read(trial.OUT/'dual/predictions.json')[n]
    check(list(held)==list(TAGS) and initial['reply']==d['hold']['arrival']['reply']
          and all(d[k]['consumed'] for k in TAGS[:-1]) and not d[END]['consumed']
          and [d[k]['steps'] for k in TAGS]==list(TICKS),'unexpected placement')
    origins = origin_frames(d,views)
    model = still.trial.first.reach.constants()[0]
    result = {}
    for k in TAGS:
        group = result[k] = []
        for j,(a,b) in enumerate([(k,'dual_'+k),names(k,0),names(k,1)]):
            ids = [d[a]['digest'],d[b]['digest']]
            check(ids==motion[k]['sync'][j]['images'],'changed optical exposure')
            hd = views[k] if j==0 else frame(a)
            _,single = exp.adjacent.PRIMARY(ask,None,hd)
            points = single['reply']
            item = dict(images=ids,primary=j==0,points=points['points'],
                        columns=points['facts']['by_column'],id=single['ids'][0])
            group.append(item)
            if k not in (OPEN,END):
                continue
            witness = eye.witness(axes,initial['reply'],loaded,origins,(hd,frame(b)),points,radii)
            check(item['id']==eye.source.sensor.optics.fingerprint(select(hd)) and
                  ids==witness['images'][-2:] and
                  audit.content(witness['movement'])==audit.content(motion[k]['sync'][j]['motion'])
                  and (j!=0 or audit.content(witness['report']['pairs']['park'])==audit.content(motion[k]['view'])),
                  'different synchronized evidence')
            item.update(witness=witness,geometry=geometry(d,camera,k,hd,station,model,ids[0]))
            if k==END:
                old = repeat.READ(ask,origin,select(views[OPEN]),hd,True)[2]
                check(j or core(old)==core(held[k]),'changed deployed branch')
                registration = eye.register(ask,origin,loaded,held,views,hd,axes['u'],old)
                opened = result[OPEN][0]
                item.update(original=eye.review.original(old),registration=registration,
                    confirmed=bool(eye.corroborated(opened['witness'],witness,registration)
                                   and opened['geometry']['good'] and item['geometry']['good']))
        print('checked',n,k,flush=True)
    return result


def predict(cfg):
    hd = exp.hd
    batch = read(trial.OUT/'registration.json')
    radii = batch['binding']['dual_confirmation']['radii']
    if OUT.exists():
        check(set(OUT.iterdir())=={OUT/'start.json'} and read(OUT/'start.json')==cfg,
              'prior result or changed preregistration')
    else:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
    with (trial.optics(),trial.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask,
          still.wall.eye.channel(*still.trial.first.archive.constants()) as camera):
        check(hd.hold.WORKER==flow.CALIBRATED,'different worker')
        result = {n:observe(n,ask,camera,batch['station'],radii) for n in SLOTS}
    check(cfg==plan(),'changed sources')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(n,seq):
    files = read(trial.OUT/'lock.json')
    folder = trial.OUT/n
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    check(len(nodes)==len(tcp)==534 and d['closures']==2 and not d[END]['consumed']
          and len(d['cycles']['2']['actions'])==4,'movement or continued after refusal')
    fixed = bool(np.array_equal(tcp[483:],np.broadcast_to(tcp[483],tcp[483:].shape)))
    refs = {k:d[k]['steps'] for k in TAGS[:-1]}
    out = {}
    for k,items in seq.items():
        values = out[k] = []
        for j,x in enumerate(items):
            tags = [k,'dual_'+k] if j==0 else audit.validate(d,k,j-1)
            check(x['images']==[d[t]['digest'] for t in tags] and x['primary']==(j==0),
                  'different synchronized image')
            value = dict(images=x['images'],primary=x['primary'],points=x['points'],columns=x['columns'])
            values.append(value)
            if k not in (OPEN,END):
                continue
            w = x['witness']
            status = eye.review.observer.decide(w['report']['local'],w['report']['pairs'],
                                              read(trial.SPEC)['radii'])
            motion = w['movement']
            movement = eye.review.peak.screen(motion['pairs'],np.array(motion['axis']))
            check(w['quiet']==(status['tests']['both'] and movement['bracket'])
                  and w['images'][-2:]==x['images'] and not w['authority'] and not x['geometry']['authority'],
                  'changed paired endorsement')
            truth = material.spans(nodes[143],nodes[d[k]['steps']-1])
            value.update(quiet=w['quiet'],both=status['tests']['both'],stationary=movement['bracket'],
                sides=status['states'],geometry=x['geometry'],material=truth,fixed=fixed,
                estimates=w['report']['local']['local'])
            if k==END:
                proposal = x['registration']
                reg = proposal.get('registration')
                checks = previous.original.assess(reg,nodes,534,refs) if reg else None
                valid = bool(checks and previous.original.verified(checks,'registered'))
                if reg:
                    check(eye.contour.verdict(reg)==reg['checks'] and
                          proposal['usable']==bool(proposal['aligned'] and proposal['displaced']
                                                    and reg['checks']['registered']),'different registration')
                first = seq[OPEN][0]
                check(x['confirmed']==bool(eye.corroborated(first['witness'],w,proposal)
                      and first['geometry']['good'] and x['geometry']['good']),'different decision')
                value.update(original=x['original'],local=proposal['usable'],reason=proposal['reason'],
                    confirmed=x['confirmed'],verified=valid,grades=checks,
                    displaced=proposal.get('displaced',[]),registered=reg and reg['checks'])
    return out


def summarize(rows):
    check(list(rows)==list(SLOTS),'different matched slots')
    events = []
    result = {}
    for n,seq in rows.items():
        check(list(seq)==list(TAGS),'missing optical history')
        ids = set()
        for k,group in seq.items():
            keys = [p for item in group for p in item['images']]
            check(len(group)==3 and [q['primary'] for q in group]==[True,False,False] and
                  len(set(keys))==6 and not ids.intersection(keys),'reused observation')
            ids.update(keys)
            if k in (OPEN,END):
                check(all(x['quiet']==(x['both'] and x['stationary']) for x in group),'changed wide evidence')
        for x in seq[END]:
            check(x['confirmed']==bool(x['local'] and x['quiet'] and x['geometry']['good']
                  and seq[OPEN][0]['quiet'] and seq[OPEN][0]['geometry']['good'])
                  and (not x['local'] or x['displaced'] and x['registered']['registered']),
                  'incomplete evidence')
            events.append(x)
        result[n] = {k:dict(quiet=sum(x['quiet'] for x in seq[k]),bracket=sum(
            x['stationary'] for x in seq[k]),geometry=sum(x['geometry']['good'] for x in seq[k]))
            for k in (OPEN,END)}
    def count(items):
        return dict(n=len(items),local=sum(x['local'] for x in items),quiet=sum(x['quiet'] for x in items),
            confirmed=sum(x['confirmed'] for x in items),
            physical=sum(x['confirmed'] and x['fixed'] and x['verified'] and
                         all(v['action']=='in_band' for v in x['material'].values()) for x in items))
    primary,repeat = [count([x for x in events if x['primary']==p]) for p in (True,False)]
    passed = primary['physical']==2 and repeat['physical']==4 and all(
        v['quiet']==v['geometry']==3 for q in result.values() for v in q.values()) and all(
        x['fixed'] and all(v['action']=='in_band' for v in x['material'].values())
        for seq in rows.values() for x in seq[OPEN])
    return dict(slots=result,primary=primary,repeats=repeat,screen=passed,wide_pairs=12,authority=False,
                qualification=False,independent_trials=0)


def score(cfg,pin):
    check(read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT)
          and sha(OUT/'lock.json')==pin and not (OUT/'scores.json').exists(),'different prediction seal')
    rows = {n:grade(n,v) for n,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
