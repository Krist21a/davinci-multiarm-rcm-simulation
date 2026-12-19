"""Inspect optical coverage at the first closed return after cutting, without authority."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_open_registered_v1 as run
import phase4_open_registered_audit as audit
import phase4_endpoint_motion as patch_view
from phase4_open_witness_screen import (DATA,HOME,ROOT,exp,still,flow,eye,dual,material,read,sha,check,
    emit,lock,repeat,select,core,origin_frames,SLOTS,TAGS,END)

ID = 'phase4_post_support_v1'
OUT = DATA/ID
PIN = '00b3d3fbc6838c13730af1b420e7e9b3d94eeee0d25e276d5ec00a321cfee9ab'
POST = run.bridge.chain.tags(2)[6]
ORIGINS = ('second_park','recovery_4',*TAGS)
SOURCES = ('arrival','third_settled',END)
tracking = eye.contour.tracking


def plan():
    p = run.OUT
    s = read(p/'dual/summary.json')
    check(sha(p/'dual/summary.json')==PIN==sha(HOME/run.ID/'dual/summary.json')
          and s['paired_progress'] and s['scores']==sha(p/'dual/scores.json')
          and s['lock']==sha(p/'dual/lock.json') and lock(p/'dual')==read(p/'dual/lock.json')
          and read(p/'dual/start.json')['physical']==sha(p/'lock.json') and run.seal()==read(p/'lock.json')
          and read(p/'chain/lock.json')==lock(p/'chain') and read(p/'registration.json')==run.registration(),
          'unverified paired third cuts')
    modules = (run,audit,run.study,eye,eye.review.observer,eye.review.peak,tracking,
               tracking.local,patch_view,still.wall.eye,material,repeat,run.bridge.clock)
    paths = [Path(__file__),*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,slots=list(SLOTS),frames=list(ORIGINS),sources=list(SOURCES),
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},
        authority=False,qualification=False,independent_trials=0,
        design='First closed return after third cut in both matched trials. Retain all missing '
        'data. Check the original decision, each pre-cut source independently, the visible '
        'post-cut prefix and the same wide and local tests as for the opening. Inspect support '
        'at loaded rays before and after the cut. Test dual-scale material transport separately '
        'from the initial, last closed and last open exposures. Measure only fresh visible native '
        'surface depths relative to loading. Never select between references, borrow depth or '
        'relax dispersion or motion vetoes. Report visibility and disagreements after a change '
        'in topology. No intervention, resumption, selection of thresholds or qualification.')


def coverage(frame,initial):
    rgb,z,_ = frame
    result = []
    for row in initial:
        items = []
        for p in row:
            check(p[2]>0.,'missing loaded ray')
            q = tracking.project(p)
            x,y = np.rint(q).astype(int)
            check(0<=x<z.shape[1] and 0<=y<z.shape[0],'outside crop')
            patch = rgb[y:y+1,x:x+1]
            label = 'other'
            for k in ('metal','wall','face'):
                if getattr(tracking.local,k)(patch).item():
                    label = k
                    break
            items.append(dict(label=label,valid=bool(z[y,x]>0.),
                              depth=tracking.local.lift(frame[:2],q,tracking.K) is not None,
                              patch=patch_view.inspect(frame[:2],q)))
        result.append(items)
    return result


def observe(name,ask,camera,batch):
    folder = run.OUT/name
    files = read(run.OUT/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    loaded = d['observations']['arrival']
    axes = loaded['call']['result']
    held = read(run.OUT/'chain/predictions.json')[name]['cycles']['2']['hold']
    check(list(held)==[*TAGS,POST] and all(d[k]['consumed'] for k in ORIGINS)
          and not d[POST]['consumed'] and d[POST]['steps']==587
          and d['dual_'+POST]['paired_digest']==d[POST]['digest']
          and all(held[k]['timing']['functional'] for k in TAGS),'unexpected closed return')
    keys = ('arrival',*ORIGINS,'split_wide_0','split_wide_5',POST,'dual_'+POST)
    frames = {k:dual.image(folder,files,k,(loaded if k=='arrival' else d[k])['digest']) for k in keys}
    base,now = frames['arrival'],frames[POST]
    origin,ref = exp.adjacent.PRIMARY(ask,None,base)
    _,direct = exp.adjacent.PRIMARY(ask,None,now)
    events = {k:repeat.READ(ask,origin,select(frames[k]),now,True)[2] for k in ORIGINS}
    original = events['second_park']
    check(ref['reply']==d['hold']['arrival']['reply'] and core(original)==core(held[POST])
          and all(v['ids']==original['ids'] for v in events.values()) and
          direct['ids'][0]==held[POST]['ids'][1],'different optical observations')
    reads = {}
    for k,v in events.items():
        measurement = v['reply']['current']
        reads[k] = dict(summary=eye.review.original(v),columns=measurement['facts']['by_column'],
                        span=measurement['measurement'])
    proof = eye.witness(axes,ref['reply'],base,origin_frames(d,frames),(now,frames['dual_'+POST]),
                        direct['reply'],batch['binding']['dual_confirmation']['radii'])
    replay = read(run.OUT/'dual/predictions.json')[name][POST]
    check(audit.content(proof['report']['pairs']['park'])==audit.content(replay['view'])
          and proof['images'][-2:]==[d[POST]['digest'],d['dual_'+POST]['digest']],'changed pair')
    camera.reset()
    chart = still.trial.s.live.eyes.capture(camera,now)
    check(chart['result']['digest']==d[POST]['digest'],'different blade image')
    with run.bridge.timeline(d):
        try:
            value = still.chain.inspect(d[POST],chart,d['cycles']['2']['proof'],2,6,batch['station'],
                                        still.trial.first.reach.constants()[0])
            blade = dict(valid=True,mm=value['encoder_mm'],prefix=value['prefix'])
        except ValueError as exc:
            blade = dict(valid=False,reason=str(exc))
    coords = np.array(ref['reply']['facts']['xyz'],float)[:,[0,2]]
    available = {k:coverage(frames[k],coords) for k in (*SOURCES,POST)}
    current = tracking.contours(now)
    initial = tracking.lift(base,coords)
    methods = {}
    for k in SOURCES:
        x = coords if k=='arrival' else np.array(held[k]['reply']['current']['facts']['xyz'])[:,[0,2]]
        prior = tracking.lift(frames[k],x)
        item,_ = tracking.propagate(tracking.contours(frames[k]),(current,now),prior,
                                    np.asarray(axes['u'],float),initial)
        methods[k] = dict(agreed=item['agreed'],matches=item['observations'],
                          widths=[v['surface'] for v in item['radii']])
    return dict(readings=reads,images=proof['images'],wide=proof,blade=blade,coverage=available,
                methods=methods,authority=False)


def predict(cfg):
    hd = exp.hd
    batch = read(run.OUT/'registration.json')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask,
          still.wall.eye.channel(*still.trial.first.archive.constants()) as camera):
        check(hd.hold.WORKER==flow.CALIBRATED,'different worker')
        rows = {n:observe(n,ask,camera,batch) for n in SLOTS}
    check(cfg==plan(),'changed prediction sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(n,v):
    folder = run.OUT/n
    files = read(run.OUT/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    check(len(nodes)==len(tcp)==587 and d['closures']==3 and not d[POST]['consumed']
          and len(d['cycles']['2']['actions'])==8,'unmatched endpoint')
    fixed = np.array_equal(tcp[483:],np.broadcast_to(tcp[483],tcp[483:].shape))
    actual = material.spans(nodes[143],nodes[-1])
    recent = material.spans(nodes[533],nodes[-1])
    w = v['wide']
    verdict = eye.review.observer.decide(w['report']['local'],w['report']['pairs'],read(run.SPEC)['radii'])
    movement = eye.review.peak.screen(w['movement']['pairs'],np.array(w['movement']['axis']))
    check(w['quiet']==(verdict['tests']['both'] and movement['bracket']) and
          v['images']==w['images'] and v['images'][-2:]==[d[POST]['digest'],d['dual_'+POST]['digest']],
          'unbound optical checks')
    return dict(readings=v['readings'],images=v['images'],coverage=v['coverage'],blade=v['blade'],
                fixed=bool(fixed),actual=actual,recent=recent,local=w['report']['local']['local'],
                stationary=movement['bracket'],joint=w['quiet'],views=verdict['states'],
                methods={k:dict(agreed=m['agreed'],widths=m['widths']) for k,m in v['methods'].items()},
                authority=False)


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing comparison')
    source = dict.fromkeys(ORIGINS,0)
    methods = dict.fromkeys(SOURCES,0)
    normal = quiet = blade = jointly = 0
    for x in rows.values():
        check(not x['authority'] and len(x['images'])==len(set(x['images']))==7
              and list(x['readings'])==list(ORIGINS) and list(x['methods'])==list(SOURCES)
              and all(len(q)==4 and all(len(v)==2 for v in q) for q in x['coverage'].values())
              and x['joint']==(x['stationary'] and all(v['consistent']['joint'] for v in x['views'].values())),
              'unverified sample')
        for k,v in x['readings'].items():
            source[k] += int(v['summary']['accepted'])
        for k,v in x['methods'].items():
            check(len(v['widths'])==2,'missing scale')
            methods[k] += int(v['agreed'] and all(m['action']=='in_band' for m in v['widths']))
        normal += int(x['fixed'] and all(v['action']=='in_band' for v in x['actual'].values()))
        quiet += int(x['stationary'])
        blade += int(x['blade']['valid'] and x['blade']['prefix']==7)
        jointly += int(x['joint'])
    return dict(n=len(rows),accepted=source,contour=methods,normal=normal,stationary=quiet,
                joint=jointly,blade=blade,authority=False,independent_trials=0,qualification=False)


def score(pin,cfg):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'different optical seal or already graded')
    rows = {n:grade(n,x) for n,x in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed sealed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(sys.argv[2],cfg)
