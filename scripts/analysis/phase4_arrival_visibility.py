"""Paired optical diagnosis at the last open approach, with no permission to move."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_surface_resume_v2 as candidate
import phase4_open_witness_screen as screen
import phase4_surface_consensus as vision
from phase4_post_support import (run,origin_frames,exp,eye,select,repeat,core,flow,dual,material,
    SLOTS,TAGS,END,still,read,sha,emit,check,lock,ROOT,DATA,HOME)
from phase4_surface_resume import witness,signed,START
from phase4_open_sync_audit import validate,content

ID = 'phase4_arrival_visibility_v1'
OUT = DATA/ID
PINS = {run.ID:'00b3d3fbc6838c13730af1b420e7e9b3d94eeee0d25e276d5ec00a321cfee9ab',
        candidate.ID:'70884124426daa9d60afd0748fdc9f3a84aca951c0c3be74f7252d1685bfb783'}
PAIRS = {'approach':TAGS[:2],'placed':TAGS[2:4]}


def plan():
    for group,pin in PINS.items():
        p = DATA/group
        summary = read(p/'dual/summary.json')
        start = read(p/'dual/start.json')
        check(sha(p/'dual/summary.json')==pin==sha(HOME/group/'dual/summary.json')
              and summary['lock']==sha(p/'dual/lock.json') and summary['scores']==sha(p/'dual/scores.json')
              and start['physical']==sha(p/'lock.json')==sha(HOME/group/'lock.json')
              and start['chain']==sha(p/'chain/lock.json') and read(p/'chain/lock.json')==lock(p/'chain')
              and read(p/'dual/lock.json')==lock(p/'dual') and start['id']==group
              and read(p/'registration.json')==read(HOME/group/'registration.json'),'different source')
    paths = [Path(__file__),*(Path(m.__file__) for m in (candidate,run,screen,screen.audit,vision,
             vision.tracking,vision.tracking.local,eye,witness,signed,exp,repeat,flow,dual,material,still.chain))]
    return dict(id=ID,parents=PINS,slots=list(SLOTS),tick=534,references=list(TAGS[:-1]),
                pairs={k:list(v) for k,v in PAIRS.items()},inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Compare both registered symmetric arrivals and both asymmetric refusals using '
                'the primary pair plus both passive repeats at each arrival. Reconstruct the original '
                'reader separately from each of five accepted views. Test four native fits per pair '
                'of approach and placement references. Require all eight fits, common rows and mutual '
                'one pixel agreement, unchanged HD and wide vetoes, blade verification and stationary '
                'in-band material for all six target exposures before considering a separate negative '
                'challenge. Keep original vetoes and track failures. No selection, commands, deployment '
                'or qualifications. Compare only after locking optical predictions.')


def conjunction(a,b):
    if not a['usable'] or not b['usable'] or a['rows']!=b['rows']:
        return False
    check(len(a['paths'])==len(b['paths'])==4 and len(a['rows'])>=3 and
          a['images'][0]==b['images'][0] and a['images'][-1]==b['images'][-1]
          and len(set(a['images']+b['images']))==6,'inconsistent comparison')
    return all(vision.agreed(np.asarray(x['xyz']),np.asarray(y['xyz']),a['rows'])
               for x,y in product(a['paths'],b['paths']))


def observation(group,n,ask):
    root = DATA/group
    folder,files = root/n,read(root/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    a = d['observations']['arrival']
    axes = a['call']['result']
    held = read(root/'chain/predictions.json')[n]['cycles']['2']['hold']
    history = [(d[k]['decision'],d['dual_evidence'][k]['view']) for k in d['recovery']['observed']]
    if group==candidate.ID:
        signed.verified(d)
    else:
        eye.dual.confirmed(d)
    def frame(k):
        return dual.image(folder,files,k,(a if k=='arrival' else d[k])['digest'])
    base = frame('arrival')
    views = {k:frame(k) for k in ('second_park','split_wide_0','recovery_4','split_wide_5',*TAGS[:-1])}
    anchor,initial = exp.adjacent.PRIMARY(ask,None,base)
    check(initial['reply']==d['hold']['arrival']['reply'] and axes['digest']==a['digest'] and
          all(held[k]['timing']['functional'] and d[k]['consumed'] for k in TAGS[:-1]) and
          d[END]['steps']==534 and d[END]['consumed']==(group==run.ID),'unexpected open approach')
    actual = held[END]
    shadow = actual['open_check']['shadow'] if 'open_check' in actual else core(actual)
    motion = read(root/'dual/predictions.json')[n][END]
    sequence = []
    for j,(tag,wide) in enumerate([(END,'dual_'+END),validate(d,END,0),validate(d,END,1)]):
        now = frame(tag)
        _,direct = exp.adjacent.PRIMARY(ask,None,now)
        events = {k:repeat.READ(ask,anchor,select(views[k]),now,True)[2] for k in TAGS[:-1]}
        ids = [d[tag]['digest'],d[wide]['digest']]
        check((j or core(events[START])==shadow) and ids==motion['sync'][j]['images'] and
              all(x['ids']==[initial['ids'][0],direct['ids'][0]] for x in events.values()),
              'changed primary decision or input')
        surface = {}
        for key,tags in PAIRS.items():
            refs = [(views[k],held[k]['reply']['current']) for k in tags]
            value = vision.compare((base,initial['reply']),refs,now,axes['u'])
            check(value['images']==[a['digest'],*(d[k]['digest'] for k in tags),ids[0]],'changed anchors')
            surface[key] = value
        same = conjunction(*surface.values())
        report = eye.witness(axes,initial['reply'],base,origin_frames(d,views),(now,frame(wide)),
                             direct['reply'],signed.RADII)
        check(ids==report['images'][-2:] and content(report['movement'])==content(motion['sync'][j]['motion']),
              'different motion estimate')
        wide_check = witness.verify_wide(report['report'],report['movement'],history)
        sequence.append(dict(images=ids,tag=tag,primary=j==0,authority=False,
            readings={k:eye.review.original(v) for k,v in events.items()},surface=surface,aligned=same,
            wide=wide_check,detail=report,columns=direct['reply']['facts']['by_column']))
    print(group,n,'checked three open exposures',flush=True)
    return sequence


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    hd = exp.hd
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'different reader')
        rows = {p:{n:observation(p,n,ask) for n in SLOTS} for p in PINS}
    check(plan()==cfg,'different optical study')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(group,n,seq,camera):
    root = DATA/group
    folder,files = root/n,read(root/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    station = read(root/'registration.json')['station']
    model = still.trial.first.reach.constants()[0]
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as src:
        nodes,tcp = src['nodes'],src['tcp']
    fixed = bool(np.array_equal(tcp[483:534],np.broadcast_to(tcp[483],tcp[483:534].shape)))
    spans = material.spans(nodes[143],nodes[533])
    geometry = sha256(np.ascontiguousarray(nodes[[143,483,533]]).tobytes()).hexdigest()
    history = [(d[k]['decision'],d['dual_evidence'][k]['view']) for k in d['recovery']['observed']]
    results = []
    for j,x in enumerate(seq):
        k,w = (END,'dual_'+END) if j==0 else validate(d,END,j-1)
        check(x['images']==[d[k]['digest'],d[w]['digest']]==x['detail']['images'][-2:]
              and x['tag']==k and x['wide']==witness.verify_wide(x['detail']['report'],x['detail']['movement'],history)
              and x['aligned']==conjunction(*x['surface'].values()),'changed decision or image')
        now = dual.image(folder,files,k,x['images'][0])
        blade = screen.geometry(d,camera,END,now,station,model,x['images'][0])
        results.append(dict({k:v for k,v in x.items() if k!='detail'},fixed=fixed,spans=spans,
                            geometry=geometry,blade=blade))
    return results


def summarize(rows):
    check(list(rows)==list(PINS),'missing paired control')
    metrics = {}
    for group,slots in rows.items():
        check(list(slots)==list(SLOTS) and all(len(v)==3 for v in slots.values()),'missing arrival')
        values = []
        for seq in slots.values():
            for i,x in enumerate(seq):
                check(x['primary']==(i==0) and list(x['readings'])==list(TAGS[:-1])
                      and list(x['surface'])==list(PAIRS) and not x['authority'] and not x['blade']['authority']
                      and x['aligned']==conjunction(*x['surface'].values()) and not x['wide']['authority']
                      and all(v['images'][-1]==x['images'][0] and not v['authority'] for v in x['surface'].values()),
                      'unverified optical result')
                values.append(x)
        check(len({i for x in values for i in x['images']})==12,'reused camera exposure')
        def normal(x):
            return x['fixed'] and all(v['action']=='in_band' for v in x['spans'].values())
        def passed(x):
            return normal(x) and x['blade']['good'] and x['wide']['consistent'] and x['aligned']
        metrics[group] = dict(n=len(values),geometries=len({x['geometry'] for x in values}),
            accepted={k:sum(x['readings'][k]['accepted'] for x in values) for k in TAGS[:-1]},
            surface={k:dict(Counter(x['surface'][k]['reason'] for x in values)) for k in PAIRS},
            normal=sum(normal(x) for x in values),blade=sum(x['blade']['good'] for x in values),
            wide=sum(x['wide']['consistent'] for x in values),aligned=sum(x['aligned'] for x in values),
            primary=sum(x['primary'] and passed(x) for x in values),joint=sum(map(passed,values)))
    return dict(groups=metrics,screen=metrics[candidate.ID]['joint']==6,authority=False,qualification=False,
                independent_trials=0)


def score(pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'changed prediction or prior assessment')
    with still.wall.eye.channel(*still.trial.first.archive.constants()) as camera:
        rows = {p:{n:grade(p,n,seq,camera) for n,seq in group.items()}
                for p,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),'changed optical evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and locked predictions')
        score(sys.argv[2])
