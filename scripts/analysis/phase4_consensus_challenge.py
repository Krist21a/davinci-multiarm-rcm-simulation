"""Frozen surface correspondence against moving-grasper histories and stationary placements."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_surface_consensus_screen as screen
from phase4_surface_consensus_screen import (vision,dual,material,sync,sha,read,emit,check,lock,DATA,HOME,ROOT,
                                              SLOTS,NEW,OLD,STAGE,NEAR)
import phase4_stationary_peaks as peaks

ID = 'phase4_consensus_challenge_v1'
OUT = DATA/ID
PARENT = '17bb73bf6f00f3861d106ffe94ee298bf53f6f06a83437fcfd37c1cb926aa83a'
SERIES = ('peak_return','direction_high','direction_low','reversal_high','reversal_low')
BATCHES = tuple('phase4_'+k+'_v1' for k in SERIES)
TARGETS = (NEW,OLD)


def plan():
    history = screen.OUT
    check(sha(history/'summary.json')==PARENT==sha(HOME/screen.ID/'summary.json')
          and read(history/'summary.json')['scores']==sha(history/'scores.json')
          and read(history/'start.json')==screen.protocol()
          and read(history/'lock.json')==lock(history),'different first screen')
    studies = {}
    for parent in BATCHES:
        root = DATA/parent
        cfg = read(root/'field/summary.json')
        check(cfg['verified']==4 and cfg['physical']==sha(root/'lock.json')==sha(HOME/parent/'lock.json')
              and sha(root/'field/summary.json')==sha(HOME/parent/'field/summary.json')
              and cfg['scores']==sha(root/'field/scores.json') and cfg['lock']==sha(root/'field/lock.json')
              and read(root/'field/lock.json')==lock(root/'field'),'unbound historical study')
        studies[parent] = sha(root/'field/summary.json')
    sources = [Path(__file__),*(Path(m.__file__) for m in (screen,vision,peaks,peaks.change,peaks.shaft))]
    return dict(id=ID,parent=PARENT,studies=studies,slots=list(SLOTS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                design='Keep the first surface estimator unchanged. Use earlier stationary exposures '
                '353 and 354 in all 20 two-cut fixture histories and retain all three paired targets per '
                'trajectory. Report stationary-bracket results separately and jointly with the surface-only '
                'hypothesis. Reference for motion is 354, and the preceding confirmed wide image at placement. '
                'Require at least four real limit excursions with all four native depth paths available '
                'and two different initial histories among those. Keep false normal on left separate from '
                'opposite-side or global excursions. Joint guard must clear no excursion on any width, '
                'reject all missing wide controls and retain all 12 primary and repeated stage frames. '
                'Report all false normals, missing and repeated observations. This tests components only. '
                'No independent qualification, no new control action or authorization.',
                authority=False,qualification=False,independent_trials=0)


def motion(a,b,u):
    x = peaks.observe(a,b,u)
    check(x['negative_controls']==4 and not x['authority'] and x['images']==[
        vision.tracking.fingerprint(f) for f in (a,b)] and all(x[k]==v for k,v in peaks.screen(
        x['pairs'],u).items()),'changed wide motion evidence')
    return dict(images=x['images'],bracket=x['bracket'],center=x['center'],missing=x['negative_controls'])


def observe(p,n):
    root = DATA/p
    files = read(root/'lock.json')
    d = read(dual.evidence(root/n,files,'run.json'))
    entry = d['observations']['arrival']
    axes = entry['call']['result']
    u = np.asarray(axes['u'],float)
    check(axes['observed'] and axes['bound'] and entry['digest']==axes['digest'] and entry['steps']==144,
          'different reference')
    def frame(k):
        return dual.image(root/n,files,k,(entry if k=='arrival' else d[k])['digest'])
    def pair(i):
        hd,wide = 'recovery_'+str(i),'field_'+str(i+1)
        a,b = d[hd],d[wide]
        check(a['steps']==b['instant']['tick'] and a['stamp']==b['instant']['stamp']
              and b['serial']==i+1,'mismatched optical images')
        return hd,wide
    if p in TARGETS:
        source = read(screen.OUT/'predictions.json')[p][n][STAGE]
        keys = [(STAGE,'dual_'+STAGE),*(sync.validate(d,STAGE,i) for i in range(2))]
        prev = 'dual_'+NEAR[1]
        check(d[prev]['paired_digest']==d[NEAR[1]]['digest'] and d[prev]['stamp']==d[NEAR[1]]['stamp'],
              'changed wide reference')
    else:
        base = frame('arrival'),d['hold']['arrival']['reply']
        prior,prev = pair(0)
        origins = [(frame('second_park'),d['hold']['second_park']['reply']['current']),
                   (frame(prior),d[prior]['event']['reply']['current'])]
        check(d['second_park']['steps']==353 and d[prior]['steps']==354
              and d['second_park']['consumed'] and d[prior]['stamp']>d['second_park']['stamp'],'wrong reference')
        keys = [pair(i) for i in (1,2,3)]
        source = [vision.compare(base,origins,frame(hd),u) for hd,_ in keys]
    rows = []
    old = frame(prev)
    for v,(hd,wide) in zip(source,keys,strict=True):
        check(v['images'][-1]==d[hd]['digest'] and not v['authority'],'invalid primary frame')
        w = motion(old,frame(wide),u)
        rows.append(dict(tag=hd,view=v,motion=w,joint=v['usable'] and w['bracket']))
    print(p,n,[(v['view']['reason'],v['motion']['bracket']) for v in rows],flush=True)
    return rows


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {p:{n:observe(p,n) for n in (SLOTS if p in BATCHES else SLOTS[2:])}
            for p in (*BATCHES,*TARGETS)}
    check(cfg==plan(),'changed input sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(p,n,values):
    folder = DATA/p/n
    files = read(folder.parent/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as src:
        nodes,tcp = src['nodes'],src['tcp']
    if p in BATCHES:
        check(np.array_equal(tcp[352],tcp[353]),'physical reference changed')
    origin = sha256(np.ascontiguousarray(nodes[[143,352]]).tobytes()).hexdigest()
    result = []
    for i,v in enumerate(values):
        tag = v['tag']
        k = tag if p in BATCHES else STAGE
        t = d[k]['steps']
        check(t==((366,374,382)[i] if p in BATCHES else 515)
              and v['view']['images'][-1]==d[tag]['digest'],'wrong exposure')
        truth = material.spans(nodes[143],nodes[t-1])
        state = sha256(np.ascontiguousarray(nodes[[143,352,t-1]]).tobytes()).hexdigest()
        result.append(dict(v,actual=truth,tick=t,origin=origin,geometry=state))
    return result


def summarize(rows):
    check(list(rows)==list((*BATCHES,*TARGETS)),'missing history')
    fixtures,targets = [],[]
    for p,group in rows.items():
        check(list(group)==list(SLOTS if p in BATCHES else SLOTS[2:]),'changed series')
        for n,seq in group.items():
            check(len(seq)==3 and len({v['view']['images'][-1] for v in seq})==3,'missing paired exposure')
            for v in seq:
                m,w = v['view'],v['motion']
                check(w['missing']==4 and not m['authority'] and (not w['bracket'] or w['center'])
                      and v['joint']==(m['usable'] and w['bracket']) and m['usable']==(m['reason']=='corroborated'),
                      'unbound decision')
                (fixtures if p in BATCHES else targets).append(v)
    def abnormal(v):
        return any(t['action']!='in_band' for t in v['actual'].values())
    bad = [v for v in fixtures if abnormal(v)]
    def measured(v):
        r = v['view']
        return len(r['paths'])==4 and all(x[k]['rows']==r['rows'] and x[k]['mm'] is not None
               for x in r['paths'] for k in ('loaded','relative'))
    complete = [v for v in bad if measured(v)]
    local = [v for v in bad if v['actual']['left']['action']!='in_band']
    origins = len({v['origin'] for v in complete})
    false = sum(v['joint'] for v in bad)
    quiet = sum(v['joint'] for v in targets)
    check(len(fixtures)==60 and len(targets)==12 and not any(map(abnormal,targets)),'different controls')
    return dict(fixtures=len(fixtures),origins=len({v['origin'] for v in fixtures}),
                unique=len({v['geometry'] for v in fixtures}),unsafe=len(bad),unsafe_measured=len(complete),
                measured_origins=origins,unique_measured=len({v['geometry'] for v in complete}),
                unsafe_left=len(local),measured_left=sum(map(measured,local)),
                local_false=sum(v['view']['usable'] for v in local),
                surface_false=sum(v['view']['usable'] for v in bad),wide_false=sum(v['motion']['bracket'] for v in bad),
                joint_false=false,accepted=sum(v['joint'] for v in fixtures),target_quiet=quiet,
                reasons=dict(Counter(v['view']['reason'] for v in fixtures)),missing=4*(len(fixtures)+len(targets)),
                screen=bool(len(complete)>=4 and origins>=2 and false==0 and quiet==12),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and plan()==read(OUT/'start.json') and not (OUT/'scores.json').exists(),'different predictions')
    rows = {p:{n:grade(p,n,seq) for n,seq in group.items()} for p,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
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
