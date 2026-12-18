"""Paired camera sensitivity at the same mechanical states. Offline diagnostic only."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_recovery_reentry as parent
from phase4_recovery_reentry import ROOT,HOME,DATA,SLOTS,check,read,sha,emit,lock,trial,KEYS
from phase4_hold_self_flow import base,frame,io,SHAPE,source,CHOICE,physical

ID = 'phase4_recovery_crossed_v1'
OUT = DATA/ID
PIN = '413727714fbaae579e6d6261e94e4d29fba54e8104ae53700bdc2535c9da8e61'
FACTORS = ('reference','current','reference_rgb','reference_z','current_rgb','current_z')


def plan():
    p = HOME/parent.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==parent.plan()
          and read(p/'lock.json')['start']==sha(p/'start.json')
          and s==dict(parent.summarize(read(p/'scores.json')),scores=sha(p/'scores.json'),
                     lock=sha(p/'lock.json')),'changed source population')
    files = [Path(__file__),Path(parent.__file__),Path(physical.__file__),Path(source.__file__),
             Path(base.__file__),Path(io.__file__),ROOT/'scripts/analysis/phase4_hold_self_flow.py',
             trial.WORKER,trial.WORKER.with_name('phase4_hold_self_flow_worker.py')]
    return dict(id=ID,groups=parent.GROUPS,parent=PIN,sources={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Cross every available loaded reference with every post-park exposure for the same slot '
               'and exposure index across V9 to V11. Preserve the direct HD reader. Also exchange only '
               'the RGB or only the depth inside one of the two images, leaving the other image intact. '
               'Never issue an action or use mixed exposures as evidence of real recovery. Freeze all '
               'readings before admitting contrasts. Require identical camera, tick, tool readback and '
               'full physical node and grasper pose history through each compared exposure for contrasts. '
               'Keep all absences and ineligible mixtures. Compare discrete decisions at fixed opposite '
               'image and absolute changes for jointly readable observations. No independent sample, '
               'threshold change, qualification or operational permission.')


def inventory():
    groups = {}
    for key in KEYS:
        p,files,d = base.history(key)
        tags = d.get('recovery',{}).get('observed',[])
        check(tags==['recovery_'+str(i) for i in range(len(tags))],'bad chronology')
        groups[key] = (p,files,d,tags)
    return groups


def schedule(inputs):
    for slot in SLOTS:
        keys = [k for k in KEYS if k.endswith('/'+slot) and inputs[k][-1]]
        for i in range(max((len(inputs[k][-1]) for k in keys),default=0)):
            tag = 'recovery_'+str(i)
            yield slot+'/'+tag,tag,keys,[k for k in keys if tag in inputs[k][-1]]


def grid(refs,now):
    for a,b,c,d in product(refs,refs,now,now):
        if a==b or c==d:
            yield a,b,c,d


def photograph(record,tag):
    p,files,d,_ = record
    f = d['observations']['arrival'] if tag=='arrival' else d[tag]
    return frame(p,files,tag,f)


def predict():
    spec = plan()
    check(not OUT.exists(),'existing comparison')
    inputs = inventory()
    raw = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),io.channel(
            source.sensor.ADAPTER.v.optical.PY,trial.WORKER) as ask:
        for index,tag,refs,currents in schedule(inputs):
            before = {k:photograph(inputs[k],'arrival') for k in refs}
            after = {k:photograph(inputs[k],tag) for k in currents}
            items = raw[index] = []
            for a,b,c,d in grid(refs,currents):
                pair = (before[a][0],before[b][1]),(after[c][0],after[d][1])
                reply = ask(CHOICE,pair)
                check(reply['alignment']==CHOICE,'unexpected intrinsics')
                if a==b==c==d:
                    event = inputs[c][2][tag]['event']
                    check([source.sensor.optics.fingerprint(x) for x in pair]==event['ids']
                          and reply['current']==event['reply']['current']['baseline'],'changed original HD')
                items.append(dict(sources=[a,b,c,d],measurement=reply['current']['measurement']))
            print(index,len(items),flush=True)
    check(plan()==spec,'changed reader')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def states(inputs):
    frames = {}
    for key,(p,files,d,tags) in inputs.items():
        if not tags:
            continue
        check(sha(p/'support.npz')==files[p.name+'/support.npz'],'changed physical trace')
        with np.load(p/'support.npz',allow_pickle=False) as z:
            nodes,tcp = z['nodes'],z['tcp']
        check(len(nodes)==len(tcp)==d['recovery']['steps'] and np.isfinite(nodes).all()
              and np.isfinite(tcp).all(),'incomplete state history')
        station = read(HOME/p.parent.name/'registration.json')['station']
        for tag in ('arrival',*tags):
            row = d['observations'][tag] if tag=='arrival' else d[tag]
            tick = row['steps'] if tag=='arrival' else row['before']['tick']
            q = (row['q'],row['jaws']) if tag=='arrival' else row['arms']
            check(tick>0 and tick<=len(nodes) and row['stamp']==row['shutter']['stamp'],'unbound frame')
            h = sha256(str((station,tick,row['stamp'],q)).encode())
            for x in (nodes,tcp):
                h.update(x[:tick].tobytes())
            frames[key,tag] = h.hexdigest(),nodes[tick-1]
    return frames


def grade(raw):
    inputs = inventory()
    scenes = states(inputs)
    rows = {}
    check(list(raw)==[s[0] for s in schedule(inputs)],'lost measurements')
    for index,tag,refs,now in schedule(inputs):
        items = rows[index] = []
        for r,keys in zip(raw[index],grid(refs,now),strict=True):
            check(r['sources']==list(keys),'changed crossing')
            a,b,c,d = keys
            anchor,start = scenes[a,'arrival']
            support,end = scenes[c,tag]
            valid = anchor==scenes[b,'arrival'][0] and support==scenes[d,tag][0]
            m = r['measurement']
            if a==b==c==d:
                check(m==inputs[a][2][tag]['event']['reply']['current']['baseline']['measurement'],
                      'missed original')
            judge = physical.grade(m,start,end) if valid else None
            items.append(dict(keys=[KEYS.index(k) for k in keys],valid=valid,anchor=anchor,support=support,
                              action=m['action'],mm=m['e_out_mm'],rows=m['rows'],grade=judge))
    return rows


def contrast(items,kind):
    """Only vary the named input with all other inputs from intact exposures."""
    groups = defaultdict(list)
    for x in items:
        if not x['valid']:
            continue
        a,b,c,d = x['keys']
        fixed = None
        if kind=='reference' and a==b and c==d:
            fixed = (c,)
        elif kind=='current' and c==d and a==b:
            fixed = (a,)
        elif kind=='reference_rgb' and c==d:
            fixed = (b,c)
        elif kind=='reference_z' and c==d:
            fixed = (a,c)
        elif kind=='current_rgb' and a==b:
            fixed = (a,d)
        elif kind=='current_z' and a==b:
            fixed = (a,c)
        if fixed is not None:
            groups[x['anchor'],x['support'],fixed].append(x)
    for values in groups.values():
        yield from combinations(values,2)


def compare(subsets,k):
    pairs = [pair for v in subsets for pair in contrast(v,k)]
    read = [(x,y) for x,y in pairs if x['mm'] is not None and y['mm'] is not None]
    delta = [abs(x['mm']-y['mm']) for x,y in read]
    return dict(pairs=len(pairs),measured=len(read),
        missing_change=sum((x['mm'] is None)!=(y['mm'] is None) for x,y in pairs),
        row_change=sum(x['rows']!=y['rows'] for x,y in read),
        veto_change=sum({x['action'],y['action']}=={'in_band','overstretch_veto'} for x,y in read),
        mean_mm=float(np.mean(delta)) if delta else None,max_mm=max(delta,default=None))


def summarize(rows):
    items = [x for v in rows.values() for x in v]
    clean = [x for x in items if x['keys'][0]==x['keys'][1] and x['keys'][2]==x['keys'][3]]
    originals = [x for x in clean if x['keys'][0]==x['keys'][2]]
    check(all(x['valid'] for x in clean) and len(originals)==37 and all(
          (x['grade'] is not None)==(x['valid'] and x['mm'] is not None) for x in items),'unverified count')
    def count(xs):
        return dict(exposures=len(xs),actions=dict(Counter(x['action'] for x in xs)),
                    disagreements=sum(bool(x['grade'] and not x['grade']['agrees']) for x in xs))
    return dict(slots=len(KEYS),original=count(originals),crossed=count(clean),
                valid=sum(x['valid'] for x in items),excluded=sum(not x['valid'] for x in items),
                factors={k:compare(rows.values(),k) for k in FACTORS},
                online=False,qualification=False,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
