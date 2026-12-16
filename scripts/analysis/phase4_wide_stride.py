"""One common quantization of observed current origins. No case index reaches the detector."""
from collections import Counter
from pathlib import Path
import sys

import phase4_wide_tracking_geometry as prior
from phase4_wide_tracking_geometry import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous,MEASURE
import phase4_wide_stride_worker as worker

ID = 'phase4_wide_stride_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = 'd23b59b80df9f59ebb1cfae407e6684750716b0542ea06cf100da5f10bf496dd'
ORIGINAL = prior.prior
MODES = worker.MODES
REFERENCE = worker.REFERENCE
hit = ORIGINAL.parent.hit


def registration():
    plan = prior.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report['matched']==1296 and read(BASE/'start.json')==plan
          and sha(BASE/'scores.json')==report['scores'] and sha(BASE/'lock.json')==report['lock']
          ==sha(prior.OUT/'lock.json') and read(BASE/'lock.json')==
          dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json')),
          'unbound geometry')
    check(REFERENCE==ORIGINAL.REFS[0] and len(MEASURE)==108 and len(MODES)==16,'wrong controls')
    files = [Path(__file__),Path(worker.__file__),Path(prior.__file__),
             ROOT/'scripts/learn/slit_lip_track_net_v4.py',*(BASE/(k+'.json') for k in ('start','summary','lock','scores'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,group=TRAIN,slots=SLOTS,sources=sources,parent=PIN,
                reference=list(REFERENCE),measurements=plan['measurements'],phases=list(MODES),
                design='Explore the actual four-pixel stride of the tracker on the same first four '
                       'development pairs. Unmodified reference at 0.60 and 300 mm. For each of '
                       '108 post settings and all 16 lattice phases round the observed current '
                       'tile origin in both frames to the nearest lattice point. At most two pixels '
                       'per axis, lower at ties, no padding, missing depth replacement, selection '
                       'by slot, label, truth, correction to the output or temporal retry. Check '
                       'each numeric result using the original geometry, aperture veto and interval. '
                       'No original deployment changes, authority, new families or qualification.',
                criteria='Require each of 432 existing current-tile controls and 4 references reproduced '
                         'exactly, including tracked points and rejections. Require 16 distinct nearby '
                         'tiles per pair. Seal before checking actual first cuts. Each qualifying setting '
                         'must be identical across all four slots, BELOW_CERT within 0.80 mm of '
                         'the verified actual prefix, with that prefix in the original interval. Rank '
                         'qualifying settings by most adjacent common responses on each gain and range '
                         'axis among the 108, then least maximum error and lexicographic order. No '
                         'selection if none succeed. Require a separate confirmation with full '
                         'history and intact counterexamples before considering any new live test.',
                authority=False,qualification=False,new_families=0)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    sensor = trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for n in SLOTS:
            _,frames = previous.images(TRAIN,n)
            pair = list(frames.values())
            pins = list(map(host.optics.fingerprint,pair))
            values = ask(window.FOCAL,pair)
            check(pins==list(map(host.optics.fingerprint,pair)) and len(set(pins))==2,'changed frames')
            records[n] = dict(pins=pins,values=values)
            print('read',n,flush=True)
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(trials,old):
    check(list(trials)==list(MODES),'missing phase')
    x,y = old['origins'][1]
    anchor = f'p{x%4}{y%4}'
    check(trials[anchor]==old,'original values changed')
    seen = set()
    result = []
    for mode,r in trials.items():
        a,b = r['origins']
        check(a==b and len(a)==2 and all(type(v) is int and 0<=v<=384 and v%4==int(p)
              and -2<=v-c<=1 for v,p,c in zip(a,mode[1:],(x,y),strict=True)),'misregistered tile')
        seen.add(tuple(a))
        e = r['event']
        check(e['setting']==old['event']['setting'] and e['digest']==old['event']['digest'],
              'different input')
        ORIGINAL.stages(e)
        result.append([e['reason'] or e['status'],e['mm'],e['interval']])
    check(len(seen)==16,'duplicate phase')
    return dict(origin=[x,y],phases=result)


def qualifies(item):
    status,mm,interval = item
    if status!='BELOW_CERT':
        check((mm is None and interval is None) or interval[0]<=mm<=interval[1],'malformed refusal')
        return False
    check(0.<=mm<9. and interval[0]<=mm<=interval[1],'malformed estimate')
    return hit(dict(status=status,mm=mm,interval=interval))


def adjacent(s):
    g,z = s
    for i in (0,1):
        values = sorted(t[i] for t in MEASURE if t[1-i]==s[1-i])
        j = values.index(s[i])
        for q in (j-1,j+1):
            if 0<=q<len(values):
                yield (values[q],z) if i==0 else (g,values[q])


def summary(rows):
    check(list(rows)==SLOTS and all(len(grid)==len(MEASURE) for grid in rows.values()),'unbalanced trials')
    counts,eligible,stats = Counter(),{},{}
    for n,grid in rows.items():
        control,fragile = 0,0
        cases = []
        for row in grid:
            x,y = row['origin']
            check(2<=x<=383 and 2<=y<=383 and len(row['phases'])==16,'incomplete tile coverage')
            cases.extend(row['phases'])
            control += qualifies(row['phases'][4*(x%4)+y%4])
            fragile += 0<sum(map(qualifies,row['phases']))<16
        stats[n] = dict(original=control,changed=fragile,hit=sum(map(qualifies,cases)),
                        counts=dict(Counter(a for a,b,c in cases)))
    for j,s in enumerate(MEASURE):
        for i,m in enumerate(MODES):
            subset = [grid[j]['phases'][i] for grid in rows.values()]
            successes = sum(map(qualifies,subset))
            counts[successes] += 1
            if successes==4:
                eligible[m,s] = max(abs(x[1]-3.) for x in subset)
    def order(key):
        m,s = key
        return (-sum((m,t) in eligible for t in adjacent(s)),eligible[key],key)
    selected = min(eligible,key=order,default=None)
    return dict(slots=stats,histogram={str(i):counts[i] for i in range(5)},eligible=len(eligible),
                selection=[selected[0],list(selected[1])] if selected else None,
                neighbors=-order(selected)[0] if selected else 0,max_error_mm=eligible.get(selected),
                matched=len(MEASURE)*4,references=4,total=len(MEASURE)*len(MODES)*4,
                authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed observations')
    raw,old = read(OUT/'predictions.json'),read(ORIGINAL.OUT/'predictions.json')
    check(list(raw)==list(old)==SLOTS,'changed inputs')
    rows = {}
    for n,record in raw.items():
        log,frames = previous.images(TRAIN,n)
        prior.baseline.physical(TRAIN,n,log)
        check(record['pins']==old[n]['pins']==list(map(host.optics.fingerprint,frames.values()))
              and len(record['values'])==1,'changed frames or reference')
        trial,control = record['values'][0],old[n]['values'][0]
        check(trial['before']==control['before'] and trial['before']['event']['status']=='UNCUT'
              and trial['before']['event']['setting']==list(REFERENCE),'different reference')
        grid = rows[n] = []
        for s,variants,original in zip(MEASURE,trial['after'],control['after'],strict=True):
            check(original['current']['event']['setting']==list(s),'misordered experiment')
            grid.append(verify(variants,original['current']))
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
