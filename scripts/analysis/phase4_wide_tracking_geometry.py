"""Decompose the first-bite tracking ablation, preserving every rejection and original read."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

import numpy as np

import phase4_wide_tracking as prior
from phase4_wide_tracking import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous,REFS,MEASURE
import phase4_wide_tracking_geometry_worker as worker
import phase4_wide_first_error as baseline
from phase4_wide_first_error import attribution

ID = 'phase4_wide_tracking_geometry_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = 'e7972951d02b786332c52b15bcd0a20abd838543d43ea6bb7fde8fdfd31cec0c'


def registration():
    plan = prior.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report['matched']==1296 and read(BASE/'start.json')==plan
          and sha(BASE/'scores.json')==report['scores'] and sha(BASE/'lock.json')==report['lock']
          ==sha(prior.OUT/'lock.json') and read(BASE/'lock.json')==
          dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json')),
          'changed tracking study')
    files = [Path(__file__),Path(worker.__file__),Path(prior.__file__),Path(baseline.__file__),
             Path(attribution.__file__),Path(attribution.bias.__file__),
             ROOT/'scripts/learn/s1b_reader_v4_1.py',*(BASE/(k+'.json') for k in ('start','summary','lock','scores'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,group=TRAIN,slots=SLOTS,sources=sources,parent=PIN,
                references=plan['references'],measurements=plan['measurements'],mode='current',
                design='Post hoc diagnosis on the same four full first-bite image pairs. Repeat all '
                       'shared-current tile trials, including every refusal. Keep the same network, '
                       'original noisy sensor values within range, 2 mm clearance veto and row rules. '
                       'Record actual decoded lips, bilateral 3D stations and aperture depth samples. '
                       'No truth, correction or new commands in the isolated optical process. Lock '
                       'before physical scoring. No new families or qualification.',
                criteria='Match all 12 previous reference and all 1296 current observations exactly. '
                         'Reproduce all aperture vetoes from their measured returns. Count obstructing '
                         'returns per veto without deleting pixels. For numeric results use the unique '
                         'segment matching within 0.0001 mm. Independently check six edges and three '
                         'rows at this exact stamp. Split station error, row-to-lip displacement, edge '
                         'error, perspective and round-off to 1e-9 mm. Preserve ambiguous cases. '
                         'For a diagnostic only, compare the lip estimate on the same segment of the '
                         'stationary pre-cut image if both positions were valid. No admission based on '
                         'that alternative, no fitting a correction or new interval.',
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


def reference_estimate(before,after,segment):
    i,j = [s//2 for s in segment]
    if not (before['valid'][i] and before['valid'][j]):
        return None
    centres = np.mean([before['lifted'][i],before['lifted'][j]],axis=1)
    uv = attribution.project(centres)
    axis = uv[1]-uv[0]
    if axis@axis<.25:
        return None
    f = float((np.mean(after['lips'],axis=0)-uv[0])@axis/(axis@axis))
    if not 0.<=f<=(1.08 if j==5 else 1.):
        return None
    z0,z1 = centres[:,2]
    return float(2*i+2*(j-i)*(f/z1)/((1.-f)/z0+f/z1))


def aperture(geometry,z,far):
    pixels = np.asarray(geometry['pixels'])
    check(pixels.ndim==2 and pixels.shape[1]==2 and len(pixels)>0 and pixels.min()>=0 and pixels.max()<512
          and len(set(map(tuple,pixels)))==len(pixels),'invalid aperture sample')
    observed = z[pixels[:,1],pixels[:,0]]
    depth = np.asarray(geometry['returns'],np.float32)
    check(np.array_equal(depth,np.where(observed<far,observed,np.float32(0.))),'changed measured return')
    levels = geometry['levels']
    check(len(levels)==2 and 0.<min(levels)<=max(levels)<far,'invalid bank level')
    valid = depth[depth>0.]
    bad = valid[valid<=max(levels)+.002]
    return dict(pixels=len(depth),measured=len(valid),veto=len(bad),
                nearest_mm=float((float(valid.min())-max(levels))*1000.) if len(valid) else None)


def grade(record,original,frame,actual):
    check(record['row']==original and record['event']==original['event'],'different optical decision')
    event = record['event']
    row = record['geometry']
    mm = event['mm']
    check(mm==row['geometry_mm'] and row['valid']==[v=='1' for v in event['flags'][-1]],
          'unbound measurement')
    result = dict(reason=event['reason'],mm=mm)
    blocked = event['reason']==worker.VETO
    if blocked or mm is not None:
        evidence = aperture(row,frame[1],event['setting'][1])
        check(blocked==bool(evidence['veto']),'different veto')
        result['aperture'] = evidence
    if mm is not None:
        check(event['status']=='BELOW_CERT','unexpected status')
        result.update(covered=event['interval'][0]<=3.<=event['interval'][1],interval=event['interval'])
        try:
            parts = attribution.explain(*actual,row,3,mm)
        except (ValueError,AssertionError) as exc:
            if str(exc)!='no unique match to measured geometry':
                raise
            result['ambiguous'] = True
        else:
            result['parts'] = parts
    return result


def describe(values):
    return dict(n=len(values),median=median(values),min=min(values),max=max(values)) if values else dict(n=0)


def summary(rows):
    check(list(rows)==SLOTS and all(len(r)==len(MEASURE)*len(REFS) for r in rows.values()),'missing observations')
    historical = read(BASE/'summary.json')
    slots = {}
    for n,grid in rows.items():
        numeric,blocked,components,ref = [],[],[],[]
        for event in grid:
            veto = event['reason']==worker.VETO
            mm = event['mm']
            check(('aperture' in event)==(veto or mm is not None),'missing aperture')
            if 'aperture' in event:
                info = event['aperture']
                check(0<=info['veto']<=info['measured']<=info['pixels'] and info['pixels']>0
                      and veto==bool(info['veto']) and bool(info['measured'])==(info['nearest_mm'] is not None),
                      'invalid veto')
            if veto:
                blocked.append(info)
            if mm is None:
                check('parts' not in event and 'reference_mm' not in event and bool(event['reason']),'unearned reading')
                continue
            lo,hi = event['interval']
            check(event['reason'] is None and lo<=mm<=hi and event['covered']==(lo<=3.<=hi)
                  and ('parts' in event)!=bool(event.get('ambiguous')),'mismatched interval')
            numeric.append(mm)
            if 'parts' in event:
                parts = event['parts']
                check(parts['measured']==mm and parts['stage']==3 and parts['total']==mm-3.
                      and abs(sum(parts[k] for k in baseline.PARTS)-parts['total'])<1.e-9,'unaccounted component')
                components.append(parts)
                if event['reference_mm'] is not None:
                    ref.append((mm,event['reference_mm']))
        hits = sum(bool(e.get('covered')) and abs(e['mm']-3.)<=.80 for e in grid)
        check(hits==historical['slots'][n]['modes']['current']['hits'],'lost numeric result')
        slots[n] = dict(estimates=describe(numeric),hits=hits,ambiguous=len(numeric)-len(components),
                        reasons=dict(Counter(e['reason'] or 'numeric' for e in grid)),
                        segments=dict(Counter(str(p['segment']) for p in components)),
                        terms=baseline.describe(components),
                        aperture=dict(vetoes=len(blocked),single=sum(e['veto']==1 for e in blocked),
                                      count=describe([e['veto'] for e in blocked]),
                                      nearest_mm=describe([e['nearest_mm'] for e in blocked])),
                        reference=describe([y for _,y in ref]),
                        after_same_subset=describe([x for x,_ in ref]),
                        improved=sum(abs(y-3.)<abs(x-3.) for x,y in ref))
    return dict(slots=slots,references=len(REFS)*len(rows),matched=sum(len(x) for x in rows.values()),
                authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed replay')
    raw,old = read(OUT/'predictions.json'),read(prior.OUT/'predictions.json')
    proof = read(HOME/TRAIN/'audit/scores.json')
    check(list(raw)==list(old)==SLOTS,'changed slots')
    rows = {}
    for n,record in raw.items():
        log,frames = previous.images(TRAIN,n)
        actual = baseline.physical(TRAIN,n,log)
        check(record['pins']==old[n]['pins']==list(map(host.optics.fingerprint,frames.values()))
              and proof[n]['bite']['edges']['newly_dead_edges']==6,'different frames or damage')
        grid = rows[n] = []
        for ref,seq,control in zip(REFS,record['values'],old[n]['values'],strict=True):
            first = seq['before']
            check(first['row']==control['before'] and first['event']==first['row']['event']
                  and first['event']['setting']==list(ref) and first['event']['status']=='UNCUT',
                  'changed reference')
            for s,x,y in zip(MEASURE,seq['after'],control['after'],strict=True):
                check(list(x)==['current'] and x['current']['event']['setting']==list(s),'missing input')
                event = grade(x['current'],y['current'],frames['second'],actual)
                if 'parts' in event:
                    event['reference_mm'] = reference_estimate(first['geometry'],x['current']['geometry'],
                                                               event['parts']['segment'])
                grid.append(event)
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print({n:(r['estimates'],r['ambiguous'],r['reference'],r['aperture']) for n,r in report['slots'].items()})


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
