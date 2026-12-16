"""Fixed RGB response development at a common current-tile phase on the first P1 batch only."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_wide_stride as prior
from phase4_wide_stride import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous
import phase4_wide_color_stride_worker as worker
from phase4_wide_color_stride_worker import COLORS,GAINS,PHASE,FAR

ID = 'phase4_wide_color_stride_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = '71e6d51c8ba4792eba26624e8e34e5d9983212618b379fc6a655261df1e15099'
DOMAIN = HOME/'phase4_wide_domain_v1/summary.json'


def registration():
    plan = prior.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and not report['eligible'] and report['matched']==432
          and read(BASE/'start.json')==plan and sha(BASE/'scores.json')==report['scores']
          and sha(BASE/'lock.json')==report['lock']==sha(prior.OUT/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json')),
          'changed stride comparison')
    domain = read(DOMAIN)
    medians = [domain[name]['native']['median_rgb'] for name in ('train3','live3')]
    check(medians==[[93,46,52],[131,64,73]] and plan['sources'][DOMAIN.relative_to(ROOT).as_posix()]==sha(DOMAIN),
          'changed color evidence')
    grid = read(BASE/'scores.json')
    distances = []
    for j,setting in enumerate(prior.MEASURE):
        for i,m in enumerate(prior.MODES):
            readings = [r[j]['phases'][i] for r in grid.values()]
            if all(e[0]=='BELOW_CERT' for e in readings):
                distances.append((max(max(e[2][0]-3.,3.-e[2][1]) for e in readings),m,setting))
    check(len(distances)==234 and min(distances)[1:]==(PHASE,(.41,FAR)),'changed development choice')
    files = [Path(__file__),Path(worker.__file__),Path(prior.__file__),
             *(BASE/(k+'.json') for k in ('start','summary','lock','scores'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,group=TRAIN,slots=SLOTS,sources=sources,parent=PIN,median_rgb=medians,
                reference=list(prior.REFERENCE),phase=PHASE,far=FAR,colors=[list(s) for s in COLORS],
                design='Exploratory, same first four development exposures, no independent evidence. '
                       'Use the phase and range with the smallest worst interval miss on the preceding '
                       'grid (lexicographically smallest setting at ties). Original reference. Compare '
                       'the whole-sensor response in all channels on a common 9 by 9 by 9 grid around '
                       'the approximate training-to-live color ratio times gain 0.60. No spatial '
                       'editing, case-specific settings, model updates, masking of veto points, '
                       'compensation of numerical estimates, motion or qualification. Seal before '
                       'matching outputs and comparing with mechanical prefixes.',
                criteria='Reproduce all uniform-gain controls shared with the previous grid. Require '
                         'all four reference measurements and every phase origin and packet to match '
                         'their registered source. Require all four first cuts BELOW_CERT within '
                         '0.80 mm and intervals covering 3 mm. Rank by most common successful nearest '
                         'neighbours on the three color axes, then minimum worst error, then distance '
                         'to neutral 0.43 and lexicographic order. Select none if no four-way hit. '
                         'Any selected result needs separate tests with intact negatives, all original '
                         'vetoes, and independent verification before considering an online trial.',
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


def neighbors(s):
    for i,g in enumerate(s):
        for j in (GAINS.index(g)-1,GAINS.index(g)+1):
            if 0<=j<len(GAINS):
                yield (*s[:i],GAINS[j],*s[i+1:])


def summary(rows):
    check(list(rows)==SLOTS and all(len(r)==len(COLORS) for r in rows.values()),'lost colors')
    control = read(BASE/'scores.json')
    matches = 0
    for j,s in enumerate(COLORS):
        if len(set(s))==1 and (s[0],FAR) in prior.MEASURE:
            index = prior.MEASURE.index((s[0],FAR))
            for n in rows:
                check(control[n][index]['phases'][prior.MODES.index(PHASE)]==rows[n][j],'changed control')
                matches += 1
    check(matches==28,'missing overlap')
    counts = Counter()
    eligible = {}
    for j,s in enumerate(COLORS):
        events = [r[j] for r in rows.values()]
        k = sum(map(prior.qualifies,events))
        counts[k] += 1
        if k==4:
            eligible[s] = max(abs(e[1]-3.) for e in events)
    def order(s):
        return (-sum(t in eligible for t in neighbors(s)),eligible[s],sum(abs(g-.43) for g in s),s)
    selected = min(eligible,key=order,default=None)
    return dict(matched=matches,histogram={str(i):counts[i] for i in range(5)},eligible=len(eligible),
                selection=list(selected) if selected else None,total=len(COLORS)*4,
                max_error_mm=eligible.get(selected),neighbors=-order(selected)[0] if selected else 0,
                slots={n:dict(hits=sum(map(prior.qualifies,r)),counts=dict(Counter(x[0] for x in r)))
                       for n,r in rows.items()},authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed grid')
    raw,old = read(OUT/'predictions.json'),read(prior.OUT/'predictions.json')
    check(list(raw)==list(old)==SLOTS,'different development cases')
    rows = {}
    for n,record in raw.items():
        log,frames = previous.images(TRAIN,n)
        prior.prior.baseline.physical(TRAIN,n,log)
        check(record['pins']==old[n]['pins']==list(map(host.optics.fingerprint,frames.values()))
              and len(record['values'])==1,'changed frames or reference')
        series = record['values'][0]
        check(series['before']==old[n]['values'][0]['before'] and series['before']['event']['status']=='UNCUT',
              'different reference')
        rgb,z = frames['second']
        grid = rows[n] = []
        for s,x in zip(COLORS,series['after'],strict=True):
            check(list(x)==[PHASE],'different lattice')
            measurement = x[PHASE]
            a,b = measurement['origins']
            event = measurement['event']
            check(a==b and len(a)==2 and all(0<=v<=384 and v%4==1 for v in a)
                  and event['setting']==list(s),'changed region or response')
            converted = np.rint(rgb*np.asarray(s)).astype(np.uint8)
            expected = (converted,np.where(z<FAR,z,np.float32(0.)))
            check(event['digest']==host.optics.fingerprint(expected),'different input')
            prior.ORIGINAL.stages(event)
            grid.append([event['reason'] or event['status'],event['mm'],event['interval']])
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
