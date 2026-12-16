"""Detached first-bite exposure development on one complete P1 batch, no joint approvals."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_wide_role_response as previous
from phase4_wide_role_response import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,GROUPS
sys.path.insert(0,str(ROOT/'scripts/learn'))
import phase4_wide_reference_worker as worker


ID = 'phase4_wide_reference_v1'
OUT = trial.DATA/ID
BASE = HOME/previous.ID
PIN = '7bd2ca1f1865b0f77f002f9d5071274c8dc845f730423ef553ad34dd54a2f761'
TRAIN = GROUPS[0]
FIELDS = ('status','reason','mm','interval')
FIXED = worker.REFERENCE
SETTINGS = worker.CONDITIONS


def registration():
    parent = previous.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report['original_matched']==31 and not report['eligible']
          and read(BASE/'start.json')==parent and sha(BASE/'scores.json')==report['scores']
          and sha(BASE/'lock.json')==report['lock']==sha(previous.OUT/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(previous.OUT/'predictions.json')),
          'unverified role experiment')
    check(FIXED==previous.REFERENCE==worker.FACTORS[0] and len(SETTINGS)==533
          and len(set(SETTINGS))==533 and TRAIN=='phase4_first_review_v2','unexpected matrix')
    files = [Path(__file__),Path(worker.__file__),Path(previous.__file__),
             *(BASE/(k+'.json') for k in ('start','scores','summary','lock')),
             *(ROOT/'scripts/learn'/(k+'.py') for k in ('s2q3_refdiag_tap_v1','s2q2_pipe_v1',
               's2u3b1_slit_reader_v5_1','s2u3b1_scale','s2u3b_slit_net_v5'))]
    sources = parent['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,parent=PIN,group=TRAIN,slots=SLOTS,
                fixed=list(FIXED),factors=[list(x) for x in worker.FACTORS],
                probes=[list(x) for x in worker.PROBES],settings=[list(x) for x in SETTINGS],
                design='Development only on the first four complete single strokes. One frozen optical '
                       'network, one pair at a time. No actions, timing claims, reference commits, '
                       'new families, qualification or access to held-out images. With measurement '
                       'fixed at 0.43 or 0.50 and 200 mm, vary the gain and range of the reference '
                       'alone. Report both the reference decision and detached output even if refused. '
                       'Trace each station through bilateral visibility, tracking, bank pixels and '
                       'lifting. Compare the reference at 0.60 and 300 mm with the previous replay. '
                       'Develop only one global response with that reference. Compare gains 0.38 to '
                       '0.78 in steps of 0.01 and the thirteen fixed cutoffs for all four slots. '
                       'Seal outputs before any comparison to previous readings or the prefix.',
                gates='Confirm the three-row prefix independently. Every overlapping original read '
                      'must match. A detached hit requires an intact reference and BELOW_CERT within '
                      '0.80 mm of 3 mm whose interval covers 3 mm. Select a single setting only '
                      'for 4/4 hits, rank by most adjacent 4/4 cells (immediate grid neighbours '
                      'on each axis), then smallest maximum error, closest to the previous 0.50 / '
                      '200 mm and lexicographic order. Report all results. No per-slot selection. '
                      'A selected setting still needs independent replay, intact controls and live '
                      'verification with every original check and veto.',
                new_families=0,authority=False,qualification=False)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    sensor = trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for name in SLOTS:
            _,frames = previous.images(TRAIN,name)
            pair = list(frames.values())
            pins = list(map(host.optics.fingerprint,pair))
            check(list(frames)==['pair','second'] and pins[0]!=pins[1],'invalid pair')
            values = ask(window.FOCAL,pair)
            check(pins==list(map(host.optics.fingerprint,pair)),'changed frames')
            rows[name] = dict(pins=pins,values=values)
            print('read',name,flush=True)
    check(registration()==plan,'changed plan')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(event,frame,setting,old=None):
    rgb,z = frame
    gain,far = setting
    expected = np.rint(np.arange(256)*gain).astype(np.uint8)[rgb],np.where(z<far,z,np.float32(0.))
    check(event['setting']==list(setting) and event['digest']==host.optics.fingerprint(expected),'changed image')
    flags = event['flags']
    check(len(flags)==5 and all(len(bits)==6 and set(bits)<={'0','1'} for bits in flags)
          and all((station[-1]=='1')==all(b=='1' for b in station[:4])
                  for station in zip(*flags,strict=True)),'wrong station support')
    if old is not None:
        check(old['digest']==event['digest'] and tuple(event[f] for f in FIELDS)==tuple(old['row'][k]
              for k in ('raw_action','reason','s_hat_mm','interval_mm')),'different measurement')
    return int(old is not None)


def hit(r):
    return (r['status']=='BELOW_CERT' and r['interval'][0]<=3.<=r['interval'][1]
            and abs(r['mm']-3.)<=.80)


def neighbors(setting):
    g,z = setting
    i,j = round(g*100),worker.RANGES.index(round(z*1000))
    return [(a/100,worker.RANGES[b]/1000) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1))
            if 38<=a<=78 and 0<=b<len(worker.RANGES)]


def rank(matrix):
    check(list(matrix)==list(SETTINGS),'unexpected grid')
    eligible = {s for s,r in matrix.items() if r['hits']==len(SLOTS)}
    def order(s):
        return (-len(eligible.intersection(neighbors(s))),matrix[s]['max_error_mm'],
                abs(s[0]-.50)+abs(s[1]-.20),s)
    return sorted(eligible,key=order)


def summary(rows):
    check(list(rows)==SLOTS,'changed slots')
    check(all(row['matched']==len(set(previous.SETTINGS).intersection(SETTINGS))+1
              and len(row['probes'])==len(worker.FACTORS) and row['ref']=='UNCUT'
              and len(row['grid'])==len(SETTINGS) for row in rows.values()),'unmatched controls')
    matrix = {}
    counts = Counter()
    for i,s in enumerate(SETTINGS):
        events = [row['grid'][i] for row in rows.values()]
        check(all(e['setting']==list(s) for e in events),'reordered settings')
        good = [e for e in events if hit(e)]
        counts[len(good)] += 1
        matrix[s] = dict(setting=list(s),hits=len(good),
                         max_error_mm=max((abs(e['mm']-3.) for e in good),default=None))
    selected = rank(matrix)
    return dict(matched=sum(r['matched'] for r in rows.values()),histogram={str(i):counts[i] for i in range(5)},
                eligible=len(selected),selection=list(selected[0]) if selected else None,
                best=matrix[selected[0]] if selected else None,
                neighbors=len(set(selected).intersection(neighbors(selected[0]))) if selected else 0,
                qualification=False,authority=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed predictions')
    original = read(previous.OUT/'predictions.json')
    actual = read(HOME/TRAIN/'audit/scores.json')
    data = read(OUT/'predictions.json')
    check(list(data)==SLOTS,'lost slot')
    rows = {}
    for n,rec in data.items():
        proof = actual[n]
        check(proof['bite']['passed'] and proof['bite']['exact_three'] and proof['second']['matched']
              and proof['second']['prefix']==3,'unverified prefix')
        _,frames = previous.images(TRAIN,n)
        check(rec['pins']==list(map(host.optics.fingerprint,frames.values())),'wrong sources')
        old = {s:t['observed'] for s,t in zip(previous.SETTINGS,original[TRAIN+'/'+n],strict=True)}
        matched,probes = 0,[]
        for x,point in zip(worker.FACTORS,rec['values'],strict=True):
            before,after = point['before'],point['after']
            matched += verify(before,frames['pair'],x,old[FIXED]['pair'] if x==FIXED else None)
            current = {}
            for s,e in zip(worker.conditions(x),after,strict=True):
                reference = old[s]['second'] if x==FIXED and s in old else None
                matched += verify(e,frames['second'],s,reference)
                current[s] = e
            probes.append(dict(before=before,after=[current[s] for s in worker.PROBES]))
        grid = [{key:e[key] for key in ('setting',*FIELDS)} for e in rec['values'][0]['after']]
        rows[n] = dict(matched=matched,ref=probes[0]['before']['status'],probes=probes,grid=grid)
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
