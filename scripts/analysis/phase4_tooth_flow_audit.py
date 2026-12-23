"""Freeze native left jaw texture travel, then grade against archived motion readbacks."""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_visible_span as span
from phase4_visible_span import HOME,DATA,ROOT,read,sha,emit,check,lock,SLOTS,history
import phase4_tooth_flow as eye
import phase4_uneven_transfer as old
import phase4_uneven_response_audit as experiment

ID = 'phase4_tooth_flow_v1'
OUT = DATA/ID
PARENT = experiment.trial.ID
PIN = 'f08ec9d78120a6dd8b20a3095bb6fb80d366d8143d1d444092c3d4565e5c6294'
COMPARE = '20a0026d39355390988a65dff2dee3c8b6d220e7535b7bb62438c5ec0f74379b'
SCREEN = 'd9677a5916ebdea0cef2ead01e63a0b4be1f6c7456c7c510132dbccae57dd7a9'


def plan(pin):
    check(pin==PIN and read(HOME/span.ID/'start.json')==span.plan(span.PIN),'wrong cohort')
    for k,key in ((span.ID,PIN),(old.ID,COMPARE),(PARENT+'/audit',SCREEN)):
        p = HOME/k
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==key==sha(DATA/k/'summary.json') and sha(p/'scores.json')==s['scores']
              and sha(p/'lock.json')==s['lock']==sha(DATA/k/'lock.json')
              and lock(DATA/k)==read(p/'lock.json'),'unsealed record')
    check(sha(HOME/PARENT/'lock.json')==sha(DATA/PARENT/'lock.json')==
          read(HOME/PARENT/'audit/start.json')['physical'],'wrong paired images')
    paths = [Path(__file__),*(Path(m.__file__) for m in (eye,old,span,history.prior,experiment,
             experiment.reader)),ROOT/'scripts/vision/phase4_open_visible_entry.py',
             ROOT/'scripts/vision/phase4_uneven_reader.py',ROOT/'scripts/vision/phase4_slit_entrance.py']
    return dict(id=ID,parent=pin,comparison=COMPARE,screen=SCREEN,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                groups=[*read(HOME/span.ID/'start.json')['groups'],PARENT],
                bands={k:list(v) for k,v in eye.BANDS.items()},authority=False,qualification=False,
                independent_trials=0,design='Retrospective developmental comparison. Fixed camera. '
                'Two separated native left metal patches, measured depth per ray and the original '
                'loaded optical axis. No fitted gain. One historical symmetric return used in '
                'development. Assess all 242 prior frames and eight preceding uneven observations. '
                'Compare on the same 21 exposures as the wide calibration transfer. Grade against '
                'signed readback relative to second park. Repeated states and missing values are '
                'reported. Propose changing only left amplitude for offline dynamics if both '
                'images agree, preserving original rejections, direction, right reading, reserves '
                'and travel cap. Timer covers both segmentations and fits with cached park reported '
                'separately. No support inference, exposure substitution or motion.')


def schedule():
    queue = [{k:r[k] for k in ('group','slot','index','tick','images')} for r in span.evidence()]
    fresh = read(DATA/PARENT/'audit/predictions.json')
    for n in SLOTS:
        for i,sample in enumerate(fresh[n]['samples']):
            ids = sample['images']
            queue.append(dict(group=PARENT,slot=n,index=i,tick=414+i,images=[ids[0],ids[3]]))
    check(len(queue)==250,'incomplete schedule')
    return queue


def observe(group,n,seq):
    files = read(HOME/group/'lock.json')
    path = DATA/group/n
    check(sha(path/'run.json')==files[n+'/run.json'],'changed observation index')
    d = read(path/'run.json')
    load = d['observations']['arrival']
    axis = load['call']['result']['u']
    check(load['steps']==144 and load['call']['result']['observed'] and d['second_park']['steps']==353,
          'missing reference')
    def process(key):
        (rgb,z),digest = history.prior.frame(path,files,key)
        check(digest==d[key]['digest'],'changed image')
        start = perf_counter_ns()
        surface = eye.surface((rgb,z,z>0.))
        return surface,start,digest
    first,start,park = process('second_park')
    elapsed = (perf_counter_ns()-start)*1.e-6
    out = []
    for item in seq:
        tag = 'recovery_'+str(item['index'])
        now,start,digest = process(tag)
        obs = eye.measure(first,now,axis)
        ms = (perf_counter_ns()-start)*1.e-6
        check(item['images']==[load['digest'],digest] and item['tick']==d[tag]['steps'],'wrong source image')
        out.append(dict(item,park=park,axis=axis,observation=obs,park_ms=elapsed,ms=ms))
    return out


def predict(pin):
    cfg = plan(pin)
    queue = schedule()
    records = []
    for g in cfg['groups']:
        for n in SLOTS:
            seq = [r for r in queue if (r['group'],r['slot'])==(g,n)]
            records.extend(observe(g,n,seq))
        print(g,len(records),flush=True)
    original = read(DATA/PARENT/'audit/predictions.json')
    plans = {}
    for n in SLOTS:
        pair = [x for x in records if x['group']==PARENT and x['slot']==n]
        for x,v in zip(pair,original[n]['samples'],strict=True):
            check(v['images'][1]==x['park'],'wrong paired park')
        prev = original[n]['prediction']
        plans[n] = dict(original=prev,proposal=eye.substitute(prev,[r['observation'] for r in pair]))
    check(cfg==plan(pin),'changed calibration')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(records=records,plans=plans))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(records):
    compare = read(HOME/old.ID/'scores.json')['rows']
    previous = {(PARENT if r['group']=='uneven' else old.trial.ID,r['slot'],r['index']):r for r in compare}
    out = []
    cached = None
    for x in records:
        g,n,i,t = (x[k] for k in ('group','slot','index','tick'))
        if (g,n)!=cached:
            path = DATA/g/n/'support.npz'
            h = read(HOME/g/'lock.json')[n+'/support.npz']
            check(sha(path)==h,'wrong support')
            with np.load(path,allow_pickle=False) as raw:
                tcp,u = raw['tcp'],raw['u']
            check(sha(path)==h and tcp.shape[1:]==(2,3,4) and abs(np.linalg.norm(u)-1.)<1.e-6,'changed pose')
            cached = g,n
        pair = tcp[[352,t-1],0]
        mm = float(1000.*(pair[1,:,3]-pair[0,:,3])@u)
        old_row = previous.get((g,n,i))
        baseline = None
        if old_row:
            check(old_row['images'][1]==x['park'] and old_row['images'][3]==x['images'][1] and
                  old_row['tick']==t and abs(mm-old_row['actual'][0])<1.e-6,'inconsistent readback')
            baseline = old_row['sides'][0]['readings']['texture']
        out.append(dict(x,actual=mm,wide=baseline,state=sha256(pair.tobytes()+u.tobytes()).hexdigest()))
    return out


def errors(rows,method):
    def value(r):
        if method=='wide':
            return r['wide']
        a = r['observation']
        if method=='both':
            return a['mm']
        b = a['patches'].get(method)
        return None if b is None else b['mm']
    err = [abs(value(r)-r['actual']) for r in rows if value(r) is not None]
    return dict(read=len(err),missing=len(rows)-len(err),mean_mm=float(np.mean(err)) if err else None,
                max_mm=max(err,default=None))


def summarize(rows,plans):
    paired = [r for r in rows if r['wide'] is not None]
    check(len(rows)==250 and len(paired)==21 and list(plans)==list(SLOTS),'changed comparisons')
    for n,p in plans.items():
        samples = [r['observation'] for r in rows if r['group']==PARENT and r['slot']==n]
        check(p['proposal']==eye.substitute(p['original'],samples),'different proposal')
    result = {}
    for name,data in (('history',rows[:218]),('recovered',rows[218:242]),('uneven',rows[242:]),
                      ('transfer',paired),('all',rows)):
        distinct = {r['state'] for r in data}
        keys = [*eye.BANDS,'both']+(['wide'] if name in ('transfer','uneven') else [])
        result[name] = dict(frames=len(data),states=len(distinct),
                            images=len({(r['park'],r['images'][1]) for r in data}),
                            methods={k:errors(data,k) for k in keys},
                            cached_200_ms=sum(r['ms']<=200. for r in data),
                            cold_200_ms=sum(r['ms']+r['park_ms']<=200. for r in data))
    return dict(groups=result,proposals=sum(x['proposal'] is not None for x in plans.values()),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(PIN)
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified forecast')
    pred = read(OUT/'predictions.json')
    check(schedule()==[{k:r[k] for k in ('group','slot','index','tick','images')} for r in pred['records']],
          'changed sequence')
    rows = grade(pred['records'])
    result = summarize(rows,pred['plans'])
    check(cfg==plan(PIN) and lock(OUT)==read(OUT/'lock.json'),'changed evidence')
    emit(OUT/'scores.json',dict(records=rows,plans=pred['plans']))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply report or forecast seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
