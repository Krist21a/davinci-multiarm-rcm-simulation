"""Compare image-only signs of remaining bilateral contraction, with withheld physical grading."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_bilateral_inward as eye
import phase4_tooth_flow_audit as teeth
import phase4_tooth_request as reader
import run_phase4_optical_bursts_v3 as live
from phase4_optical_bursts_audit import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,spans
from phase4_global_uncertainty import SOURCES

ID = 'phase4_bilateral_inward_v1'
OUT = DATA/ID
V2 = live.previous.ID
V3 = live.ID
HISTORY = 'phase4_bilateral_warning_v1'
FLOW = 'phase4_tooth_flow_v1'
PAIRS = 'phase4_tooth_request_v1'
AFTER = {'prior_after':'phase4_reacquire_v1','after':'phase4_tooth_views_v1'}
PINS = {
    HISTORY:'82316dc713f81a2199793b7eede724ac051fd9f2d5e27182fb3e268e8836118d',
    FLOW:'fccb085ae9038bfedd03160a9a8557c26d124b21223c69ad060fa809c5cbab01',
    PAIRS:'053bbb01d96e810df6fdc71b0a289c19f8c048d6d9fded97cda593f159a68979',
    'phase4_reacquire_v1/audit':'fe01c62a3eab5129d188a2645c1d25a71d9477d8d2aa61a9aae39141b677c005',
    'phase4_tooth_views_v1/audit':'21978dd40153bd8480cdb5ccde9c325eab3350468db1e1a5e9e0f28487db7d2d',
    V2+'/audit':'9e1a8d7329419bd0f647de7d0c675303276b7c2d7e89c0c0af94236dae789a03'}
PIN = '959218ab49038b84a3dc3c87d72cab39d2f1795417c7c8eed49daecc00adc6fb'
COHORTS = ('history',*AFTER,'v2','v3_prefix','v3_changed')


def plan():
    check(sha(live.SPEC)==PIN==live.PIN and sha(reader.SPEC)==reader.PIN,'changed input')
    for g,h in PINS.items():
        p = DATA/g
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==h==sha(HOME/g/'summary.json') and sha(HOME/g/'scores.json')==s['scores']
              and s['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p),'different archive '+g)
    paths = [Path(__file__),live.SPEC,reader.SPEC,live.AUDITOR,*(Path(m.__file__) for m in (
        live,teeth,teeth.history.prior,reader,eye,reader.native,reader.bounds,reader.direction)),
        ROOT/'scripts/analysis/phase4_pull_cadence.py']
    return dict(id=ID,protocol=PIN,pins=PINS,groups=list(COHORTS),methods=list(eye.METHODS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Before V3 scoring, lock a one-sided diagnostic of simultaneous contraction. '
                'Compare unchanged combined inward interval, plus left joint/teeth and right texture, '
                'plus both sides from both wide channels, then remove a full 0.15 mm slip allowance '
                'from every displacement. Use only the frozen optical gains. No new normal or motion '
                'decision. Count errors whenever any of left, right, full is not would_pull. '
                'Keep all 218 historical records including absent pairs, two pairs from each of '
                'eight prior returns, all V2/V3 images including stops. Separate V3 through 440 '
                'from changed V3 images. Verify exact 440 mechanical and image prefixes against V2. '
                'Report repeated inputs and physical states, and any late unmatched or failed trial. '
                'Consider for further independent validation only if reserve retains true examples '
                'on changed V3 views with zero errors across groups. No qualification or controller change.')


def register(pin):
    cfg = plan()
    check(pin==PIN and not (live.REPORT/'lock.json').exists(),'late registration')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    print('seal',sha(OUT/'start.json'),flush=True)


def add(rows,group,n,t,cohort,images,native,channels):
    check(len(images) in (2,5) and len(set(images))==len(images) and
          all(len(k)==64 for k in images) and (len(images)==5)==(channels is not None),'invalid views')
    channels = {k:channels[k] for k in SOURCES} if channels is not None else None
    rows.append(dict(group=group,slot=n,tick=t,cohort=cohort,images=images,native=native,channels=channels,
                     prediction=eye.inward(native,channels)))


def archive(rows):
    history = read(DATA/HISTORY/'predictions.json')
    prior = read(DATA/FLOW/'predictions.json')['records']
    for r in prior[:218]:
        g,n,i = r['group'],r['slot'],r['index']
        s = history[g][n]['samples'][i]
        pair = s['pair']
        check(s['images']==r['images'] and (pair is None or
              [pair[0],pair[1],pair[3]]==[r['images'][0],r['park'],r['images'][1]]),'different pair')
        add(rows,g,n,r['tick'],'history',pair or s['images'],r['observation'],s['channels'])
    returns = read(DATA/PAIRS/'predictions.json')
    for key,g in AFTER.items():
        for n in SLOTS:
            x = returns[n][key]['visual']
            for i,s in enumerate(x['samples']):
                check(s['images']==x['images'][:3]+x['images'][3+2*i:5+2*i],'different endpoint')
                add(rows,g,n,483+i,key,s['images'],x['patches'][i],s['channels'])


def optical(g,rows):
    p = DATA/g
    files = read(p/'lock.json')
    check(sha(p/'lock.json')==read(p/'audit/start.json')['physical'],'changed run')
    logs = read(p/'audit/predictions.json')
    check(list(logs)==list(SLOTS),'missing slot')
    for n,o in logs.items():
        if o is None:
            continue
        observed = o['observations']
        ids = o['images']
        check(len(ids)==3+2*len(observed) and sha(p/n/'run.json')==files[n+'/run.json'],'changed index')
        d = read(p/n/'run.json')
        axis = d['observations']['arrival']['call']['result']['u']
        def read_patch(key,digest):
            pixels,h = teeth.history.prior.frame(p/n,files,key)
            check(h==digest==d[key]['digest'],'wrong patch')
            return reader.native.surface((*pixels,pixels[1]>0.))
        first = read_patch('second_park',ids[1])
        for i,v in enumerate(observed):
            pair = ids[:3]+ids[3+i*2:5+i*2]
            key = 'recovery_'+str(i)
            t = live.task.TICKS[i]
            check(d[key]['steps']==t and v['images']==[pair[0],pair[3]],'wrong instant')
            native = reader.native.measure(first,read_patch(key,pair[3]),axis)
            if i<2:
                x = o['allocation']['samples'][i]
                check(native==o['allocation']['patches'][i] and x['images']==pair,'different initial estimate')
                channels = x['channels']
            else:
                x = o['gates'][i-1]['view']
                check(x['images']==pair,'different later pair')
                channels = x['measurements']
            cohort = 'v2' if g==V2 else 'v3_prefix' if t<=440 else 'v3_changed'
            add(rows,g,n,t,cohort,pair,native,channels)


def verify():
    check(plan()==read(OUT/'start.json') and read(live.REPORT/'lock.json')==lock(live.REPORT)
          and read(live.REPORT/'start.json')['spec']==PIN,'wrong optical seals')
    return sha(live.REPORT/'lock.json')


def predict(pin):
    check(pin==verify() and not (live.REPORT/'scores.json').exists(),'late prediction')
    rows = []
    archive(rows)
    for g in (V2,V3):
        optical(g,rows)
    check(pin==verify() and not (live.REPORT/'scores.json').exists(),'unblinded predictions')
    emit(OUT/'predictions.json',dict(witness=pin,records=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def physical(rows):
    def load(g,n):
        p = DATA/g/n/'support.npz'
        check(sha(p)==read(HOME/g/'lock.json')[n+'/support.npz'],'changed physical trajectory')
        with np.load(p,allow_pickle=False) as f:
            return f['nodes'],f['tcp']
    baseline = read(HOME/HISTORY/'scores.json')['records']
    prefixes = {}
    reviewed = {g:read(HOME/g/'audit/scores.json') for g in (*AFTER.values(),V2,V3)}
    for n in SLOTS:
        a,b = (reviewed[g][n] for g in (V2,V3))
        ax,at = load(V2,n)
        bx,bt = load(V3,n)
        prefixes[n] = dict(verified=b['verified'],identical=bool(a['verified'] and b['verified']
            and min(len(bx),len(ax))>=440 and np.array_equal(ax[:440],bx[:440])
            and np.array_equal(at[:440],bt[:440]) and
            a['observation']['images'][:9]==b['observation']['images'][:9]))
    cached = None
    records = []
    for i,r in enumerate(rows):
        g,n,t = r['group'],r['slot'],r['tick']
        if (g,n)!=cached:
            x,_ = load(g,n)
            cached = (g,n)
        now = x[t-1]
        actual = spans(x[143],now)
        labels = {k:v['action'] for k,v in actual.items()}
        state = sha256(np.stack((x[143],now)).tobytes()).hexdigest()
        if r['cohort']=='history':
            ref = baseline[i]
            check([g,n,t]==[ref[k] for k in ('group','slot','tick')] and
                  all(v==ref['labels'][k] for k,v in labels.items()),'different historical grade')
        else:
            ref = reviewed[g][n]
            check(ref['verified'] and actual==ref['spans'][str(t)],'unverified width')
            if g in AFTER.values():
                ids = ref['observation']['paired']
                j = 7+2*(t-483)
                check(r['images']==ids[:3]+ids[j:j+2],'wrong paired return')
        records.append(dict(r,labels=labels,state=state))
    return records,prefixes


def summarize(rows,prefixes):
    check(list(prefixes)==list(SLOTS) and all(r['cohort'] in COHORTS for r in rows),'unknown slot')
    seen = set()
    table = {}
    for group in COHORTS:
        seq = [r for r in rows if r['cohort']==group]
        ids = {tuple(r['images']) for r in seq}
        grades = []
        for r in seq:
            y = r['labels']
            v = r['prediction']
            check(list(y)==['left','right','full'] and v==eye.inward(r['native'],r['channels'])
                  and len(r['state'])==64 and not v['authority'],'changed sign')
            grades.append(all(k=='would_pull' for k in y.values()))
        counts = {}
        for m in eye.METHODS:
            flags = [r['prediction']['votes'][m] for r in seq]
            hit = sum(x and y for x,y in zip(flags,grades,strict=True))
            counts[m] = dict(hit=hit,false=sum(flags)-hit,
                overstretch=sum(x and 'overstretch_veto' in r['labels'].values()
                                for x,r in zip(flags,seq,strict=True)))
        table[group] = dict(images=len(seq),distinct=len(ids),new=len(ids-seen),
            paired=sum(len(x['images'])==5 for x in seq),states=len({r['state'] for r in seq}),
            inward=sum(grades),counts=counts)
        seen.update(ids)
    check([v['images'] for v in list(table.values())[:4]]==[218,8,8,15],'missing control')
    same = sum(v['identical'] for v in prefixes.values())
    changed = table['v3_changed']
    advance = bool(same==4 and changed['new']==changed['images'] and changed['counts']['reserve']['hit']>0
                   and all(v['counts']['reserve']['false']==0 for v in table.values()))
    return dict(results=table,prefixes=prefixes,matched=same,further_validation=advance,
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    raw = read(OUT/'predictions.json')
    p = HOME/V3/'audit'
    s = read(p/'summary.json')
    def validate():
        check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
              and verify()==s['lock']==raw['witness']
              and sha(p/'summary.json')==sha(live.REPORT/'summary.json')
              and s['scores']==sha(p/'scores.json')==sha(live.REPORT/'scores.json')
              and not (OUT/'scores.json').exists(),'different evidence')
    validate()
    rows,prefixes = physical(raw['records'])
    result = summarize(rows,prefixes)
    validate()
    emit(OUT/'scores.json',dict(witness=raw['witness'],records=rows))
    emit(OUT/'summary.json',dict(result,verification=sha(p/'summary.json'),lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    operations = {'--register':register,'--predict':predict,'--score':score}
    check(len(sys.argv)==3 and sys.argv[1] in operations,'expected seal')
    operations[sys.argv[1]](sys.argv[2])
