"""Seal independent natural opening, tissue and optical jaw measurements before material scoring."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import phase4_row_agreement as prior
from phase4_row_agreement import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,base,physical
from phase4_recovery_reentry import photo,images,response
import phase4_flow_depth as pauses
import phase4_aperture_motion as eye

ID = 'phase4_aperture_motion_v1'
OUT = DATA/ID
PIN = '296ac77c790ae398bd2c7f9da1ca1441be2cb8913424f3eb8108149ca2eca9c2'
GROUPS = dict(prior.GROUPS,**{k:['recovery',v] for k,v in {**images.PINS,**pauses.PINS}.items()})
KEYS = [g+'/'+s for g in GROUPS for s in SLOTS]
PARK = 'second_park'
KINDS = ('recovery','third','terminal','occlusion')
METHODS = ('corner','right_lip','corner_lip','jaw_lip','linear','symmetric')
ROWS = [4,5,6,7]


def plan():
    p = HOME/prior.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==prior.plan()
          and s==dict(prior.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and not s['eligible'],'changed optical comparison')
    for k,(section,pin) in GROUPS.items():
        p = HOME/k
        q = p/section
        result = read(q/'summary.json')
        check(sha(q/'summary.json')==pin and result['physical']==sha(p/'lock.json')
              and result['scores']==sha(q/'scores.json') and result['lock']==sha(q/'lock.json')
              and read(p/'lock.json')['registration.json']==sha(p/'registration.json'),'unverified input')
    files = [Path(__file__),ROOT/'scripts/vision/phase4_transverse_observer.py',
        ROOT/'scripts/vision/phase4_plain_read.py',ROOT/'scripts/vision/phase4_open_visible_entry.py',
        ROOT/'scripts/analysis/phase4_recovery_reentry.py']
    files.extend(Path(m.__file__) for m in (prior,pauses,base,physical,images,images.optical,response,eye))
    return dict(id=ID,parent=PIN,groups=GROUPS,slots=list(SLOTS),methods=list(METHODS),levels=list(eye.LEVELS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Exploratory, after looking at V16 slot 0. No new physical histories. Include all registered '
          'slots, use paired reruns in place of duplicated V1 and V3 prefixes. Bind loaded image axes and '
          'second parked support. At each later stationary recovery, third or fourth return and every '
          'closed placement, sample four fixed optical levels in the native WORK image. Require both '
          'banks, real deeper background, no tool crossing, three unique measured levels and MAD <=0.15 '
          'mm. Measure the free corner and jaw separately. Compare the right lip, corner, relative '
          'motion and two affine approximations. The last two transfer the right lip increment from '
          'column 12 toward 14 over the 12 to 22 span with either a fixed or mirrored outer end. '
          'Neither observes the hidden end. Preserve the measured loaded-to-park change. Compare '
          'changes from park and absolute classifications against the original three or four rows, '
          'outer support against all four rows. Report the two post-cut stages separately and include '
          'rejected frames, control measurements without incision or depth, and every loss. No authority '
          'or extrapolation through a missing opening. Require all true relaxations and active in-band '
          'returns identified, no false normal or false pull and no accepted empty controls for a '
          'candidate screen. Keep terminal and placement separate. A result cannot replace the HD '
          'veto, the paired confirmations, the explicit slip guards or independent negative trials.')


def schedule(d):
    if PARK not in d:
        return {}
    check(d[PARK]['steps']==353 and d[PARK]['consumed'],'invalid anchor')
    rows = {}
    for t in list(d.get('waypoints',[]))+d.get('recovery',{}).get('observed',[]):
        f = d[t]
        a = f['before']
        check(a==f['after'] and a['closed'] and a['parked'] and a['closures']==2
              and f.get('steps',a['tick'])==a['tick'] and t not in rows,'unpaired recovery')
        rows[t] = ('recovery',a['tick'])
    for n in (2,3):
        for j in (2,3,6,7):
            t = prior.chain.tags(n)[j]
            if t in d:
                f = d[t]
                check(f['jaws']==[0.,0.],'open instrument')
                rows[t] = ('occlusion' if j<4 else 'third' if n==2 else 'terminal',f['steps'])
    ticks = [353]+[i for _,i in rows.values()]
    check(all(b>a for a,b in zip(ticks,ticks[1:])),'duplicate or reversed exposure')
    return rows


def proxies(delta,jaw):
    c,r = delta['corner_mm'],delta['right_mm']
    values = dict.fromkeys(METHODS)
    values['corner'] = c
    if r is None:
        return values
    values['right_lip'] = -r
    if c is not None:
        values['corner_lip'] = c-r
    if jaw is not None:
        values.update(jaw_lip=jaw-r,linear=jaw-.8*r,symmetric=1.2*jaw-.8*r)
    return values


def observe(key):
    p,files,d = base.history(key)
    order = schedule(d)
    if PARK not in d:
        return None
    arr = d['observations']['arrival']
    loaded = arr['call']['result']
    check(loaded['digest']==arr['digest'] and loaded['bound'] and loaded['observed'],'wrong optical frame')
    k = images.K
    xyz = np.asarray(d['hold']['arrival']['reply']['facts']['xyz'],float)[:,0]
    check((xyz[:,2]>0.).sum()>=3,'uncertain left hand region')
    centre = np.median(images.optical.rays(xyz[xyz[:,2]>0.],k),axis=0)
    axes = [np.asarray(loaded[t],float) for t in ('front_m','u','v')]
    m = d['hold'][PARK]['reply']['current']['measurement']
    check(m['action']=='in_band' and m['pair']==[1,14] and len(m['rows'])>=3
          and d['hold'][PARK]['timing']['functional'],'unverified parked reference')
    def image(tag):
        row = arr if tag=='arrival' else d[tag]
        check(row['shutter']['stamp']==row['stamp'],'changed shutter')
        return photo(p,files,tag,row['digest'])[:2]
    def measure(inputs):
        return eye.observe(inputs,*axes,k,centre)
    initial = image(PARK)
    ref = measure(initial)
    absent = measure((initial[0],np.zeros_like(initial[1])))
    check(not any(absent['sections']) and absent['corner'] is None,'empty depth accepted')
    untouched = measure(image('arrival'))
    seen = {arr['digest'],d[PARK]['digest']}
    results = {}
    for t,(kind,tick) in order.items():
        digest = d[t]['digest']
        check(digest not in seen,'repeated exposure')
        seen.add(digest)
        now = image(t)
        shot = measure(now)
        diff = eye.difference(ref,shot,axes[1],k)
        track = images.optical.track(initial,now,centre,'jaw',images.SCALE)
        jaw = None
        if track and track['valid'] and ref['corner']:
            jaw = float(-1000.*ref['corner']['z']*(np.asarray(track['forward']['uv'])/k[:2])@axes[1][:2])
        results[t] = dict(kind=kind,tick=tick,digest=digest,shot=shot,delta=diff,track=track,
                          jaw_mm=jaw,estimates=proxies(diff,jaw))
    return dict(loaded=arr['digest'],park=d[PARK]['digest'],control=untouched,reference=ref,
                support=m,observations=results)


def predict():
    spec = plan()
    check(not OUT.exists(),'already registered')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    results = {}
    for key in KEYS:
        results[key] = observe(key)
        print(key,0 if not results[key] else len(results[key]['observations']),flush=True)
    check(plan()==spec,'changed registration')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def width(a,b,rows,i,j):
    def dist(v):
        return 1000.*np.linalg.norm(v[rows,i]-v[rows,j],axis=1)
    diff = dist(a)-dist(b)
    mm = float(np.median(diff))
    mad = float(np.median(abs(diff-mm)))
    return dict(mm=mm,mad=mad,action=physical.action(mm,mad))


def grade_one(key,raw):
    p,files,d = base.history(key)
    order = schedule(d)
    check((raw is None)==(PARK not in d),'missing trajectory')
    if raw is None:
        return None
    check(raw['loaded']==d['observations']['arrival']['digest'] and raw['park']==d[PARK]['digest']
          and list(order)==list(raw['observations']) and raw['support']==d['hold'][PARK]['reply']['current']['measurement']
          and all(sha(p/t)==files[p.name+'/'+t] for t in ('support.npz','result.json')),'changed measurements')
    with np.load(p/'support.npz',allow_pickle=False) as data:
        nodes = data['nodes']
    monitor = read(p/'result.json')['monitor']
    check(nodes.shape==(len(monitor),14,24,3) and np.isfinite(nodes).all(),'bad step sequence')
    m = raw['support']
    rows = m['rows']
    a,b = nodes[143],nodes[352]
    grade = physical.grade(m,a,b)
    check(grade and grade['width_deficit_mm']==width(a,b,rows,1,14)['mm'],'changed reference rows')
    results = {}
    for t,(kind,tick) in order.items():
        r = raw['observations'][t]
        c = nodes[tick-1]
        check((r['kind'],r['tick'])==(kind,tick) and r['digest']==d[t]['digest']
              and monitor[tick-1]['time_s']==d[t]['stamp'] and r['estimates']==proxies(r['delta'],r['jaw_mm']),
              'wrong optical or mechanical time')
        actual = width(a,c,rows,1,14)
        change = width(b,c,rows,1,14)
        gap = width(b,c,rows,11,12)
        support = response.spans(a,c)
        estimates = {}
        for method,value in r['estimates'].items():
            if value is not None:
                mm = float(m['e_out_mm']+value)
                estimates[method] = dict(mm=mm,action=physical.action(mm,m['MAD_out_mm']),change_error_mm=value-change['mm'])
        results[t] = dict(kind=kind,tick=tick,actual=actual,change=change,outer=support['outer'],
            right=support['right'],gap_change_mm=-gap['mm'],delta=r['delta'],jaw_mm=r['jaw_mm'],
            visible=sum(v is not None for v in r['shot']['sections']),estimates=estimates)
    return dict(rows=rows,reference=grade,untouched=sum(v is not None for v in raw['control']['sections']),
                parked=sum(v is not None for v in raw['reference']['sections']),observations=results)


def assess(frames,method):
    samples = [(v,v['estimates'][method]) for v in frames if method in v['estimates']]
    def mean(values):
        return float(np.mean(np.abs(values))) if values else None
    wrong = [b['action'] for a,b in samples if a['actual']['action']!=b['action']]
    return dict(measured=len(samples),correct=len(samples)-len(wrong),false_normal=wrong.count('in_band'),
                false_pull=wrong.count('would_pull'),false_veto=wrong.count('overstretch_veto'),
                mae_mm=mean([b['mm']-a['actual']['mm'] for a,b in samples]),
                change_mae_mm=mean([b['change_error_mm'] for a,b in samples]))


def section(frames):
    observed = [v for v in frames if v['delta']['opening_mm'] is not None]
    def median(fn,values):
        return float(np.median([fn(v) for v in values])) if values else None
    return dict(total=len(frames),measured=len(observed),actual=dict(Counter(v['actual']['action'] for v in frames)),
        outer=dict(Counter(v['outer']['action'] for v in frames)),
        opening_mm=median(lambda v:v['delta']['opening_mm'],observed),
        material_mm=median(lambda v:v['gap_change_mm'],observed),
        gap_abs_error_mm=median(lambda v:abs(v['delta']['opening_mm']-v['gap_change_mm']),observed),
        support_mm=median(lambda v:v['outer']['mm'],frames),local_mm=median(lambda v:v['actual']['mm'],frames),
        methods={k:assess(frames,k) for k in METHODS})


def summarize(rows):
    check(list(rows)==KEYS,'wrong cohort')
    valid = [r for r in rows.values() if r]
    frames = [v for r in valid for v in r['observations'].values()]
    check(all(v['kind'] in KINDS and 0<=v['visible']<=4 and
              (v['delta']['opening_mm'] is None or (len(v['delta']['levels'])>=3 and v['visible']>=3
               and max(v['delta']['scatter_mm'])<=.15)) and all(k in METHODS for k in v['estimates'])
              for v in frames),'unsupported aperture')
    data = {k:section([v for v in frames if v['kind']==k]) for k in KINDS}
    active = [v for v in frames if v['kind'] in ('third','recovery')]
    controls = sum(v['untouched']>=3 for v in valid)
    eligible = [k for k in METHODS if active and not controls and
                all(k in v['estimates'] and v['estimates'][k]['action']==v['actual']['action'] for v in active)]
    return dict(histories=len(rows),references=len(valid),intact_false=controls,
        missing_reference=sum(v['parked']<3 for v in valid),depth_controls=len(valid),
        frames=len(frames),sections=data,eligible=eligible,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed or scored')
    records = read(OUT/'predictions.json')
    check(list(records)==KEYS,'omitted data')
    rows = {k:grade_one(k,v) for k,v in records.items()}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:v for k,v in result.items() if k!='sections'},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
