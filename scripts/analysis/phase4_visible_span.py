"""Audit the information lost when substituting visible material for the covered right edge.

All projection and ideal correspondence calculations are evaluator-only. No observation,
motion, calibration or controller process imports this module.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_bilateral_warning_audit as history
from phase4_bilateral_warning_audit import HOME,DATA,ROOT,read,sha,emit,check,lock,SLOTS,material
import phase4_slit_entrance as lens
from phase4_transverse_observer import action

ID = 'phase4_visible_span_v1'
OUT = DATA/ID
OLD = history.ID
NEW = 'phase4_reacquire_v1'
PIN = 'fe01c62a3eab5129d188a2645c1d25a71d9477d8d2aa61a9aae39141b677c005'
OLDER = '82316dc713f81a2199793b7eede724ac051fd9f2d5e27182fb3e268e8836118d'
TICKS = (483,484,499,500,515,516)
COLS = (1,*range(14,23))
UNKNOWN = 'unknown'
NORMAL = 'in_band'


def evidence():
    old = read(HOME/OLD/'scores.json')['records']
    new = read(HOME/NEW/'audit/scores.json')
    queue = []
    offsets = {}
    for x in old:
        group,n = x['group'],x['slot']
        k = offsets.get((group,n),0)
        offsets[group,n] = k+1
        a = x['sample']
        queue.append(dict(group=group,slot=n,index=k,tick=x['tick'],images=a['images'],local=a['local']))
    for n in SLOTS:
        pairs = new[n]['observation']['observed']
        for i,(t,shot) in enumerate(zip(TICKS,(s for pair in pairs for s in pair['shots']),strict=True)):
            h = shot['hold']
            check(shot['record']['steps']==t and shot['record']['digest']==h['images'][1],'mispaired exposure')
            label = h['action'] if h['action'] in (NORMAL,'would_pull','overstretch_veto') else UNKNOWN
            check((label==NORMAL)==h['normal'],'ambiguous local decision')
            queue.append(dict(group=NEW,slot=n,index=i+2,tick=t,images=h['images'],local=label))
    check(len(old)==218 and len(queue)==242 and len(offsets)==48 and list(new)==list(SLOTS),'incomplete series')
    return queue


def plan(pin):
    check(pin==PIN,'expected original recovery report')
    for folder,key in ((OLD,OLDER),(NEW+'/audit',pin)):
        p = HOME/folder
        summary = read(p/'summary.json')
        check(sha(p/'summary.json')==key==sha(DATA/folder/'summary.json')
              and summary['scores']==sha(p/'scores.json') and summary['lock']==sha(p/'lock.json')
              and read(p/'lock.json')['start']==sha(p/'start.json'),'unverified decision history')
    groups = {}
    for g in (*history.prior.PINS,*history.EXTRA,NEW):
        p = HOME/g
        if g==NEW:
            h = read(p/'audit/start.json')['physical']
        else:
            tag = 'field' if g in history.EXTRA else history.prior.PINS[g][0]
            h = read(p/tag/'summary.json')['physical']
        check(sha(p/'lock.json')==h==sha(DATA/g/'lock.json') and
              sha(p/'registration.json')==read(p/'lock.json')['registration.json'],'unverified station')
        groups[g] = h
    paths = [Path(__file__),*(Path(m.__file__) for m in (lens,history,history.prior,material)),
             ROOT/'scripts/vision/phase4_plain_read.py',ROOT/'scripts/vision/phase4_transverse_observer.py']
    return dict(id=ID,history=OLDER,recovery=pin,groups=groups,columns=list(COLS),rows=list(range(4,8)),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Retrospective evaluator after a four-track endpoint screen. Freeze existing '
                'local decisions without fitting. Evaluate 218 historical and all 24 parked recovered '
                'observations separately. Reference is the loaded frame at 144. Project identical '
                'material indices in both images. Count plausible face patches, not identified '
                'landmarks. Compare perfect four-row chords at each column and at the farthest '
                'jointly visible column with at least three rows. Compare constant strain scaling, '
                'linear continuation from column 14 and agreement, using only common rows for '
                'the visible comparison. No learned gain or decision permission. Target is loaded '
                'full width only. Count repeated states and false quiets separately.')


def predict(pin):
    cfg = plan(pin)
    records = evidence()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(records=records))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def visible(image,points):
    """Four-bit row mask at each station. Off-image and unsupported rays stay missing."""
    rgb,z = image
    check(points.shape==(4,len(COLS),3) and np.isfinite(points).all() and (points[:,:,2]>0.).all()
          and z.shape==lens.SHAPE and rgb.shape==(*z.shape,3),'invalid projection')
    uv = np.rint(lens.C-lens.F*points[:,:,:2]/points[:,:,2:]).astype(int)
    x,y = uv.transpose(2,0,1)
    h,w = z.shape
    inside = (x>0)&(x<w-1)&(y>0)&(y<h-1)
    dy,dx = np.mgrid[-1:2,-1:2].reshape(2,9)
    patch = (np.clip(y,1,h-2)[:,:,None]+dy,np.clip(x,1,w-2)[:,:,None]+dx)
    colors = rgb[patch]
    skin = lens.face(colors.reshape(-1,9,3)).reshape(*x.shape,9)
    depth = z[patch].astype(float)
    near = (np.abs(depth-points[:,:,2:])<=.003)&np.isfinite(depth)&(depth>0.)
    supported = inside&((skin&near).sum(axis=2)>=5)
    return ([1,2,4,8]@supported).tolist()


def widths(a):
    q = a[material.WINDOW][:,COLS]
    check(q.shape==(4,len(COLS),3) and np.isfinite(q).all(),'invalid sheet')
    return 1000.*np.linalg.norm(q[:,1:]-q[:,:1],axis=2)


def estimate(x):
    if len(x)<3:
        return dict(mm=None,label=UNKNOWN)
    v = float(np.median(x))
    mad = float(np.median(np.abs(x-v)))
    return dict(mm=v,label=action(v) if mad<=.15 else UNKNOWN)


def interpret(delta,masks):
    """Both endpoints in both images, same rows throughout a comparison."""
    d = np.asarray(delta,float)
    check(d.shape==(4,9) and np.isfinite(d).all() and len(masks)==len(COLS)
          and all(type(x) is int and 0<=x<16 for x in masks),'invalid stations')
    out = {'ideal_'+str(c):estimate(d[:,j]) for j,c in enumerate(COLS[1:])}
    rows = np.array([1,2,4,8])[:,None]
    ok = (rows&np.array(masks))!=0
    ok &= ok[:,0:1].copy()
    indices = np.flatnonzero(ok[:,1:].sum(axis=0)>=3)
    last = int(indices[-1]) if len(indices) else None
    raw = scaled = linear = np.array([])
    column = None
    if last is not None:
        column = COLS[1+last]
        common = ok[:,1+last]
        raw = d[common,last]
        scaled = raw*(22-1)/(column-1)
        if last>0:
            both = common&ok[:,1]
            linear = d[both,last]+(d[both,last]-d[both,0])*(22-column)/(column-14)
    out.update(visible=estimate(raw),uniform=estimate(scaled),linear=estimate(linear))
    votes = {out[k]['label'] for k in ('visible','uniform','linear')}
    out['agreement'] = dict(mm=None,label=votes.pop() if len(votes)==1 else UNKNOWN)
    return column,out


def evaluate(seq,files,station):
    group,n = seq[0]['group'],seq[0]['slot']
    folder = DATA/group/n
    R,t = (np.asarray(station[k]) for k in ('cam_R','cam_t'))
    check(np.allclose(R.T@R,np.eye(3),atol=1.e-7) and t.shape==(3,),'invalid calibration')
    path = folder/'support.npz'
    check(sha(path)==files[n+'/support.npz'] and sha(folder/'run.json')==files[n+'/run.json'],'broken trace')
    with np.load(path,allow_pickle=False) as f:
        x = f['nodes']
    run = read(folder/'run.json')
    check(sha(path)==files[n+'/support.npz'] and x.shape[1:]==(14,24,3)
          and run['observations']['arrival']['steps']==144,'bad support')
    def mask(key,step,digest):
        img,h = history.prior.frame(folder,files,key)
        check(h==digest,'wrong exposure')
        return visible(img,(x[step-1,4:8][:,COLS]-t)@R)
    a,b = x[143],x[352]
    baseline = mask('arrival',144,seq[0]['images'][0])
    result = []
    for item in seq:
        k,step = 'recovery_'+str(item['index']),item['tick']
        check(353<step<=len(x) and run[k]['steps']==step and run[k]['digest']==item['images'][1]
              and item['images'][0]==seq[0]['images'][0],'different recovery time')
        now = mask(k,step,item['images'][1])
        cur = x[step-1]
        delta = widths(a)-widths(cur)
        geom = sha256(np.stack((a,b,cur)).tobytes()).hexdigest()
        joint = [p&q for p,q in zip(baseline,now,strict=True)]
        column,methods = interpret(delta,joint)
        for c,key in ((14,'left'),(22,'full')):
            s = material.spans(a,cur)[key]
            v = methods['ideal_'+str(c)]
            check(abs(s['mm']-v['mm'])<1.e-10 and s['action']==v['label'],'changed span score')
        result.append(dict(item,geometry=geom,loaded=baseline,current=now,last=column,delta=delta.tolist()))
    return result


def report(rows):
    counts = {str(c):0 for c in (*COLS[1:],None)}
    support = {str(c):0 for c in COLS}
    stats = {}
    wrong = {}
    for r in rows:
        common = [a&b for a,b in zip(r['loaded'],r['current'],strict=True)]
        check(all(0<=a<16 for a in r['loaded']+r['current']),'invalid mask')
        last,values = interpret(r['delta'],common)
        check(r['last']==last,'inconsistent visibility')
        counts[str(last)] += 1
        for c,m in zip(COLS,common,strict=True):
            support[str(c)] += m.bit_count()
        target = values['ideal_22']['label']
        check(target!=UNKNOWN,'ambiguous target')
        values['local'] = dict(label=r['local'])
        for k,v in values.items():
            a = stats.setdefault(k,dict(correct=0,unknown=0,wrong=0,false_normal=0,missed_inward=0,missed_outward=0))
            label = v['label']
            if label==UNKNOWN:
                a['unknown'] += 1
            elif label==target:
                a['correct'] += 1
            else:
                a['wrong'] += 1
                if label==NORMAL:
                    wrong.setdefault(k,set()).add(r['geometry'])
                    a['false_normal'] += 1
                    a['missed_inward' if target=='would_pull' else 'missed_outward'] += 1
    for k,v in stats.items():
        v['distinct_false_normal'] = len(wrong.get(k,()))
    return dict(observations=len(rows),states=len({r['geometry'] for r in rows}),
                last=counts,paired_patches=support,methods=stats)


def summarize(rows):
    old = [x for x in rows if x['group']!=NEW]
    new = [x for x in rows if x['group']==NEW]
    check(len(old)==218 and len(new)==24 and all([r['tick'] for r in new if r['slot']==n]==list(TICKS)
          for n in SLOTS),'missing observations')
    return dict(history=report(old),recovered=report(new),authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(PIN)
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    records = read(OUT/'predictions.json')['records']
    check(records==evidence(),'changed decisions')
    rows = []
    for group in cfg['groups']:
        files = read(HOME/group/'lock.json')
        station = read(HOME/group/'registration.json')['station']
        for n in SLOTS:
            rows.extend(evaluate([r for r in records if r['group']==group and r['slot']==n],files,station))
        print(group,len(rows),flush=True)
    check(records==[{k:r[k] for k in records[0]} for r in rows],'wrong exposure order')
    for r,original in zip(rows[:218],read(HOME/OLD/'scores.json')['records'],strict=True):
        check(r['geometry']==original['geometry'],'changed historical state')
    report_data = summarize(rows)
    check(cfg==plan(PIN) and read(OUT/'lock.json')==lock(OUT),'changed audit inputs')
    emit(OUT/'scores.json',dict(records=rows))
    emit(OUT/'summary.json',dict(report_data,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected report or decision seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
