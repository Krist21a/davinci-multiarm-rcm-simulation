"""All recorded optical configurations in the four completed V16 runs, without new motions."""
from pathlib import Path
import sys

import numpy as np

import phase4_arm_visibility as prior
from phase4_arm_visibility import (ROOT,HOME,DATA,SLOTS,ARMS,FILES,FIELDS,PARENT,read,sha,emit,check,lock,
    sealed,optical,patch,possible,count,GAP)

ID = 'phase4_grip_sightlines_v1'
OUT = DATA/ID
PIN = 'bb40f6cebbe3d2f8fc6a071565168de3c6e769936532b3dcb5cfdea0610aba19'
SWEEPS = dict(pair='arrival',second='park',third='second_park',fourth='third_park',fifth='fourth_park')
WORK = ('reference','stage','arrival','confirm','near','verify','adjusted','settled','open','advanced',
        'post','park','next_near','next_confirm','staged','staged_confirm','second_open',
        'second_arrival','second_post','second_park','resume_a','resume_b')+tuple(
            name+'_'+tag for name in ('third','fourth') for tag in
            ('near','confirm','stage','settled','open','arrival','post','park'))
KINDS = ('open','closed','wide','narrow','field')
N = len(WORK)+len(FIELDS)+2*len(SWEEPS)


def names(slot):
    prefix = slot+'/'
    items = [k[len(prefix):] for k in read(HOME/PARENT/'lock.json') if k.startswith(prefix)
             and k.endswith('.npz') and not k.startswith(prefix+'psm') and Path(k).stem not in ('support','setup')]
    check(len(items)==N==53 and set(items)=={k+'.npz' for k in (*WORK,*FIELDS)}|
          {'sweep/'+base+'_'+kind+'.npz' for base in ['01_arrival',*(f'0{i}_park' for i in range(1,5))]
           for kind in ('wide','narrow')},'incomplete images')
    return items


def plan():
    p = HOME/prior.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==prior.plan()
          and s==dict(prior.summarize(read(p/'scores.json')),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and s['overall']['both']==0,'changed visibility evidence')
    files = [Path(__file__),Path(prior.__file__)]
    return dict(id=ID,parent=PIN,counts={s:len(names(s)) for s in SLOTS},
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Post hoc V16, extend the original 32 park images to all native WORK, resume, '
          'field and review images on those four completed histories. Lock full-frame face, metal '
          'and depth before projecting retained points and columns 1/22 with their own timestamp, '
          'lens and camera. Reproduce the original 32 exactly. Same 0.5 mm footprint search, 5 mm '
          'depth and 3/4 row rule. Report metal colour and median 3x3 depth deficit on the right. '
          'Estimate a flat-screen parallax scale only at blocked outer rows, from foreground depth '
          'to nearest valid return no more than 5 mm in front of the target. Compare actual camera '
          'centre displacements. No identification of the occluding body, no new camera pose, '
          'motion permission, slip or qualification. Never feed projected targets to vision.')


def image(slot,name):
    with np.load(sealed(slot,name),allow_pickle=False) as data:
        check(data.files==['rgb','depth','valid'],'extra channels')
        return optical(data['rgb'],data['depth'],data['valid'])


def predict():
    spec = plan()
    check(not OUT.exists(),'already registered')
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    results = {s:{k:image(s,k)[0] for k in names(s)} for s in SLOTS}
    check(plan()==spec,'changed registration')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def locate(d,name,shape,station):
    h,w = shape
    tag = Path(name).stem
    def work(key):
        return d['observations'][key] if key in d['observations'] else d[key]
    if name.startswith('sweep/'):
        views = [(d[k],work(v),kind) for k,v in SWEEPS.items() for kind,r in d[k]['frames'].items()
                 if 'sweep/'+r['file']==name]
        check(len(views)==1,'ambiguous review')
        frame,origin,kind = views[0]
        R,t = np.asarray(frame['cam_R']),np.asarray(frame['cam_t'])
        shutter = frame['frames'][kind]['shutter']
        stamp,tick = origin['stamp'],origin['steps']
        check(shutter['stamp']==frame['stamp']==stamp and shutter['sensor']==frame['sensor'],'stale review')
        lens = shutter['during']
    elif tag in FIELDS:
        tick,R,t,f = prior.camera(d,tag,shape)
        return tick,d[tag]['instant']['stamp'],R,t,f,'field'
    else:
        a = work(tag)
        stamp,tick = a['stamp'],a['steps']
        shutter = a['shutter']
        check(shutter['stamp']==stamp and shutter['sensor']==d['third']['sensor']
              and a['jaws'] in ([0.,0.],[.5,.5]),'invalid WORK')
        R,t = station
        if tag.startswith('resume_'):
            lens = shutter['before']
            check(lens==shutter['after'] and np.allclose(np.c_[R,t].ravel(),lens['matrix'],rtol=0.,atol=1.e-7),
                  'different return station')
        else:
            lens = shutter['during']
        kind = 'open' if a['jaws'][0]>0. else 'closed'
    check([lens['width'],lens['height']]==[w,h] and 0.<lens['angle']<np.pi and R.shape==(3,3)
          and t.shape==(3,) and np.isfinite(t).all() and np.allclose(R.T@R,np.eye(3),rtol=0.,atol=1.e-7)
          and np.linalg.det(R)>0.,'wrong camera')
    return tick,stamp,R,t,max(w,h)/(2.*np.tan(lens['angle']/2)),kind


def screen(label,z,p,f):
    """Scale estimate for a single frontoparallel sheet of occlusion, not a clearance bound."""
    xy = (np.array(z.shape[::-1])-1.)*.5-f*p[:2]/p[2]
    x,y = np.rint(xy).astype(int)
    if min(x,y,z.shape[1]-x-1,z.shape[0]-y-1)<1:
        return None
    roi = np.s_[y-1:y+2,x-1:x+2]
    valid = z[roi]>0.
    if valid.sum()<5:
        return None
    front = float(np.median(z[roi][valid]))
    gap = float(p[2]-front)
    metal = bool(np.count_nonzero(label[roi]==2)>=5)
    scale = None
    if gap>GAP:
        # Pixel offset per metre of lateral translation is f * (1/front - 1/target).
        # Expand a square until the nearest occupied distance is bounded on all sides.
        for radius in (16,32,64,128,256,512,1024,2048):
            i,j = max(y-radius,0),max(x-radius,0)
            vv,uu = np.nonzero(z[i:y+radius+1,j:x+radius+1]>=p[2]-GAP)
            if len(vv):
                pixels = float(np.hypot(uu+j-xy[0],vv+i-xy[1]).min())
                if pixels<=radius-.5 or radius>=max(z.shape):
                    scale = float(1000.*pixels/(f*(1./front-1./p[2])))
                    break
    return dict(gap_mm=1000.*gap,metal=metal,screen_mm=scale)


def assess(slot,pred):
    check(list(pred)==names(slot),'missing images')
    d = read(sealed(slot,'run.json'))
    report = read(sealed(slot,'result.json'))
    reference = read(HOME/prior.ID/'scores.json')[slot]
    cam = read(HOME/PARENT/'registration.json')['station']
    station = np.asarray(cam['cam_R']),np.asarray(cam['cam_t'])
    with np.load(sealed(slot,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    check(nodes.shape==(len(report['monitor']),14,24,3) and np.isfinite(nodes).all(),'wrong support')
    result = {}
    for name,record in pred.items():
        r,label,z = image(slot,name)
        check(r==record,'changed optical map')
        tick,stamp,R,t,f,kind = locate(d,name,record['shape'],station)
        mon = report['monitor'][tick-1]
        check(mon['time_s']==stamp and mon['step_before']==tick-1,'wrong support time')
        xyz = (nodes[tick-1]-t)@R
        row = dict(tick=tick)
        for i,arm in enumerate(ARMS):
            health = mon['health'][arm]
            ids = health['retained']
            check(health['state']=='stable' and len(set(ids))==len(ids)>0 and min(ids)>=0
                  and max(ids)<336,'invalid retained footprint')
            pts = dict(outer=xyz[4:8,(1,22)[i]],interior=xyz[4:8,(9,14)[i]],
                       footprint=xyz.reshape(-1,3)[ids])
            row[arm] = {key:count([patch(label,z,p,f,2 if key=='footprint' else 1) for p in group])
                        for key,group in pts.items()}
        for key,file in FILES.items():
            if file==name:
                check(row==reference[key],'unmatched original field')
        move = 1000.*(t-station[1])@station[0]
        row.update(kind=kind,centre_mm=move.tolist(),right=[screen(label,z,p,f) for p in xyz[4:8,22]])
        result[name] = row
    return result


def section(rows):
    result = prior.stats(rows)
    centres = np.array([v['centre_mm'] for v in rows])
    targets = [r for v in rows for r in v['right'] if r is not None]
    def quantiles(values):
        return np.percentile(values,[0,50,100]).tolist() if values else None
    result.update(rays=len(targets),foreground=sum(v['gap_mm']>GAP*1000. for v in targets),
        metal=sum(v['metal'] for v in targets),gap_mm=quantiles([v['gap_mm'] for v in targets]),
        screen_mm=quantiles([v['screen_mm'] for v in targets if v['screen_mm'] is not None]),
        lateral_mm=quantiles(np.linalg.norm(centres[:,:2],axis=1).tolist()))
    return result


def summarize(rows):
    check(list(rows)==SLOTS and all(list(v)==names(s) for s,v in rows.items()),'changed population')
    records = [v for g in rows.values() for v in g.values()]
    for r in records:
        check(r['kind'] in KINDS and len(r['right'])==4 and np.isfinite(r['centre_mm']).all()
              and all(sum(r[a][k].values())==4 for a in ARMS for k in ('outer','interior')),
              'missing projected rows')
    baseline = {s:{k:{a:rows[s][file][a] for a in ('tick',*ARMS)} for k,file in FILES.items()} for s in SLOTS}
    check(baseline==read(HOME/prior.ID/'scores.json'),'different park observations')
    return dict(overall=section(records),matched=len(SLOTS)*len(FILES),
        sections={k:section([r for r in records if r['kind']==k]) for k in KINDS},
        opportunities=[[s,t] for s,g in rows.items() for t,v in g.items() if all(possible(v[a]) for a in ARMS)],
        authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed or scored')
    records = read(OUT/'predictions.json')
    check(list(records)==SLOTS,'omitted trajectory')
    rows = {s:assess(s,v) for s,v in records.items()}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result['overall'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
