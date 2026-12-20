"""How many native terminal rays could distinguish a remaining face at fixed node positions?"""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_return_foreground as prev
from phase4_return_foreground import ROOT,DATA,HOME,exp,read,sha,emit,check,lock,sheet,SEAM
import phase4_narrow_window as narrow

ID = 'phase4_seam_visibility_v1'
OUT = DATA/ID
PIN = '1a23ad1135614b6be653b607134a10b226584f3ae2266ce9eadff7d6335dd287'
FOCAL = dict(wide=prev.WINDOW.FOCAL,narrow=narrow.FOCAL)


def plan():
    p = HOME/prev.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(prev.OUT/'summary.json') and
          sha(p/'scores.json')==s['scores']==sha(prev.OUT/'scores.json') and
          sha(p/'lock.json')==s['lock'] and read(p/'start.json')==prev.plan(),'different comparison')
    paths = [Path(__file__),Path(narrow.__file__),ROOT/'src/tissue/tissue.lua',Path(exp.sensor.packet.__file__)]
    return dict(id=ID,parent=PIN,keys=list(s['live']),focal=FOCAL,
                inputs={**read(p/'start.json')['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
                design='Descriptive, post hoc observability analysis. Bind each complete depth image to a '
                'fixed classification before projecting any surface. No selection of a camera or ray by '
                'the controller. Compare observed depth against two frozen shapes with the same particle '
                'positions and only the last face diagonal changed, retaining the physical contact '
                'thicknesses. Report visibility changes and depth differences strictly above 2 mm. '
                'Count exclusive support within 1.5 mm or a valid distant return beyond 170 mm when '
                'the sheet is absent. Report missing, ambiguous and contradictory rays. Pixels are '
                'correlated. Do not score controller accuracy, infer load or claim a dynamic simulation.')


def image(key,files,role):
    name,n,tag = key.split('/')
    p = DATA/name/n
    check(sha(p/'run.json')==files[n+'/run.json'] and tag=='fifth','changed terminal image')
    row = read(p/'run.json')[tag]
    f = row['frames'][role]
    frame = f['shutter']['during']
    with patch.object(exp.sensor,'OUT',DATA/name),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        _,z,valid = exp.sensor.load(p,'park',4,role,row['frames'],files)
    h,w = z.shape
    check(f['shutter']['stamp']==row['stamp'] and (h,w)==(frame['height'],frame['width'])
          and abs(.5*w/np.tan(.5*frame['angle'])-FOCAL[role])<1.e-7 and
          np.array_equal(valid,z>0.),'different optical calibration')
    return f['digest'],z


def describe(digest,z):
    labels = np.where(z<=0.,0,np.where(z>.170,2,1)).astype('u1')
    return dict(digest=digest,depth=sha256(z.tobytes()).hexdigest(),shape=list(z.shape),
                codes=sha256(labels.tobytes()).hexdigest(),counts=np.bincount(labels.ravel(),minlength=3).tolist())


def predict():
    cfg = plan()
    rows = {k:{role:describe(*image(k,read(DATA/k.split('/')[0]/'lock.json'),role)) for role in FOCAL}
            for k in cfg['keys']}
    check(cfg==plan(),'changed input')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def mesh(key,files):
    name,n,_ = key.split('/')
    p = DATA/name/n
    def source(f):
        check(sha(p/f)==files[n+'/'+f],'changed material data')
        return p/f
    a,d = [read(source(k+'.json')) for k in ('result','run')]
    final = np.asarray(read(source('final.json'))).reshape(-1,3)
    lost = final[final[:,2]==0,:2].tolist()
    view = d['fifth']
    t = d['fourth_park']['steps']-1
    check(lost in (SEAM[:17],SEAM) and view['stamp']==a['monitor'][t]['time_s'] and
          view['cam_R']==view['wide']['R'] and view['cam_t']==view['wide']['t'],'unbound pose')
    with np.load(source('support.npz'),allow_pickle=False) as f:
        points = sheet.vertices(f['nodes'][t],[f['u'],f['v']],a['effective_grip']['layer_m'],
                                a['monitor'][t]['contacts'],f['tcp'][t])
    return len(lost),(points-view['cam_t'])@view['cam_R']


def alternatives(camera,shape,focal):
    # The only triangle lost when severing 203--228 is in the cell with corners 203,204,227,228.
    mid = .5*(np.array(shape[::-1])-1.)
    uv = mid-focal*camera[:,:2]/camera[:,2,None]
    ids = np.array([203,204,227,228])
    block = uv[np.r_[ids,ids+sheet.N]]
    lo = np.floor(block.min(0)).astype(int)-1
    hi = np.ceil(block.max(0)).astype(int)+1
    check(np.all(lo>0) and np.all(hi<2*mid),'off-centre seam')
    u,v = np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
    xy = np.column_stack((u.ravel(),v.ravel()))
    rays = 255.5+(xy-mid)*(sheet.window.FOCAL/focal)
    depth = []
    for size in (17,18):
        faces,_ = sheet.topology(SEAM[:size])
        tri = uv[faces]
        usable = ((tri.min(1)<=hi)&(tri.max(1)>=lo)).all(1)
        values = sheet.cast(camera,faces[usable],rays)
        depth.append(np.array([mm or 0. for kind,mm in values]))
    return xy,*depth


def evidence(z,a,b):
    check(a.shape==b.shape==z.shape and np.isfinite([z,a,b]).all() and np.min([a,b,z])>=0.,'invalid depth')
    visible = (a>0.)!=(b>0.)
    contrast = visible | (abs(a-b)>2.)
    def agrees(mm):
        return (z>0.) & np.where(mm>0.,abs(z-mm)<=1.5,z>170.)
    left,right = agrees(a),agrees(b)
    labels = np.select((z==0.,left & ~right,right & ~left,left & right),
                       ('missing','remaining','severed','both'),default='neither')
    return contrast,labels,visible


def stats(rows):
    check(len({(x,y) for x,y,*_ in rows})==len(rows),'duplicate ray')
    a,b,z = [np.array(v) for v in zip(*(r[2:5] for r in rows),strict=True)]
    active,label,visible = evidence(z,a,b)
    check(active.all() and label.tolist()==[r[5] for r in rows],'changed depth support')
    return dict(total=len(rows),visible=int(visible.sum()),
                **{k:int((label==k).sum()) for k in ('remaining','severed','both','missing','neither')})


def compare(camera,z,focal):
    xy,a,b = alternatives(camera,z.shape,focal)
    x,y = xy.T
    seen = 1000.*z[y,x].astype(float)
    active,label,_ = evidence(seen,a,b)
    rows = [[int(x[i]),int(y[i]),a[i],b[i],seen[i],str(label[i])] for i in np.flatnonzero(active)]
    check(rows,'no visible contrast')
    return dict(rays=rows,counts=stats(rows))


def summarize(rows,cfg):
    ref = read(HOME/prev.ID/'summary.json')['live']
    check(list(rows)==cfg['keys']==list(ref),'missing terminal shutter')
    totals = {}
    for key,r in rows.items():
        check(r['lost']==ref[key]['lost'] and tuple(r['views'])==tuple(FOCAL) and
              len(r['views']['wide']['rays'])==ref[key]['contrast'][0],'different surface comparison')
        for role,view in r['views'].items():
            s = view['counts']
            check(s==stats(view['rays']) and s['total']==sum(s[k] for k in
                  ('remaining','severed','both','missing','neither')),'incomplete ray census')
            label = role+str(r['lost'])
            summary = totals.setdefault(label,dict(shots=0,**dict.fromkeys(s,0)))
            summary['shots'] += 1
            for k,v in s.items():
                summary[k] += v
    return dict(totals=totals,shutters=2*len(rows),authority=False,qualification=False,new_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and
          read(OUT/'lock.json')==lock(OUT) and not (OUT/'scores.json').exists(),'unsealed images')
    pred = read(OUT/'predictions.json')
    rows = {}
    for key,items in pred.items():
        files = read(DATA/key.split('/')[0]/'lock.json')
        lost,camera = mesh(key,files)
        views = {}
        for role,focal in FOCAL.items():
            digest,z = image(key,files,role)
            check(describe(digest,z)==items[role],'changed pixels')
            views[role] = compare(camera,z,focal)
        rows[key] = dict(lost=lost,views=views)
        print('replayed',key,flush=True)
    report = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
