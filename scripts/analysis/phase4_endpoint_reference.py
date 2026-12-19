"""Post-lock analysis of point identity and accumulated width. No visual worker or actuator."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_endpoint_motion_audit as prior
from phase4_endpoint_motion_audit import (HOME,ROOT,DATA,P,SLOTS,TICKS,read,emit,check,sha,
    exp,live,depth,eye,landmarks,policy,width)
import phase4_arm_visibility as sight

ID = 'phase4_endpoint_reference_v1'
OUT = DATA/ID
BASE = HOME/prior.ID
PIN = 'cdfb2fc0897f464accf4db6089c6278365cd10a7a3b4e840a0dff27507e976a5'
ANCHORS = ('original','ideal')
CHANGES = ('baseline','native','nearest','nominal')


def plan():
    summary = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and summary['lock']==sha(BASE/'lock.json')
          and summary['scores']==sha(BASE/'scores.json') and read(BASE/'start.json')==prior.plan()
          and sha(BASE/'start.json')==read(BASE/'lock.json')['start']
          and summary['widths']['loaded']['native']['false_pull']==2,'different predicted motion')
    files = [Path(m.__file__) for m in (prior,eye,sight,sight.stock,sight.tool)]+[Path(__file__)]
    return dict(id=ID,parent=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        slots=list(SLOTS),anchors=list(ANCHORS),changes=list(CHANGES),post_hoc=True,
        design='Explanatory diagnostic after the optical lock. The first matched HD pair suggested '
               'an offset at the outer endpoint. At all five shutters in all four cases measure '
               'distance in pixels and mm from the visual point to the nominal material node. '
               'Check centre face and metal, the earlier 0.5 mm possible-visibility test and '
               'nearest node by 3D distance in camera coordinates. This proxy is not a surface '
               'correspondence. Do not choose using a later frame. Freeze nearest indices at 354 '
               'for the subsequent four observations. Compare an original or ideal loaded-to-354 '
               'width change plus each of original HD, the sealed dual endpoint motion, ideal '
               'nearest-node motion and ideal nominal-node motion. Use per-row additions, the '
               'original four nominal rows, 8 to 18 mm range, 3 row minimum, +/-0.12 mm and '
               '0.15 mm MAD. Report all 16 decisions separately for every combination including '
               'missing, false and missed pulls. No new control, qualification or actual recovery.')


def identity(points,grid,label,z):
    expected = grid[4:8][:,[1,14]]
    def rays(x):
        return eye.local.rays(x.reshape(-1,3),eye.K).reshape(4,2,2)
    where = rays(expected)
    delta = np.linalg.norm(where-rays(points),axis=2)
    spatial = 1000.*np.linalg.norm(expected-points,axis=2)
    separation = np.linalg.norm(points[:,:,None,None,:]-grid,axis=-1)
    nearest = np.stack(np.unravel_index(separation.reshape(4,2,-1).argmin(-1),grid.shape[:2]),axis=-1)
    records = []
    for i,j in np.ndindex((4,2)):
        x,y = np.rint(where[i,j]).astype(int)
        check(0<=x<z.shape[1] and 0<=y<z.shape[0],'nominal station outside image')
        status = sight.patch(label,z,expected[i,j],eye.K[0],1)
        records.append(dict(row=i+4,column=(1,14)[j],distance_px=float(delta[i,j]),
            distance_mm=float(spatial[i,j]),nearest=nearest[i,j].tolist(),
            nearest_mm=float(separation[i,j].min()*1000.),centre=int(label[y,x]),window=status))
    return nearest,records


def changes(start,now):
    return width(start)-width(now)


def assess(k,visual,files,station,old):
    folder = exp.OUT/k
    check(all(sha(folder/name)==files[k+'/'+name] for name in ('run.json','support.npz')),
          'different mechanical history')
    d = read(folder/'run.json')
    rotation,origin = depth.prior.previous.work.sensor.validate_camera(station)
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        nodes = raw['nodes']
    check(nodes.shape==(383,14,24,3) and np.isfinite(nodes).all(),'different grid')
    def grid(t):
        return (nodes[t-1]-origin)@rotation
    def nominal(t):
        return grid(t)[4:8][:,[1,14]]
    def proxy(t):
        return grid(t)[index[:,:,0],index[:,:,1]]
    observations = []
    loaded = landmarks(d[live.HD_KEYS[0]]['event']['reply'])
    first = landmarks(d[live.HD_KEYS[0]]['event']['reply']['current']['baseline'])
    origins = dict(original=changes(loaded,first),ideal=changes(nominal(144),nominal(354)))
    for i,(key,t) in enumerate(zip(live.HD_KEYS,TICKS,strict=True)):
        path = folder/(key+'.npz')
        check(sha(path)==files[k+'/'+path.name] and d[key]['digest']==visual['images'][i]
              and d[key]['steps']==t,'different exposure')
        with np.load(path,allow_pickle=False) as frame:
            check(frame.files==['rgb','depth','valid'],'unexpected image')
            arrays = [frame[n] for n in frame.files]
            check(eye.fingerprint(arrays)==visual['images'][i],'different sensor')
            _,label,z = sight.optical(*arrays)
        optic = landmarks(d[key]['event']['reply']['current']['baseline'])
        check(np.array_equal(optic,visual['anchors'][i]),'different points')
        nearest,records = identity(optic,grid(t),label,z)
        entry = dict(tick=t,points=records)
        if not i:
            index = nearest
            entry['prior'] = {key:policy(v) for key,v in origins.items()}
        else:
            trace = visual['measurements'][i-1]
            check(trace['indices']==[0,i] and old[i-1]['ticks']==[354,t],'different trace')
            current = dict(baseline=changes(first,optic),native=changes(trace['start'],trace['end']),
                nearest=changes(proxy(354),proxy(t)),nominal=changes(nominal(354),nominal(t)))
            result = {a:{c:policy(u+v) for c,v in current.items()} for a,u in origins.items()}
            check(result['original']['baseline']==old[i-1]['loaded']['baseline'] and
                  result['original']['native']==old[i-1]['loaded']['native'] and
                  result['ideal']['nominal']==old[i-1]['loaded']['actual'],'changed per-row span')
            entry['widths'] = result
        observations.append(entry)
    return observations

def points(items,col):
    group = [v for item in items for v in item['points'] if v['column']==col]
    check(len(group)==4*len(items) and all(0.<=v['nearest_mm']<=v['distance_mm']+1.e-9
          and v['distance_px']>=0 and v['centre'] in (0,1,2) and 0<=v['nearest'][0]<14
          and 0<=v['nearest'][1]<24 for v in group),'unsupported attachment')
    def stats(key):
        return np.percentile([v[key] for v in group],[0,50,100]).tolist()
    return dict(n=len(group),face=sum(v['centre']==1 for v in group),metal=sum(v['centre']==2 for v in group),
        possible=sum(v['window']=='possible' for v in group),
        exact=sum(v['nearest']==[v['row'],col] for v in group),
        same_column=sum(v['nearest'][1]==col for v in group),same_row=sum(v['nearest'][0]==v['row'] for v in group),
        pixel_range=stats('distance_px'),spatial_mm=stats('distance_mm'),nearest_mm=stats('nearest_mm'))


def summarize(rows):
    check(list(rows)==list(SLOTS) and all([v['tick'] for v in history]==list(TICKS)
          for history in rows.values()),'missing history')
    frames = [v for history in rows.values() for v in history]
    check(all([(p['row'],p['column']) for p in r['points']]==[(i,j) for i in range(4,8)
              for j in (1,14)] and ('widths' in r)==(r['tick']!=354) for r in frames),'invalid history')
    cases = [r['widths'] for r in frames if r['tick']!=354]
    values = {}
    for a in ANCHORS:
        records = [dict(actual=v['ideal']['nominal'],**v[a]) for v in cases]
        values[a] = {c:prior.tally(records,c) for c in CHANGES}
    check(values['ideal']['nominal']['correct']==len(cases)==16,'ideal reconstruction mismatch')
    return dict(centres={str(k):points(frames,k) for k in (1,14)},scores=values,
        observations=len(frames),post_hoc=True,authority=False,new_trials=0,qualification=False)


def score(pin):
    check(sha(OUT/'start.json')==pin and read(OUT/'start.json')==plan() and
          read(BASE/'lock.json')==prior.lock(prior.OUT) and
          sha(BASE/'lock.json')==sha(prior.OUT/'lock.json') and not (OUT/'scores.json').exists(),
          'changed sealed optical result')
    files = read(P/'lock.json')
    predictions = read(prior.OUT/'predictions.json')
    check(predictions['physical']==sha(P/'lock.json')==sha(exp.OUT/'lock.json') and
          sha(P/'registration.json')==files['registration.json'],'different source')
    station = read(P/'registration.json')['station']
    old = read(BASE/'scores.json')
    rows = {k:assess(k,predictions['rows'][k],files,station,old[k]) for k in SLOTS}
    result = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,parent=PIN,protocol=pin,scores=sha(OUT/'scores.json')))
    print(result['centres'],result['scores'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register or --score PROTOCOL')
        score(sys.argv[2])
