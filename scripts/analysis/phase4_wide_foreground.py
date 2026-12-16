"""Post hoc ray audit of observed vetoes. Structural data never enter the optical reader."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

import numpy as np

import phase4_wide_tracking_geometry as prior
from phase4_wide_tracking_geometry import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous,worker
import phase4_first_review_surface as surface


ID = 'phase4_wide_foreground_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = 'd23b59b80df9f59ebb1cfae407e6684750716b0542ea06cf100da5f10bf496dd'
N = 336


def registration():
    plan = prior.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report['matched']==1296 and read(BASE/'start.json')==plan
          and sha(BASE/'scores.json')==report['scores'] and sha(BASE/'lock.json')==report['lock']
          ==sha(prior.OUT/'lock.json') and read(BASE/'lock.json')==
          dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json')),
          'unbound optical record')
    files = [Path(__file__),Path(prior.__file__),Path(surface.__file__),
             *(ROOT/'src/tissue'/(s+'.lua') for s in ('tissue','bilateral_contact_v1','bilateral_cut_rim_v1')),
             ROOT/'scripts/task/phase4_specimen.py',ROOT/'scripts/task/run_bilateral_cut_v1.py',
             *(BASE/(k+'.json') for k in ('start','lock','summary','scores'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,parent=PIN,sources=sources,slots=SLOTS,group=TRAIN,
                design='Retrospective independent attribution. Enumerate every pixel that triggered '
                       'the previous aperture veto from the sealed noisy observations. Lock coordinates, '
                       'frequency and measured depth before reconstructing any surface. Do not erase, '
                       'replace or downweight any foreground evidence. No motion or new images.',
                criteria='Rebuild both sheet skins and every exposed side from the same-instant loaded '
                         'nodes, live edges, contacts, jaws and true thickness. Check every contact '
                         'projection, six lost edges and surface counts. Cast the actual calibrated '
                         'pixel ray and its 8 half-pixel neighbours against only the sheet. Report the '
                         'nearest geometric hit and depth residual. Test proximity within 1.5 mm (three '
                         'noise standard deviations) only as a descriptive check, never permission to '
                         'pass a veto. Distinguish repeated uses and unique pixels. A missed sheet ray '
                         'or an inconsistent return is not proof of any particular occluder. This '
                         'uses truth only for offline grading, never as a control feature.',
                new_families=0,qualification=False,authority=False)


def collect(name,record):
    _,frames = previous.images(TRAIN,name)
    z = frames['second'][1]
    check(record['pins']==list(map(host.optics.fingerprint,frames.values())),'wrong exposure')
    counts = Counter()
    trials = []
    for trial_record in record['values']:
        for point in trial_record['after']:
            r = point['current']
            if r['event']['reason']!=worker.VETO:
                continue
            geom = r['geometry']
            info = prior.aperture(geom,z,r['event']['setting'][1])
            selected = [tuple(q) for q in geom['pixels'] if 0.<z[q[1],q[0]]<=max(geom['levels'])+.002]
            check(len(selected)==info['veto']>0,'different veto evidence')
            counts.update(selected)
            trials.append(len(selected))
    row = read(BASE/'summary.json')['slots'][name]['aperture']
    check(len(trials)==row['vetoes'] and trials.count(1)==row['single'],'incomplete veto audit')
    return dict(vetoes=len(trials),observations=sum(trials),photo=record['pins'][1],
                pixels=[dict(xy=list(p),used=c,depth_mm=1000.*float(z[p[1],p[0]])) for p,c in counts.most_common()])


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = read(prior.OUT/'predictions.json')
    check(list(records)==SLOTS,'changed evidence')
    rows = {name:collect(name,r) for name,r in records.items()}
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def topology(lost):
    missing = {tuple(sorted(e)) for e in lost}
    check(len(missing)==len(lost),'duplicate loss')
    faces,uses,directed = [],Counter(),{}
    for j in range(13):
        for i in range(23):
            a = j*24+i
            for x,y,z in ((a,a+1,a+25),(a,a+25,a+24)):
                pairs = [(x,y),(y,z),(z,x)]
                edges = [tuple(sorted(e)) for e in pairs]
                if not missing.isdisjoint(edges):
                    continue
                faces.append((x,y,z))
                for edge,pair in zip(edges,pairs,strict=True):
                    uses[edge] += 1
                    directed.setdefault(edge,pair)
    top = np.asarray(faces)
    wall = []
    for edge,(a,b) in directed.items():
        if uses[edge]==1:
            wall.extend(((a,a+N,b),(b,a+N,b+N)))
    counts = [2*len(top),len(wall)]
    check(counts==surface.skin_counts(lost) and max(uses.values())==2,'mesh count mismatch')
    return np.concatenate((top,top[:,::-1]+N,np.asarray(wall))),counts


def vertices(xyz,axes,h,contacts,tcp):
    normal = np.cross(*axes)
    check(np.isfinite(normal).all() and np.linalg.norm(normal)>.99 and 0.<h<.002,'invalid layer')
    mid = xyz.reshape(N,3)
    offsets = np.tile(.5*h*normal/np.linalg.norm(normal),(N,1))
    active = set()
    for a,M in zip(('psm1','psm3'),tcp,strict=True):
        check(len(contacts[a])>=2 and np.allclose(M[:,:3].T@M[:,:3],np.eye(3),rtol=0.,atol=1.e-7),
              'invalid gripper')
        for item in contacts[a]:
            k = item['node']
            gap = item['upper']-item['lower']
            check(0<=k<N and k not in active and 0.<gap<h and
                  np.linalg.norm(M[:,:3]@item['local_xyz']+M[:,3]-mid[k])<1.e-7,'misregistered contact')
            offsets[k] = M[:,1]*gap*.5
            active.add(k)
    return np.vstack((mid+offsets,mid-offsets))


def cast(camera,faces,points):
    # Screen-space barycentrics, followed by reciprocal depth interpolation.
    check(np.isfinite(camera).all() and np.min(camera[:,2])>0.,'invalid projected surface')
    uv = 255.5-window.FOCAL*camera[:,:2]/camera[:,2,None]
    tri = uv[faces]
    origin = tri[:,0]
    e1,e2 = tri[:,1]-origin,tri[:,2]-origin
    det = e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
    results = []
    for p in points:
        v = p-origin
        with np.errstate(invalid='ignore',divide='ignore'):
            x = (v[:,0]*e2[:,1]-v[:,1]*e2[:,0])/det
            y = (e1[:,0]*v[:,1]-e1[:,1]*v[:,0])/det
        w = np.column_stack((1.-x-y,x,y))
        ids = np.flatnonzero((abs(det)>1.e-10)&(w>=-1.e-10).all(1))
        if not len(ids):
            results.append(('miss',None))
            continue
        depths = 1./np.sum(w[ids]/camera[faces[ids],2],axis=1)
        i = int(depths.argmin())
        face = faces[ids[i]]
        kind = 'positive' if (face<N).all() else 'negative' if (face>=N).all() else 'wall'
        results.append((kind,float(depths[i]*1000.)))
    return results


def grade(n,row):
    log,frames = previous.images(TRAIN,n)
    xyz,view = prior.baseline.physical(TRAIN,n,log)
    folder = trial.DATA/TRAIN/n
    result = read(folder/'result.json')
    sheet = result['post_plain']['sheet']
    proof = read(HOME/TRAIN/'audit/scores.json')[n]
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        check(np.array_equal(xyz,data['nodes'][-1]) and data['tcp'].shape==(249,2,3,4),'stale pose')
        points = vertices(xyz,[sheet['u'],sheet['v']],result['effective_grip']['layer_m'],
                          result['monitor'][-1]['contacts'],data['tcp'][-1])
    faces,counts = topology(proof['bite']['lost'])
    check(len(proof['bite']['lost'])==6 and result['post_plain']['skins']==counts==[1184,156]
          and result['plain']['skins']==surface.skin_counts([]) and row['photo']==host.optics.fingerprint(frames['second']),
          'changed mesh or photo')
    camera = (points-view['t'])@view['R']
    output = []
    for event in row['pixels']:
        x,y = event['xy']
        check(0<=x<512 and 0<=y<512 and float(frames['second'][1][y,x])*1000.==event['depth_mm'],
              'different observed depth')
        sites = [(x+dx,y+dy) for dy in (-.5,0.,.5) for dx in (-.5,0.,.5)]
        values = cast(camera,faces,sites)
        kind,mm = values[4]
        output.append(dict(event,kind=kind,depth_sheet_mm=mm,
                           error_mm=event['depth_mm']-mm if mm is not None else None,
                           footprint=dict(Counter(k for k,z in values))))
    return dict(row,pixels=output)


def summary(rows):
    check(list(rows)==SLOTS,'different cases')
    slots = {}
    for n,row in rows.items():
        pixels = row['pixels']
        check(len({tuple(e['xy']) for e in pixels})==len(pixels) and
              all(1<=e['used']<=row['vetoes'] and sum(e['footprint'].values())==9
                  and e['kind'] in e['footprint'] and (e['kind']=='miss')==(e['error_mm'] is None)
                  and (e['error_mm'] is None or e['error_mm']==e['depth_mm']-e['depth_sheet_mm'])
                  for e in pixels) and sum(e['used'] for e in pixels)==row['observations'],'invalid pixel count')
        counts = Counter()
        for e in pixels:
            counts[e['kind']] += e['used']
        verified = [e for e in pixels if e['error_mm'] is not None and abs(e['error_mm'])<=1.5]
        first = max(pixels,key=lambda x:x['used'])
        slots[n] = dict(vetoes=row['vetoes'],observations=row['observations'],unique=len(pixels),
                        surface=dict(Counter(e['kind'] for e in pixels)),frequency=dict(counts),
                        verified=len(verified),verified_uses=sum(e['used'] for e in verified),
                        mixed=sum(len(e['footprint'])>1 for e in pixels),most_used=first)
    return dict(slots=slots,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed pixels')
    prior_data = read(prior.OUT/'predictions.json')
    data = read(OUT/'predictions.json')
    check(data=={n:collect(n,r) for n,r in prior_data.items()},'changed veto observations')
    rows = {n:grade(n,r) for n,r in data.items()}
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
