"""Separate geometric feasibility of seeing both outer stations from visual estimation."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_jaw_cone as cad
import phase4_parallax_screen as screen
import phase4_post_view_cone_optics as cone
import phase4_inner_station as cohort
from phase4_inner_station import ROOT,HOME,DATA,SLOTS,live,read,sha,emit,check,lock
from phase4_parallax_request import model
import instruments

ID = 'phase4_jaw_cone_v1'
OUT = DATA/ID
PIN = 'f3640706755c20f9e98ef97bea7d21144d281a8c5e2e231920ef0f7c5d3dbe7c'
PAIRS = [(j,23-j) for j in range(1,6)]
GROUPS = (*screen.GROUPS,live.ID)
ROWS = range(4,8)
ALL = (1<<73)-1


def plan(pin):
    import shapely
    p = HOME/cohort.ID
    check(pin==PIN==sha(p/'summary.json')==sha(cohort.OUT/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')
          and read(p/'start.json')['groups'][live.ID]==sha(HOME/live.ID/'lock.json'),
          'changed recovery archive')
    groups = {}
    for g in GROUPS:
        base = HOME/g
        if g in screen.GROUPS:
            check(sha(base/'observer/summary.json')==screen.GROUPS[g] and
                  read(base/'observer/start.json')['lock']==sha(base/'lock.json'),'changed calibration')
        check(sha(DATA/g/'lock.json')==sha(base/'lock.json') and
              sha(base/'registration.json')==read(base/'lock.json')['registration.json'],'changed batch')
        groups[g] = sha(base/'lock.json')
    files = [Path(__file__),*(Path(m.__file__) for m in (cad,screen,cone,model,instruments,screen.prior.prior)),
             screen.RIG,screen.PLAN,screen.PROTO,ROOT/'config/instruments/roles.json',
             ROOT/'scripts/build/articulation.py',ROOT/'src/tissue/bilateral_contact_v1.lua',
             ROOT/'src/tissue/phase4_film.lua',ROOT/'src/tissue/tissue.lua']
    meshes = {}
    for arm,k in zip(cad.ARMS,cad.MODELS,strict=True):
        check(instruments.roles()['arms'][arm]['instrument']==k,'unexpected grasper')
        files.append(ROOT/'config/instruments'/(k+'.json'))
        tip = instruments.descriptor(k)['stages']['tip']
        f = instruments.XACRO/'tip'/('tip_'+tip+'.urdf.xacro')
        files.append(f)
        files.extend(v['file'] for values in instruments.parse_stage(f)[1].values() for v in values)
        meshes[k] = sha256(cad.local_mesh(k,.01).tobytes()).hexdigest()
    proto = read(screen.PROTO)
    check(proto['camera']['max_updates']==3 and proto['camera']['max_step_deg']==model.ANGLE
          and proto['ecm_work']==list(model.HOME) and proto['camera_box_deg']==model.BOUNDS.tolist(),
          'changed camera envelope')
    return dict(id=ID,prior=pin,groups=groups,shapely=shapely.__version__,models=meshes,
                columns=[list(v) for v in PAIRS],rows=list(ROWS),near_m=cad.NEAR,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                authority=False,qualification=False,independent_trials=0,
                design='Post hoc geometry audit. Preserve the loaded pair from the two distinct '
                '16-pose camera sweeps and the four recent loads plus all 15 synchronized support '
                'observations. Compare CAD contacts against recorded mesh intersections and check '
                'wide image metal and depth at the exact nearest pixel for columns 1/22. Report '
                'all mismatches. Freeze the 72 poses and continuous centre bound before tracing. '
                'Exclude only on grasper jaw triangles strictly between a rendered endpoint and '
                'the centre ball. Test both tab surfaces, four rows per side, for columns 1..5 '
                'and mirrored partners. Give every endpoint its own choice of view for the '
                'continuous upper bound. Three common rows at both times are necessary for a '
                'direct paired span. No extrapolation, motion selection, camera command or action.')


def schedule():
    shifts,_,cap = cone.directions()
    R,t = model.pose(model.HOME,*screen.rig())
    qs = list(model.grid(1))
    views = np.vstack((t,t+shifts@R.T))
    check(len(views)==len(qs)+1==73 and all(
          np.allclose(model.pose(q,*screen.rig())[1],v,atol=1.e-12,rtol=0.)
          for q,v in zip(qs,views[1:],strict=True)),'wrong camera centres')
    records = read(HOME/live.ID/'audit/scores.json')
    check(sha(HOME/live.ID/'audit/scores.json')==read(HOME/live.ID/'audit/summary.json')['scores'],
          'unverified support index')
    series = {n:[144,*map(int,x['spans'])] for n,x in records.items()}
    check(list(series)==list(SLOTS) and sum(map(len,series.values()))==19,'incomplete observations')
    return dict(centre=t.tolist(),cap_m=cap,directions=qs,views=views.tolist(),series=series)


def predict(pin):
    cfg = plan(pin)
    data = schedule()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare_image(photo,R,t,points,meshes):
    """Compare an actual image pixel with a ray through that exact pixel centre."""
    rgb,z,valid = photo
    check(z.shape==model.SIZE[::-1] and np.array_equal(valid,z>0.),'different wide optics')
    labels = screen.prior.prior.tool.metal(rgb)
    out = []
    for j,mesh in enumerate(meshes):
        for i in ROWS:
            world = points[:,i,PAIRS[0][j]]
            p = (world-t)@R
            point = p[p[:,2].argmin()]
            x,y = np.rint(model.project(point)).astype(int)
            check(0<=x<z.shape[1] and 0<=y<z.shape[0],'out of view')
            ray = R@np.r_[(model.PP-[x,y])/model.F,1.]
            front = cad.first_hit(mesh,t,ray)
            near = front is not None and front<point[2]-.0001
            out.append(dict(pixel=[int(x),int(y)],cad_mm=None if front is None else front*1000.,
                       target_mm=float(point[2]*1000.),in_front=bool(near),metal=bool(labels[y,x]),
                       actual_mm=float(z[y,x])*1000. if valid[y,x] else None))
    return out


def trace(points,meshes,design):
    centre = np.array(design['centre'])
    origins = np.array(design['views'])
    out = {}
    for a,b in PAIRS:
        row = out[str(a)] = []
        for i in ROWS:
            sides = []
            for j,col in enumerate((a,b)):
                results = [cad.cone(meshes[j],q,centre,design['cap_m'],origins) for q in points[:,i,col]]
                sides.append(dict(blocked=results[0]['blocked']&results[1]['blocked'],
                                  excluded=all(q['excluded'] for q in results)))
            row.append(sides)
    return out


def process(g,n,design):
    folder = DATA/g/n
    files = read(HOME/g/'lock.json')
    def source(k):
        p = folder/k
        check(sha(p)==files[n+'/'+k],'changed input')
        return p
    with np.load(source('support.npz'),allow_pickle=False) as data:
        tcp,nodes,u,v = (data[k] for k in ('tcp','nodes','u','v'))
    r,d = read(source('result.json')),read(source('run.json'))
    grip = r['effective_grip']
    axis = np.cross(u,v)
    axis /= np.linalg.norm(axis)
    angles = [grip['arms'][a]['close_rad'] for a in cad.ARMS]
    parts = [cad.local_mesh(m,x) for m,x in zip(cad.MODELS,angles,strict=True)]
    if g==live.ID:
        station = read(HOME/g/'registration.json')['station']
        R,t = [np.array(station[k]) for k in ('cam_R','cam_t')]
        screen.observed_rig(model.HOME,R,t)
        views = {tick:[] for tick in design['series'][n]}
        for i,(tick,key) in enumerate(zip(list(views)[1:],d['recovery']['observed'],strict=True)):
            wide = d['split_wide_'+str(i+1)]
            check(d[key]['steps']==tick and wide['hd']==key and wide['paired_digest']==d[key]['digest']
                  and all(d[key]['arms'][a]['joints']==[q,q] for a,q in zip(cad.ARMS,angles,strict=True)),
                  'different support observation or jaw opening')
            views[tick].append((R,t,'split_wide_'+str(i+1)+'.npz',wide['digest']))
    else:
        views = {144:[]}
        for i,tick,stamp,q,R,t,k,h in screen.history(g,n):
            screen.observed_rig(q,R,t)
            check(tick==144 and stamp==r['monitor'][143]['time_s'],'wrong calibration view')
            views[144].append((R,t,k,h))
    out = []
    for tick,images in views.items():
        j = tick-1
        contacts = r['monitor'][j]['contacts']
        residual = [cad.check_contacts(tri,contacts[arm]) for tri,arm in zip(parts,cad.ARMS,strict=True)]
        points = np.asarray(cad.surfaces(nodes[j],tcp[j],contacts,axis,grip['layer_m']))
        meshes = cad.poses(tcp[j],parts)
        checks = []
        for R,t,k,h in images:
            frame = screen.photo(g,n,k,h)
            checks.append(compare_image(frame,R,t,points,meshes))
        out.append(dict(tick=tick,residual_mm=residual,photos=checks,
                        geometry=sha256(nodes[j].tobytes()+tcp[j].tobytes()).hexdigest(),
                        rays=trace(points,meshes,design)))
    return out


def available(first,last):
    """Count potentially unblocked rows. Test each shutter separately and jointly."""
    sizes = []
    jointly = []
    for side in (0,1):
        a = [r[side] for r in first]
        b = [r[side] for r in last]
        ids = []
        for x,y in zip(a,b,strict=True):
            for v in (x,y):
                check(type(v['blocked']) is int and 0<=v['blocked']<=ALL
                      and (not v['excluded'] or v['blocked']==ALL),'impossible exclusion')
            ids.append(dict(home=int(not (x['blocked']|y['blocked'])&1),
                            either=int(x['blocked']!=ALL and y['blocked']!=ALL),
                            bound=int(not x['excluded'] and not y['excluded']),
                            mask=ALL^(x['blocked']|y['blocked'])))
        jointly.append(ids)
        sizes.append({k:sum(r[k] for r in ids) for k in ('home','either','bound')})
    pair = {k:sum(a[k]*b[k] for a,b in zip(*jointly,strict=True)) for k in ('home','either','bound')}
    pair['one_pose'] = max(sum(((a['mask']&b['mask'])>>j)&1 for a,b in zip(*jointly,strict=True))
                           for j in range(73))
    check(pair['home']<=pair['one_pose']<=pair['either']<=pair['bound'],'incorrect joint coverage')
    return dict(left=sizes[0],right=sizes[1],paired=pair)


def summarize(data,design):
    check(list(data)==list(GROUPS),'wrong groups')
    out = {}
    for g,series in data.items():
        check(list(series)==list(SLOTS),'wrong cohort')
        pairs = {str(c):[] for c,_ in PAIRS}
        errors,geometry,images = [],set(),[]
        for n,records in series.items():
            expect = design['series'][n] if g==live.ID else [144]
            check([r['tick'] for r in records]==expect,'incomplete shutter series')
            for r in records:
                errors += r['residual_mm']
                geometry.add(r['geometry'])
                images.extend(r['photos'])
                check(len(r['photos'])==(int(r['tick']!=144) if g==live.ID else 16)
                      and list(r['rays'])==list(pairs) and all(len(s)==4 and all(len(v)==2 for v in s)
                      for s in r['rays'].values()),'wrong rays or image count')
                if g==live.ID and r['tick']==144:
                    continue
                for k,items in pairs.items():
                    items.append(available(records[0]['rays'][k],r['rays'][k]))
        check(all(len(v)==8 for v in images) and np.isfinite(errors).all(),'incomplete validation')
        tested = [p for view in images for p in view if p['in_front']]
        valid = [p for p in tested if p['actual_mm'] is not None]
        residual = [abs(p['actual_mm']-p['cad_mm']) for p in valid]
        results = {}
        for k,items in pairs.items():
            counts = {side:{m:sum(r[side][m]>=3 for r in items) for m in items[0][side]}
                      for side in items[0]}
            results[k] = dict(n=len(items),readable=counts,
                              maximum=[max(r[a]['bound'] for r in items) for a in ('left','right','paired')])
        out[g] = dict(poses=len(geometry),images=len(images),contacts_max_mm=max(errors),
                      foreground=len(tested),valid=len(valid),metal=sum(p['metal'] for p in valid),
                      matched=sum(p['metal'] and v<=3. for p,v in zip(valid,residual,strict=True)),
                      depth_median_mm=float(np.median(residual)) if valid else None,
                      depth_max_mm=max(residual,default=None),coverage=results)
    return dict(results=out,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg,design = plan(PIN),schedule()
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
              and design==read(OUT/'predictions.json') and not (OUT/'scores.json').exists(),'changed study')
    verify()
    data = {}
    for g in GROUPS:
        data[g] = {}
        for n in SLOTS:
            data[g][n] = process(g,n,design)
            print(g,n,flush=True)
    summary = summarize(data,design)
    check(plan(PIN)==cfg,'changed sources')
    verify()
    emit(OUT/'scores.json',dict(design=design,records=data))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply reference or design seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
