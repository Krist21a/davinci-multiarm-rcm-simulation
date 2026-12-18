"""PSM3 geometric screen. Existing dynamics only, no virtual regrasp or new control input."""
from pathlib import Path
import sys

import numpy as np

import phase4_bilateral_load as loads
from phase4_bilateral_load import HOME,ROOT,DATA,read,sha,emit,check,lock,closed,lab
import phase4_left_reserve as left

ID = 'phase4_right_footprint_v1'
OUT = DATA/ID
CASES = loads.CASES[-4:]
PIN = 'd7795815e31dc72262031d500eff6d4fa7a0bdd238a03855a011d96541cd59f1'
CENTRE = [2.6,3.2125]
PHASES = ['entry','closed','loaded']
# Right depth points along -u. The longitudinal axis is unchanged.
SHIFTS = np.array([[0.,0.],[.15,0.],[-.15,0.],[0.,.15],[0.,-.15]])


def grid():
    return [[round(2.6+i*.1,4),round(3.2125+j*.1,4)] for i in range(-1,7) for j in range(-6,7)
            if i*i+j*j<=36]


def plan():
    root = HOME/loads.ID
    check(sha(root/'summary.json')==PIN and read(root/'summary.json')['scores']==sha(root/'scores.json')
          and read(root/'start.json')==loads.plan() and len(CASES)==4,'changed parent')
    files = [Path(__file__),Path(loads.__file__),Path(left.__file__),Path(left.geometry.__file__),
             Path(left.geometry.audit.__file__),root/'scores.json',root/'summary.json']
    return dict(id=ID,cases=CASES,positions_mm=grid(),origin_mm=CENTRE,phases=PHASES,
        tests_mm=SHIFTS.tolist(),parent=PIN,modes=list(loads.MODES),
        sources={**loads.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Use PSM3 opposing triangles on the four deeper-left pilot mounts at first closure, '
               'reclosure and actual preload. Retain the nominal right pose and screen translations '
               'up to 0.60 mm at 0.10 mm pitch, right depth at least 2.50 mm. Keep geometry, aperture, '
               'material and markers unchanged. Intersect projected deep IDs across mounts, stages and '
               'four additional axial shifts of 0.15 mm. Rank by common deep count, third best worst '
               'half squeeze then least travel. Require three common IDs and strictly more than the '
               'reference. Freeze selection before reconstructing the prior 16 relaxation histories. '
               'Test all projected reclosure IDs including shallow and detached ones on the ORIGINAL '
               'motions until their first alarm. Compare peak median tangent displacement to both the '
               'actual and projected original footprint. Require all parent alarms and displacements '
               'reproduced and lower peak than both references on all 16 for a fresh simulation '
               'recommendation. No change to contact references, inferred grip, new dynamics, IK, '
               'steering, artificial release, intervention or qualification.')


def footprint(nodes,pose,meshes,u,v,deltas):
    edge = nodes[:,-1]
    points = nodes[:13].reshape(-1,3)
    ok = (points@v>=edge[0]@v)&(points@v<=edge[-1]@v)
    depth = np.zeros(len(points))
    depth[ok] = left.geometry.audit.edge_depths(edge,points[ok],-u,v)
    # The measured jaws move in the sheet plane. Query triangles at the inverse translation.
    rays = points[None]-.001*(deltas@np.stack((-u,v)))[:,None,:]
    xy = rays@pose[:,[0,2]]
    live = np.ones(rays.shape[:2],bool)
    for vertices,_ in meshes:
        box = vertices@pose[:,[0,2]]
        live &= ((xy>=box.min(0)-1.e-10)&(xy<=box.max(0)+1.e-10)).all(-1)
    i,j = np.nonzero(live)
    a,b = [left.face(rays[i,j],pose[:,1],mesh,sign)
           for mesh,sign in zip(meshes,(1,-1),strict=True)]
    gap = a+b
    hit = (gap>0.)&(gap<.000575)&(np.minimum(a,b)>=-.000575/2.)
    result = [dict(ids=[],deep={}) for _ in deltas]
    for k in np.flatnonzero(hit):
        p = result[i[k]]
        p['ids'].append(int(j[k]))
        if depth[j[k]]>=2.5:
            p['deep'][str(j[k])] = float(500.*(.000575-gap[k]))
    return result


def pilot(key):
    name,slot = key.split('/')
    pins = read(HOME/name/'lock.json')
    def source(file):
        path = DATA/key/file
        check(sha(path)==pins[slot+'/'+file],'changed pilot data')
        return path
    r = read(source('result.json'))
    g = r['effective_grip']
    check(g['arms']['psm3']==dict(angle_deg=55,depth_mm=2.6,shift_mm=3.2125,close_rad=.00775)
          and g['arms']['psm1']['depth_mm']==4. and g['layer_m']==.000575 and g['friction']==.65,
          'wrong original grip')
    requested = np.round(np.array(grid())[:,None,:]-CENTRE+SHIFTS[None,:,:],6)
    shifts,ref = np.unique(requested.reshape(-1,2),axis=0,return_inverse=True)
    rows = {}
    for phase in PHASES:
        with np.load(source('psm3_'+phase+'.npz'),allow_pickle=False) as z:
            pose,u,v = z['tcp'],z['u'],z['v']
            nodes = z['nodes'].reshape(14,24,3)
            jaws = [(z[k],z[k+'_faces']) for k in left.geometry.FACES]
        contacts = r['checkpoints'][phase]['contacts']['psm3']
        left.geometry.audit.verify(nodes.reshape(-1,3),pose,*jaws,contacts,g['layer_m'],3)
        patches = footprint(nodes,pose,jaws,u,v,shifts)
        rows[phase] = [[patches[j] for j in indices] for indices in ref.reshape(len(grid()),-1)]
        check({c['node'] for c in contacts}<=set(rows[phase][grid().index(CENTRE)][0]['ids']),
              'measured contact absent from nominal footprint')
    return rows


def select(data):
    check(list(data)==CASES and all(list(p)==PHASES for p in data.values()),'missing pilots')
    placements = grid()
    table = []
    for i,pos in enumerate(placements):
        groups = [group[phase][i] for group in data.values() for phase in PHASES]
        check(all(len(g)==len(SHIFTS) for g in groups),'missing perturbations')
        maps = [r['deep'] for g in groups for r in g]
        common = set.intersection(*(set(m) for m in maps))
        margins = sorted((min(m[j] for m in maps) for j in common),reverse=True)
        table.append(dict(position_mm=pos,common=sorted(map(int,common)),
                          third_mm=margins[2] if len(margins)>=3 else None,
                          closed={k:data[k]['closed'][i][0]['ids'] for k in CASES}))
    original = table[placements.index(CENTRE)]
    eligible = [r for r in table if len(r['common'])>=3 and len(r['common'])>len(original['common'])]
    def order(row):
        travel = np.linalg.norm(np.array(row['position_mm'])-CENTRE)
        return len(row['common']),row['third_mm'],-travel
    return dict(tested=len(table),eligible=len(eligible),original=original,
                alternative=max(eligible,key=order,default=None))


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    data = {}
    for k in CASES:
        data[k] = pilot(k)
        print(k,flush=True)
    choice = select(data)
    emit(OUT/'predictions.json',dict(choice=choice,patches=data))
    emit(OUT/'lock.json',lock(OUT))
    print(choice,'seal',sha(OUT/'lock.json'),flush=True)


def tangent(xyz,pose):
    return ((xyz.reshape(-1,3)-pose[:,3])@pose[:,[0,2]])*1000.


def trace(world,key,mode,choice,baseline):
    sets = {'measured':sorted(world.refs['psm3'])}
    for tag in ('original','alternative'):
        if choice[tag]:
            sets[tag] = choice[tag]['closed'][key]
    check(set(sets['measured'])<=set(sets['original']) and
          all(len(set(a))==len(a)>=3 for a in sets.values()),'invalid footprint')
    first = tangent(world.closed,world.start[1])
    poses = loads.schedule(world,mode)
    peaks = {tag:0. for tag in sets}
    steps = 0
    for r,xyz in world.simulate(poses):
        steps = r['step']
        shifts = np.linalg.norm(tangent(xyz,poses[steps-1,1])-first,axis=1)
        values = {k:float(np.median(shifts[ids])) for k,ids in sets.items()}
        check(abs(values['measured']-r['psm3']['drift_mm'])<1.e-6,'lost original contacts')
        for k,v in values.items():
            peaks[k] = max(peaks[k],v)
    check(steps==baseline['steps'] and r['alarms']==baseline['alarms']==['psm3:slip']
          and np.allclose([r[a]['drift_mm'] for a in loads.ARMS],baseline['drift_mm'],
                          rtol=0.,atol=1.e-6),'different history')
    return dict(steps=steps,terminal_mm=values,peak_mm=peaks)


def summarize(rows):
    choice,results = rows['choice'],rows['replay']
    check(list(results)==CASES and all(list(group)==list(loads.MODES) for group in results.values()),
          'missing histories')
    saved = read(HOME/loads.ID/'scores.json')
    tags = ['measured','original']+(['alternative'] if choice['alternative'] else [])
    peaks = []
    for key,group in results.items():
        for mode,item in group.items():
            prev = saved[key][mode]
            v = item['peak_mm']
            check(item['steps']==prev['steps'] and list(v)==list(item['terminal_mm'])==tags
                  and abs(item['terminal_mm']['measured']-prev['drift_mm'][1])<1.e-6
                  and all(np.isfinite(v[k]) and v[k]>=item['terminal_mm'][k]>=0. for k in tags),
                  'changed comparison')
            peaks.append(v)
    better = sum('alternative' in r and r['alternative']<min(r['original'],r['measured']) for r in peaks)
    return dict(**choice,replays=len(peaks),improved=better,
                peak_range_mm={k:[min(p[k] for p in peaks),max(p[k] for p in peaks)] for k in tags},
                recommend_pilot=better==len(peaks),actual_new_grips=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed geometric selection')
    data = read(OUT/'predictions.json')
    choice = select(data['patches'])
    check(choice==data['choice'],'changed choice')
    saved = read(HOME/loads.ID/'scores.json')
    runtime = lab.LuaRuntime()
    groups = {}
    for key in CASES:
        world = closed.ClosedReplay(key,runtime)
        groups[key] = {mode:trace(world,key,mode,choice,saved[key][mode]) for mode in loads.MODES}
        print(key,flush=True)
    rows = dict(choice=choice,replay=groups)
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected geometric seal')
        score(sys.argv[2])
