"""Use genuine mesh contacts on detached copies. Never exercise or authorize a robot motion."""
from hashlib import sha256
from pathlib import Path
from time import monotonic,sleep

import numpy as np
from scipy.spatial.transform import Rotation

import run_phase4_ecm_separation as study
from run_phase4_ecm_separation import ROOT,HOME,DATA,read,sha,check,emit,pilot,scene,geometry

ID = 'phase4_ecm_interference_v1'
OUT = DATA/ID
BASE = HOME/study.ID
LUA = Path(__file__).with_suffix('.lua')
PIN = '8aebfc449d8cca99c99198b0c5ec99b3c1f397513e3fccd71f6150506c86bb94'
CASES = ('cross','oblique','near','clear')


def script():
    shapes,_ = study.catalog()
    source = study.LUA.read_text(encoding='ascii')
    extent = source[source.index('    local function extent('):source.index('    local function measure(')]
    line, = [s.strip() for s in source.splitlines() if s.strip().startswith('if u[4]>=v[1]')]
    check(line.endswith(' then') and 'local m=sim.getObjectMatrix' in extent,'unverified kernel')
    code = LUA.read_text(encoding='ascii')
    for key,value in (('BOXES',scene.simtools.lua(shapes)),('PAD',str(geometry.PAD)),
                      ('EXTENT',extent),('OVERLAP',line[3:-5])):
        check(code.count('@'+key+'@')==1,'unbound kernel')
        code = code.replace('@'+key+'@',value)
    return geometry.LUA+'\n'+code


def registration():
    previous = read(BASE/'summary.json')
    plan = read(BASE/'registration.json')
    check(sha(BASE/'summary.json')==PIN and previous['passed'] and previous['states']==576
          and previous['lock']==sha(BASE/'lock.json') and previous['scores']==sha(BASE/'scores.json')
          and read(BASE/'lock.json')['registration.json']==sha(BASE/'registration.json')
          and plan['comparison']['extension']==sha256(study.script().encode()).hexdigest(),
          'unverified separation test')
    sources = dict(plan['acquisition_sources'])
    files = [Path(__file__),LUA,Path(study.__file__),BASE/'summary.json',BASE/'scores.json',
             BASE/'lock.json',BASE/'registration.json']
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed operator')
    return dict(id=ID,parent=PIN,sources=sources,kernel=sha256(script().encode()).hexdigest(),
                scene=sha(scene.SCENE),cases=list(CASES),pairs=779,
                design='Stopped articulated scene. Use only detached copies of all 79 original shapes. '
                       'Require mesh, index, local bounds and source pose identity. Map the largest '
                       'triangle centre of each member to a common point with orthogonal normals, both '
                       'axis aligned and after a shared oblique rotation. Also separate the raw world '
                       'boxes by 0.1 and 1.2 mm. Evaluate the exact same broad-phase kernel and native '
                       'collision on all four arrangements of all pairs. Require positive native '
                       'intersections in both crosses and no hits in either gap, exact box agreement, '
                       'no missed contact, margin-only overlaps retained, all skin cases direct. No '
                       'motion, clinical inference, timing claim, substitution or qualification.')


def frame(record):
    # Columns are triangle tangent, bitangent and unit normal, all in shape coordinates.
    v = np.frombuffer(record['v'],'<f8').reshape(-1,3)
    i = np.frombuffer(record['i'],'<i4').reshape(-1,3)
    a,b,c = v[i].transpose(1,0,2)
    n = np.cross(b-a,c-a)
    k = int(np.argmax(np.linalg.norm(n,axis=1)))
    check(np.linalg.norm(n[k])>1.e-14,'no nondegenerate face')
    z = n[k]/np.linalg.norm(n[k])
    x = (b[k]-a[k])/np.linalg.norm(b[k]-a[k])
    return dict(centre=((a[k]+b[k]+c[k])/3.).tolist(),face=k,
                basis=np.column_stack((x,np.cross(z,x),z)).tolist())


def poses(left,right,boxes):
    def transform(f,rotation):
        basis = np.array(f['basis'])
        centre = np.asarray(f['centre'])
        check(basis.shape==(3,3) and centre.shape==(3,) and np.isfinite(centre).all()
              and np.max(np.abs(basis@basis.T-np.eye(3)))<1.e-10 and np.linalg.det(basis)>0.,'bad frame')
        r = rotation@basis.T
        return np.column_stack((r,-r@centre))
    tilted = Rotation.from_euler('xyz',[31.,-19.,47.],degrees=True).as_matrix()
    transverse = np.roll(np.eye(3),1,axis=0)
    cases = []
    for rot in (np.eye(3),tilted):
        a,b = transform(left,rot),transform(right,rot@transverse)
        cases.append((a,b))
    high = np.max(boxes[0]@a[0,:3])+a[0,3]
    low = np.min(boxes[1]@b[0,:3])+b[0,3]
    for gap in (.0001,.0012):
        other = b.copy()
        other[0,3] += high-low+gap
        cases.append((a,other))
    return [[x.ravel().tolist(),y.ravel().tolist()] for x,y in cases]


def collect(args):
    check(args.out.resolve()==args.stage_dir.resolve()==OUT and args.workers==1 and args.port==24780
          and args.host=='127.0.0.1' and scene.SCENE==scene.simtools.ARTICULATED_SCENE,'unexpected scene')
    spec = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    catalog = read(study.BASE/'boxes.json')
    names = list(catalog)
    edges = study.catalog()[1]
    corners = study.topology()[0]
    frames,rows = {},{}
    with scene.optics.lane.dedicated(args.launch_simulator,args.port,OUT/'simulator.log') as proc:
        client,s = scene.simtools.connect(args)
        copied = scene.simtools.load_scene(client,s,args,scene.SCENE,'stopped.ttt')
        check(s.getSimulationState()==s.simulation_stopped and sha(copied)==spec['scene'],'scene mismatch')
        by = scene.simtools.aliases(s)
        initial = {k:s.getObjectMatrix(by[k],-1) for k in names}
        originals = set(s.getObjectsInTree(s.handle_scene,s.handle_all,0))
        handle = s.createScript(s.scripttype_customization,script(),0,'lua')
        copies = []
        try:
            until = monotonic()+10.
            while True:
                try:
                    ready = s.callScriptFunction('shapeReaderReady',handle)
                    break
                except Exception:
                    if monotonic()>=until:
                        raise
                    sleep(.1)
            check(ready is True,'not stopped')
            for index,name in enumerate(names,1):
                h, = s.copyPasteObjects([by[name]],0)
                check(h not in originals and h not in copies and h!=handle,'not a detached copy')
                copies.append(h)
                s.setObjectParent(h,-1,True)
                packet = s.callScriptFunction('bindDetached',handle,index,by[name],h)
                check(geometry.unpack(packet)==catalog[name],'changed mesh '+name)
                frames[name] = frame(packet)
            emit(OUT/'frames.json',frames)
            for k,(x,y) in enumerate(edges):
                i,j = names.index(x),names.index(y)
                transforms = poses(frames[x],frames[y],corners[[i,j]])
                rows[x+'/'+y] = s.callScriptFunction('compareDetached',handle,i+1,j+1,transforms)
                if (k+1)%100==0:
                    print('pairs',k+1,flush=True)
            check(s.getSimulationState()==s.simulation_stopped and all(
                  s.getObjectMatrix(by[k],-1)==v for k,v in initial.items()),'original moved')
        finally:
            s.removeObjects([handle,*copies])
    check(proc['exited'] and proc['ports_free'] and spec==registration(),'incomplete check')
    emit(OUT/'observations.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','frames','observations')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def measurements(frames,rows):
    shapes,edges = study.catalog()
    names = [c['name'] for c in shapes]
    check(list(frames)==names and list(rows)==['/'.join(e) for e in edges],'missing shape or pair')
    corners = study.topology()[0]
    scores = {}
    for x,y in edges:
        key = x+'/'+y
        boxes = corners[[names.index(x),names.index(y)]]
        expected = poses(frames[x],frames[y],boxes)
        skin = 'Patient_Skin' in (x,y)
        results = []
        for kind,view,m in zip(CASES,rows[key],expected,strict=True):
            actual = np.asarray([view['left'],view['right']],float)
            check(actual.shape==(2,12) and np.max(np.abs(actual-m))<1.e-9,'unbound pose')
            t = actual.reshape(2,3,4)
            world = boxes@t[:,:,:3].transpose(0,2,1)+t[:,:,3][:,None,:]
            u,v = world.min(axis=1),world.max(axis=1)
            gap = float(np.max(np.maximum(u[1]-v[0],u[0]-v[1])))
            overlap = gap<=2.*geometry.PAD
            keep = skin or overlap
            hit,test = view['actual'],view['candidate']
            check(view['overlap'] is overlap and view['kept'] is keep and hit in (0,1) and test in (0,1)
                  and (keep or not test),'changed decision or box')
            if kind in ('near','clear'):
                check(abs(gap-(.0001 if kind=='near' else .0012))<1.e-8,'wrong separation')
            results.append([hit,test,int(keep)])
        scores[key] = results
    return scores


def summary(scores):
    edges = study.catalog()[1]
    check(list(scores)==['/'.join(e) for e in edges] and all(len(v)==4 for v in scores.values()),
          'incomplete comparison')
    profile = {}
    for index,name in enumerate(CASES):
        data = [s[index] for s in scores.values()]
        check(all(len(t)==3 and all(type(v) is int and v in (0,1) for v in t) for t in data),
              'invalid result')
        check(all(scores['/'.join(e)][index][2]==1 for e in edges if 'Patient_Skin' in e),'lost port')
        profile[name] = dict(hits=sum(x for x,y,k in data),kept=sum(k for x,y,k in data),
                             missed=sum(x and not y for x,y,k in data),extra=sum(y and not x for x,y,k in data))
    passed = all(t['hits']==(779 if n in CASES[:2] else 0) and t['kept']==(10 if n=='clear' else 779)
                 and not t['missed'] and not t['extra'] for n,t in profile.items())
    return dict(pairs=len(edges),cases=profile,passed=passed,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','frames','observations')}
          and read(OUT/'start.json')==registration(),'changed experiment')
    rows = measurements(read(OUT/'frames.json'),read(OUT/'observations.json'))
    emit(OUT/'scores.json',rows)
    report = dict(summary(rows),scores=sha(OUT/'scores.json'),lock=pin)
    emit(OUT/'summary.json',report)
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--collect',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.score:
        score(args.score)
    else:
        collect(args)
