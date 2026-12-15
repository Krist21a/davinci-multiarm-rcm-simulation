"""Offline comparison of pre-open and current WORK positions on recorded advances."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_work_sequence_replay as seq
from phase4_work_sequence_replay import ROOT, archive, legacy, read, require, sha, write
import phase4_open_convergence_replay as opened
import phase4_closed_arc_replay as arc
import phase4_stationary_once as camera

ID = 'phase4_approach_evidence_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
PARENTS = dict(sequence=seq.HOME, closed=arc.HOME/'replay',
               open=HOME.parent/'phase4_open_convergence_transfer_v1',
               single=HOME.parent/'phase4_stationary_once_v1')
SETUP = seq.setup
LIMIT = .05
OFFSET = .10
REQUIRED = ('target_movement','actual_residual','pre_displacement_error',
            'pre_local_error','observed_residual','current_local_error')


def setup(views):
    spec = read(SPEC)
    old = SETUP(views)
    require(spec['id']==ID and list(spec['parents'])==list(PARENTS)
            and old==read(seq.HOME/'start.json'),'incorrect group')
    sources = [SPEC,Path(__file__),Path(camera.__file__),Path(camera.original.__file__),
               Path(camera.original.both.__file__),Path(seq.__file__),Path(opened.__file__),
               Path(arc.__file__),Path(legacy.__file__)]
    for key,home in PARENTS.items():
        report = read(home/'summary.json')
        require(sha(home/'summary.json')==spec['parents'][key]
                and report['measurement_passed' if key=='single' else 'passed']
                and sha(home/'scores.json')==report['scores'] and sha(home/'lock.json')==report['lock']
                and sha(home/'start.json')==read(home/'lock.json')['start']
                and all(sha(ROOT/k)==v for k,v in read(home/'start.json')['sources'].items()),
                'changed reference data')
        sources.extend(home/(k+'.json') for k in ('start','lock','summary','scores'))
    require(arc.sources()==read(PARENTS['closed']/'start.json')['sources']
            and opened.sources()==read(PARENTS['open']/'start.json')['sources'],'changed calibration')
    return dict(protocol=spec,previous=old,sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources})


def predict(views,out):
    with patch.object(seq,'setup',setup),patch.object(seq.optics,'channel',camera.channel):
        seq.predict(views,out)


def verify(views,out,pin):
    with patch.object(seq,'setup',setup):
        seq.verify(views,out,pin)


def vector(v):
    a = np.asarray(v,dtype=float)
    require(a.shape==(3,) and np.isfinite(a).all(),'bad optical vector')
    return a


def axes(data):
    a = np.asarray(data,dtype=float)
    require(a.shape==(3,3) and np.isfinite(a).all() and np.linalg.det(a)>0.
            and np.allclose(a@a.T,np.eye(3),atol=1.e-6,rtol=0.),'invalid axes')
    return a


def optical(calls):
    """Read four already sealed observations. No transforms or mechanical records."""
    require(len(calls)==4 and all(c['bound'] and not c['late'] and c['observation']['bound']
                                  and 0.<=c['reader_ms']<=c['ms']<=200. for c in calls)
            and [c['agreement'] for c in calls]==[False,False,True,False],'missing agreement')
    parked,review,before,now = obs = [c['observation'] for c in calls]
    require(len({x['digest'] for x in obs})==4 and all(x['digest'] for x in obs),'reused sensor')
    p = review['prefix']
    require(type(p) is int and p in (0,3,5,7) and review['head']=='unknown'
            and review['candidate'] is False and review['wall']==('FULL' if p else 'UNCUT')
            and review['decision']==('UNKNOWN' if p else 'UNCUT'),'invalid review')
    for item in (parked,before):
        require(item['mode']=='measured' and item['jaw']=='closed'
                and item['landmark']['prefix']==p and not item['landmark']['cross_checked'],
                'unmatched measurement')
    station = p+2 if p else 3
    require(now['jaw']=='open' and now['mode']=='open' and now['landmark'] is None
            and now['material']['station']==station,'wrong station')
    mark,chart = before['landmark'],before['chart']
    material = now['material']
    first,last = axes(chart['axes']),axes(material['axes'])
    tip0,tip1 = vector(before['tip_m']),vector(now['tip_m'])
    point0 = vector(mark['point_m'])
    point1 = vector(material['diagonal_m'])-.001*OFFSET*last[1]
    edge0,edge1 = vector(chart['far_m']),vector(now['distance']['edge_m'])
    require(archive.close(point0-tip0,vector(mark['displacement_m']))
            and archive.close(1000.*(vector(material['diagonal_m'])-tip1),vector(material['vector_mm'])),
            'inconsistent relative readings')
    pre = 1000.*(point0-tip0)
    current = 1000.*(point1-tip1)
    # Express the previous point relative to the physical edge, not to the previous camera.
    registered = 1000.*(first@(point0-edge0)+last@(edge1-tip1))
    travel = 1000.*(last@(tip1-edge1)-first@(tip0-edge0))
    return dict(prefix=p,station=station,pre=pre,local=first@pre,current=last@current,
                registered=registered,travel=travel)


def distance(x):
    return float(np.linalg.norm(vector(x)))


def compare(observed,basis,orientation,point0,point1,tip0,tip1):
    """Ground truth is available to this scorer only. Inputs in mm, world basis in rows."""
    basis = axes(basis)
    orientation = axes(orientation)
    pre = point1-tip0
    current = basis@(point1-tip1)
    travel = basis@(tip1-tip0)
    stale = distance(observed['local']-current)
    values = dict(target_movement=distance(point1-point0),tip_travel=distance(travel),
                  actual_residual=distance(current),pre_displacement_error=distance(orientation@observed['pre']-pre),
                  pre_local_error=distance(observed['local']-basis@pre),
                  observed_residual=distance(observed['current']),
                  current_local_error=distance(observed['current']-current),
                  registered_error=distance(observed['registered']-current),
                  travel_error=distance(observed['travel']-travel),stale_error=stale)
    ok = all(values[k]<LIMIT for k in REQUIRED) and stale>=LIMIT
    return dict(mm=values,ok=ok)


def positions(folder,slot,calls,rows):
    log = read(folder/'run.json')
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        u,v = data['u'],data['v']
    basis = axes([u,v,np.cross(u,v)])
    samples = []
    for i,(p,station) in enumerate(zip((0,3,5,7),(3,5,7,9),strict=True)):
        group = seq.ORDER[5*i:5*i+4]
        item = dict(slot=slot,keys=group,prefix=p,station=station,ok=False)
        samples.append(item)
        if not all(r['ok'] and r['prefix']==p for r in rows[5*i:5*i+4]):
            item['issue'] = 'missing or invalid observation'
            continue
        try:
            obs = optical([calls[k]['call'] for k in group])
            require((obs['prefix'],obs['station'])==(p,station),'unexpected station')
        except (ValueError,KeyError,TypeError) as exc:
            item['issue'] = str(exc)
            continue
        first,last = group[-2:]
        points,tips = [],[]
        for key,jaw in ((first,'closed'),(last,'open')):
            actual,_,_,state = legacy.labels(folder,log,key,calls[key]['sha256'])
            require(actual==jaw,'wrong ordering')
            nodes = state['nodes']
            points.append(500.*(nodes[station-1,11]+nodes[station,12])-OFFSET*v)
            tips.append(1000.*state['tcp'][:,3])
        rotation = log['aux']['captures'][Path(first).name]['cam_R']
        item.update(compare(obs,basis,rotation,*points,*tips))
    return samples


def index(home):
    items = read(home/'scores.json')['off_axis']
    result = {(x['slot'],x['key']):x for x in items}
    require(len(result)==len(items),'duplicated reference')
    return result


def check_single(folder,slot,calls,rows,closed,references):
    log = read(folder/'run.json')
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        v = data['v']
    for row in rows:
        key = row['key']
        if not row['ok'] or (slot,key) not in closed and (slot,key) not in references:
            continue
        if (slot,key) in closed:
            old = closed[slot,key]
            errors = {k:row[k] for k in ('tip_mm','target_mm','vector_mm')}
            expected = {k:old[k] for k in errors}
        else:
            old = references[slot,key]
            rec = calls[key]
            _,tcp,nodes,_ = legacy.labels(folder,log,key,rec['sha256'])
            axis = v@np.asarray(log['captures'][key]['cam_R'])
            measured = opened.measure(slot,key,dict(result=rec['call']['observation'],ms=rec['ms']),
                                      tcp,nodes,axis,old['station'],OFFSET)
            row['material'] = measured
            row['ok'] &= measured['passed']
            errors,expected = measured['errors_mm'],old['errors_mm']
        require(set(errors)==set(expected),'incorrect comparison')
        row['change_mm'] = max(abs(value-expected[k]) for k,value in errors.items())
        row['ok'] &= max(errors.values())<LIMIT and row['change_mm']<=1.e-7


def summarize(data,tests):
    frames,samples = data['frames'],data['approaches']
    require(list(frames)==seq.SLOTS and all([v['key'] for v in row]==seq.ORDER for row in frames.values())
            and [(x['slot'],x['station']) for x in samples]==[(s,k) for s in seq.SLOTS for k in (3,5,7,9)],
            'incomplete comparison')
    rows = sum(frames.values(),[])
    per_slot = {k:seq.stats(v) for k,v in frames.items()}
    expected = dict(repeat='refused',opaque='refused',time='InvalidExposure',shape='InvalidExposure')
    checks = {k:(v['first'] is None and v['refusal']==expected[k] and v['next']=='blocked'
                 and v['reset'] is None) for k,v in tests.items()}
    complete = [r['mm'] for r in samples if 'mm' in r]
    stats = {}
    if complete:
        for k in complete[0]:
            values = [x[k] for x in complete]
            stats[k] = dict(n=len(values),minimum=min(values),maximum=max(values),
                            median=float(np.median(values)),below=sum(v<LIMIT for v in values))
    timing = {}
    for role in ('work','review'):
        ms = [x['ms'] for x in rows if x['role']==role and x['ms'] is not None]
        timing[role] = archive.timing(ms) if ms else None
    comparable = [r['change_mm'] for r in rows if 'change_mm' in r]
    exact = len(comparable)==96 and max(comparable)<=1.e-7
    replay = (all(x['passed'] for x in per_slot.values()) and exact and set(checks)==set(expected)
              and all(checks.values()) and data['digests']==176)
    achieved = sum(x['ok'] for x in samples)
    return dict(replay_passed=replay,approaches=achieved,comparisons=len(comparable),
                change_mm=max(comparable,default=None),passed=replay and achieved==32,
                timing=timing,slots=per_slot,negatives=checks,metrics_mm=stats)


def score(views,out,pin):
    verify(views,out,pin)
    refs = read(seq.HISTORY)
    slots = read(archive.PROOF/'summary.json')['slots']
    closed = index(PARENTS['closed'])
    references = index(PARENTS['open'])
    require(len(closed)==64 and len(references)==32 and [s['name'] for s in slots]==seq.SLOTS,
            'wrong references')
    seen,frames,samples = set(),{},[]
    for slot in slots:
        name = slot['name']
        calls = read(out/(name+'.json'))
        rows = frames[name] = seq.assess(views,slot,refs[name],calls,seen)
        check_single(views/name,name,calls,rows,closed,references)
        samples.extend(positions(views/name,name,calls,rows))
        print(name,sum(x['ok'] for x in rows),sum(x['ok'] for x in samples[-4:]),flush=True)
    data = dict(frames=frames,approaches=samples,digests=len(seen))
    report = summarize(data,read(out/'negatives.json'))
    verify(views,out,pin)
    write(out/'scores.json',data)
    write(out/'summary.json',dict(lock=pin,scores=sha(out/'scores.json'),**report,posthoc=True,
                                  online=False,qualification=False,closure_authority=False,new_families=0))
    print('summary',sha(out/'summary.json'),report['passed'],report['approaches'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.views,args.out)
    else:
        score(args.views,args.out,args.pin)
