"""After the third cut, distinguish unobservable front depth from disagreement with a stale ray."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_partition as prior
import phase4_exchange_error as calibration
import run_phase4_normal_resume_v1 as study
from phase4_post_partition import (run,DATA,HOME,ROOT,still,dual,material,POST,END,read,sha,check,emit,lock,CONTROL)
from phase4_post_support import coverage,tracking,eye,SLOTS

ID = 'phase4_post_visibility_v1'
OUT = DATA/ID
GROUPS = {**prior.GROUPS,study.ID:tuple(SLOTS)}
SOURCES = {**prior.PARENTS,study.ID:('recovery','538bd453430e8d95abd7d20aef045cb2607bbb1d0ed07d483b297fdd9bfb1410')}
LATEST = '3a534e92cd54064b4e64430dda3290ad07d967d01f872047376bf52b03a3d5c6'
COLUMNS = (1,14)
CHANNELS = ('loaded','arrival','node','shift_loaded','shift_arrival')
sensor = calibration.depth.prior.previous.work.sensor


def plan():
    check(sha(study.OUT/'dual/summary.json')==LATEST==sha(study.HOME/study.ID/'dual/summary.json'),
          'unverified recovery')
    histories = {}
    for g,(sub,pin) in SOURCES.items():
        p = DATA/g
        r = read(p/sub/'summary.json')
        check(sha(p/sub/'summary.json')==pin==sha(HOME/g/sub/'summary.json') and
              r['scores']==sha(p/sub/'scores.json')==sha(HOME/g/sub/'scores.json') and
              r['physical']==sha(p/'lock.json')==sha(HOME/g/'lock.json') and
              read(p/'lock.json')['registration.json']==sha(p/'registration.json'),'unverified cohort')
        scores = read(p/sub/'scores.json')
        check([n for n,v in scores.items() if len(v['damage']['events'])>=3]==list(GROUPS[g]),
              'unreported third closure')
        histories[g] = dict(pin=pin,physical=r['physical'],attempts=list(scores),returns=list(GROUPS[g]))
    paths = [Path(__file__),*(Path(m.__file__) for m in (prior,prior.prior,prior.path,material,calibration,
             sensor,tracking,tracking.local,eye.contour,study,still.wall.eye,dual))]
    return dict(id=ID,inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},cohorts=histories,
        comparison=LATEST,authority=False,qualification=False,independent_trials=0,
        design='Use every third-cut return from V16, symmetric and reserved asymmetric release. Re-read '
        'tip and slit and sample native depth at the original loaded and last observed pre-cut positions. '
        'Record invalid rows. Seal before grading material displacement. Separately probe nominal column '
        '1 and 14 projections and the same original locations translated by the corresponding material '
        'displacements. These oracle samples are retrospective visibility diagnostics only. They cannot '
        'identify a material point, authorize a movement or replace a measured position. Report all row '
        'pairs, previous support decisions and both lateral spans. No estimator, adjustment or new run.')


def sample(image,points):
    check(points.shape==(4,2,3) and np.isfinite(points).all(),'invalid optical rows')
    result = []
    for row in points:
        pair = []
        for p in row:
            if p[2]<=0.:
                pair.append(None)
                continue
            x = coverage(image,[[p]])[0][0]
            pair.append({k:x[k] for k in ('label','valid','depth')})
        result.append(pair)
    return result


def observe(g,n,camera,model):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    held = d['cycles']['2']['hold']
    first = d['observations']['arrival']
    ids = [first['digest'],d[END]['digest'],d[POST]['digest']]
    times = [first['steps'],d[END]['steps'],d[POST]['steps']]
    check(len(set(ids))==3 and times[0]==144 and times[2]==times[1]+53 and d[END]['consumed']
          and all(held[k]['timing']['functional']==d[k]['consumed'] for k in (END,POST)),
          'different original observations')
    image = dual.image(p/n,files,POST,ids[-1])
    rays = {}
    for k,tag,v in [('loaded','arrival',d['hold']['arrival']['reply']),
                    ('arrival',END,held[END]['reply']['current'])]:
        source = dual.image(p/n,files,tag,ids[len(rays)])
        q = eye.contour.values(v)[:,[0,2]].copy()
        rows = v['measurement']['rows']
        check(v['measurement']['action']=='in_band' and v['measurement']['pair']==list(COLUMNS)
              and set(rows)<=set(range(4,8)) and len(rows)>=3,'unpaired origin')
        q[[i for i in range(4) if i+4 not in rows]] = 0.
        rays[k] = dict(xyz=q.tolist(),rows=rows,before=sample(source,q),after=sample(image,q))
    camera.reset()
    chart = still.trial.s.live.eyes.capture(camera,image)
    optics = prior.diagnostic(chart,d[POST],read(p/'registration.json')['station'],model)
    m = held[POST]['reply']['current']['measurement']
    return dict(images=ids,ticks=times,rays=rays,optics=optics,decision=m['action'],rows=m['rows'],
                authority=False)


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    model = still.trial.first.reach.constants()[0]
    with run.optics(),run.route.development(),still.wall.eye.channel(*still.trial.first.archive.constants()) as camera:
        values = {g:{n:observe(g,n,camera,model) for n in names} for g,names in GROUPS.items()}
    check(cfg==plan(),'changed inputs')
    emit(OUT/'predictions.json',values)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,v):
    p = DATA/g
    files = read(p/'lock.json')
    row = read(p/SOURCES[g][0]/'scores.json')[n]
    third = row['damage']['events'][2]
    check(third['exact'] and third['passed'] and third['target']==7 and third['edges']['newly_dead_edges']==14
          and v['optics']['image']==v['images'][-1],'different closure or shutter')
    image = dual.image(p/n,files,POST,v['images'][-1])
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as f:
        a,b,c = f['nodes'][np.array(v['ticks'])-1]
    rot,centre = sensor.validate_camera(read(p/'registration.json')['station'])
    coords = (np.stack((a,b,c))[:,4:8][:,:,COLUMNS,:]-centre)@rot
    corrected = dict(node=sample(image,coords[-1]))
    for i,k in enumerate(CHANNELS[:2]):
        raw = v['rays'][k]
        xyz = np.array(raw['xyz'])
        check(raw['after']==sample(image,xyz),'changed frozen visibility')
        moved = xyz+coords[-1]-coords[i]
        moved[xyz[:,:,2]<=0.] = 0.
        corrected['shift_'+k] = sample(image,moved)
    return dict(v,oracle=corrected,geometry=sha256(np.stack((a,b,c)).tobytes()).hexdigest(),
                loaded=material.spans(a,c),recent=material.spans(b,c))


def count(matrix):
    check(len(matrix)==4 and all(len(pair)==2 for pair in matrix),'missing row')
    for pair in matrix:
        for q in pair:
            if q is not None:
                check(q['label'] in ('face','wall','metal','other') and
                      (not q['depth'] or q['valid'] and q['label']=='face'),'non-native depth')
    return [i for i,pair in enumerate(matrix,4) if all(v and v['depth'] for v in pair)]


def summarize(rows):
    check(list(rows)==list(GROUPS),'different cohorts')
    groups = {}
    for g,values in rows.items():
        check(list(values)==list(GROUPS[g]),'missing third return')
        results = {k:[] for k in CHANNELS}
        decisions = []
        allowed = blade = 0
        for x in values.values():
            o = x['optics']
            check(not x['authority'] and not o['authority'] and o['image']==x['images'][-1]
                  and o['used']==(g==CONTROL) and len(x['images'])==len(set(x['images']))==3
                  and list(x['rays'])==list(CHANNELS[:2]) and list(x['oracle'])==list(CHANNELS[2:])
                  and x['ticks'][0]==144 and x['ticks'][2]==x['ticks'][1]+53,
                  'invalid optical history')
            blade += bool(o['valid'] and o['prefix']==7)
            decisions.append(x['decision'])
            for k,q in x['rays'].items():
                origin = q['rows']
                check(origin==sorted(set(origin)) and len(origin)>=3 and set(origin)<=set(range(4,8)),
                      'wrong pre-cut rows')
                for matrix in (q['before'],q['after'],x['oracle']['shift_'+k]):
                    check(all(all((v is not None)==(i in origin) for v in pair)
                              for i,pair in enumerate(matrix,4)),'restored an absent optical row')
                    count(matrix)
                results[k].append(count(q['after']))
            for k,q in x['oracle'].items():
                results[k].append(count(q))
            for k in ('loaded','recent'):
                check(list(x[k])==list(material.STATIONS),'missing lateral measurement')
            allowed += all(q['action']=='in_band' for q in x['loaded'].values())
        groups[g] = dict(returns=len(values),histories=len({x['geometry'] for x in values.values()}),
            slit_tip=blade,loaded_normal=allowed,decisions=decisions,pairs=results,
            three_or_more={k:sum(len(z)>=3 for z in seq) for k,seq in results.items()})
    return dict(groups=groups,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified inputs or repeated grading')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed optical records')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
