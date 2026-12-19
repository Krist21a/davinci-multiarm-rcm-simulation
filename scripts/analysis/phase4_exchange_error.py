"""Retrospective error accounting for every stopped trajectory in the support crossover."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_crossover_depth as decomposition
from phase4_crossover_depth import depth,difference,LABELS
import phase4_jaw_origin_audit as source
from phase4_jaw_origin_audit import HOME,DATA,ROOT,SLOTS,sha,read,emit,check,landmarks

ID = 'phase4_exchange_error_v1'
OUT = DATA/ID
PINS = {'phase4_split_recovery_v1':'68c0a8acfdf1b66763aacb0cc12046125705d93bbe7d6b8d58367b6daa4912d8',
        'phase4_relax_exchange_v1':'9739d67e4c428486544e7a755965760a065cba7f706bf6364532c0476f3c23ea'}
TAGS = ('third_stage','third_post','third_park')
OBS = '62ea0e25db2c31ba702bbe79408779332068d83c5e97ab642c84961dd15d5814'


def plan():
    stop = {}
    for name,pin in PINS.items():
        p = HOME/name
        q = p/'recovery'
        result = read(q/'summary.json')
        check(sha(q/'summary.json')==pin and sha(q/'scores.json')==result['scores']
              and sha(q/'lock.json')==result['lock'] and sha(p/'lock.json')==result['physical']
              and sha(p/'registration.json')==read(p/'lock.json')['registration.json'],'changed results')
        if name=='phase4_relax_exchange_v1':
            j = p/'observation'
            check(result['matched']==4 and sha(j/'summary.json')==OBS
                  and read(j/'summary.json')['original']==pin,'unmatched experiment')
        for k,r in read(q/'scores.json').items():
            if r['verified']:
                check(r['released'] and not r['error'],'unverified completion')
                stop[name+'/'+k] = None
                continue
            last = r['recovery']['shots'][-1]
            key = ('recovery_'+str(len(r['recovery']['shots'])-1) if not last['consumed']
                   else list(r['hold'])[-1])
            check(key.startswith('recovery_') or key in TAGS,'unexpected phase')
            stop[name+'/'+k] = dict(key=key,tick=r['support']['steps'],reason=r['error'])
    files = [Path(__file__),*(Path(m.__file__) for m in (source,decomposition,depth,depth.prior,
              depth.prior.previous.work.sensor,source.parent.previous))]
    return dict(id=ID,parents=PINS,stop=stop,observer=OBS,post_hoc=True,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use only the sealed decisions of the eight bilateral runs. Exclude verified releases '
               'from the failure diagnosis. At each stop use the exact HD rows and columns against '
               'the loaded image. At third placement use both recorded branches, and at recovery '
               'inspect the unedited HD judgment before cross-channel veto. Retain the selected '
               'uncorrected HD or independent branch as the primary diagnostic. Reconstruct every '
               'row width and apply the previous four-factor attribution on those rows only. '
               'Separately decompose measured material in camera axes. Report differences, largest '
               'absolute terms, matched rows and duplicate physical histories. This decomposition '
               'does not identify a causal correction. Never send material estimates to optics.')


def readings(event,key):
    if key=='third_stage':
        extra = event['supplement']
        check(not extra['accepted'] and event['reply']['current']['measurement']['action']=='missing',
              'not a placement disagreement')
        anchor = event['initial_reply']
        tracked = extra['spans']['initial']
        return anchor,{'independent':(extra['direct'],extra['independent']),
                       'tracked':(tracked,tracked['measurement'])}
    anchor = event['reply']
    now = anchor['current']
    if key.startswith('recovery_'):
        now = now['baseline']
    return anchor,{'hd':(now,now['measurement'])}


def analyze(a,b,m,actual):
    rows = m['rows']
    check(m['pair']==[1,14] and 3<=len(rows)<=4 and rows==sorted(set(rows))
          and set(rows)<=set(range(4,8)) and m['usable'],'unsupported original measurement')
    idx = np.asarray(rows)-4
    frames = (a[idx],b[idx])
    for f,field in zip(frames,('ref_mm','cur_mm'),strict=True):
        check(np.allclose(1000.*np.linalg.norm(f[:,0]-f[:,1],axis=1),m[field],rtol=0.,atol=1.e-8),
              'different measured stations')
    result = difference(depth.attribution(*frames),depth.attribution(*actual[:,idx]))
    check(abs(result['estimated']['mm']-m['e_out_mm'])<1.e-8 and source.decision(
          dict(action=m['action'],mm=m['e_out_mm']))==m['action'],'wrong optical median')
    expected = source.policy(source.width(actual[0])-source.width(actual[1]))
    same = source.policy(np.where(np.isin(np.arange(4,8),rows),
                         source.width(actual[0])-source.width(actual[1]),np.nan))
    check(abs(same['mm']-result['actual']['mm'])<1.e-8,'changed material rows')
    return dict(result,rows=rows,action=m['action'],same=same,fixed=expected,
                dominant=max(LABELS,key=lambda k:abs(result['error'][k])))


def case(name,k,stop):
    if not stop:
        return None
    p,files,d = source.history(name,k)
    key,tick = stop['key'],stop['tick']
    check(sha(p/'support.npz')==files[k+'/support.npz'] and d[key]['steps']==tick and
          d['observations']['arrival']['steps']==144,'wrong stopped pair')
    event = source.event(d,key)
    origin,states = readings(event,key)
    check(origin['facts']==d['hold']['arrival']['reply']['facts'],'wrong anchor')
    with np.load(p/'support.npz',allow_pickle=False) as z:
        nodes = z['nodes']
    check(len(nodes)==tick,'continued after refusal')
    rotation,centre = depth.prior.previous.work.sensor.validate_camera(read(HOME/name/'registration.json')['station'])
    frames = nodes[[143,tick-1]]
    actual = (frames[:,4:8][:,:,[1,14]]-centre)@rotation
    tests = {tag:analyze(landmarks(origin),landmarks(value),m,actual) for tag,(value,m) in states.items()}
    return dict(stop,history=sha256(frames.tobytes()).hexdigest(),tests=tests)


def summarize(rows,spec):
    check(list(rows)==list(spec['stop']),'missing history')
    groups = {'recovery':[],'placement':[],'after':[]}
    histories = set()
    for k,row in rows.items():
        sample = spec['stop'][k]
        if not sample:
            check(row is None,'completed run included')
            continue
        check(all(row[t]==v for t,v in sample.items()) and len(row['history'])==64,'wrong stop')
        histories.add(row['history'])
        key = row['key']
        stage = 'placement' if key=='third_stage' else 'after' if key in TAGS else 'recovery'
        tests = row['tests']
        check(list(tests)==(['independent','tracked'] if stage=='placement' else ['hd']),'incomplete branches')
        for m in tests.values():
            result = difference(m['estimated'],m['actual'])
            check(m['error']==result['error'] and m['dominant']==max(LABELS,key=lambda t:abs(m['error'][t]))
                  and m['rows']==m['same']['rows'] and abs(m['same']['mm']-m['actual']['mm'])<1.e-8,
                  'altered decomposition')
        groups[stage].append((row['history'],next(iter(tests.values()))))
    def stats(items):
        return dict(n=len(items),histories=len({h for h,m in items}),
             incorrect=sum(m['action']!=m['same']['action'] for h,m in items),
             row_changes=sum(m['same']['action']!=m['fixed']['action'] for h,m in items),
             largest={k:sum(m['dominant']==k for h,m in items) for k in LABELS},
             mean_absolute_mm={k:float(np.mean([abs(m['error'][k]) for h,m in items])) for k in LABELS})
    return dict(attempts=len(rows),stops=sum(map(len,groups.values())),distinct=len(histories),
                groups={k:stats(g) for k,g in groups.items()},authority=False,qualification=False,new_runs=0)


if __name__=='__main__':
    spec = plan()
    if sys.argv[1:]==['--start']:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score' and sha(OUT/'start.json')==sys.argv[2]
              and read(OUT/'start.json')==spec and not (OUT/'scores.json').exists(),'changed protocol')
        rows = {k:case(*k.split('/'),v) for k,v in spec['stop'].items()}
        report = summarize(rows,spec)
        check(plan()==spec,'changed materials')
        emit(OUT/'scores.json',rows)
        emit(OUT/'summary.json',dict(report,start=sys.argv[2],scores=sha(OUT/'scores.json')))
        print('seal',sha(OUT/'summary.json'),flush=True)
