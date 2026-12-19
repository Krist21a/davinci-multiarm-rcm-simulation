"""Independent replay of small shaft motions and feature-space capture range controls."""
from io import BytesIO
from pathlib import Path
import json
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_cross_view_directions as previous
from phase4_cross_view_directions import HOME,DATA,SLOTS,read,sha,emit,check,lock,SINGLE,DOUBLE
import phase4_shaft_range as reader
from phase4_bank_challenge import KEYS

ID = 'phase4_shaft_range_v1'
OUT = DATA/ID
PIN = 'e11c80128fa5624b12f8b715dd1aada6b5194cf43d05f9524a004c9dd3489e13'
GROUPS = (SINGLE,DOUBLE)


def plan():
    p = HOME/previous.ID
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==previous.plan() and
          sha(p/'scores.json')==read(p/'summary.json')['scores'],'changed paired source')
    return dict(id=ID,parent=PIN,radii=list(reader.RADII),shifts=list(reader.OFFSETS),keys=list(KEYS),
        cases=list(SLOTS),groups=list(GROUPS),script=sha(Path(__file__)),observer=sha(Path(reader.__file__)),
        shaft=sha(Path(reader.eye.__file__)),focal_px=float(reader.eye.F),
        design='Right metal texture. Compare the original 9 px search against a separate 24 px '
          'search on both archived batches with no changes to correlation, coverage, peak, cycle '
          'or direction checks. Include all seven real comparisons per slot and check reproduction '
          'of the original measurement. For stationary 353 to 354, shift the segmented right '
          'instrument features horizontally by 0, +/-3, 6, 9, 12, 15, 18 pixels. Count unique image '
          'pairs only. Test either input missing and either texture blank. Require every synthetic '
          'shift within 0.75 px, correct direction, no false accepted negative, no lost correct or '
          'new wrong real direction or change in signed estimate over 0.01 mm on previously usable '
          'pairs. No physical 1.5 mm efficacy inference and no controller modification.')


def one(batch,n):
    path = DATA/batch
    files = read(path/'lock.json')
    check(sha(path/'lock.json')==sha(HOME/batch/'lock.json') and
          sha(path/n/'run.json')==files[n+'/run.json'],'different physical history')
    d = read(path/n/'run.json')
    entry = d['observations']['arrival']
    a = entry['call']['result']
    check(a['observed'] and a['bound'] and a['digest']==entry['digest'],'unverified optical direction')
    buf = BytesIO()
    inputs = dict(axis=np.array(a['u'],float))
    for i,k in enumerate(KEYS):
        f = path/n/(k+'.npz')
        check(sha(f)==files[n+'/'+f.name]==d[k]['sha256'],'wrong wide frame')
        with np.load(f,allow_pickle=False) as z:
            check(z.files==['rgb','depth','valid'],'nonoptical input')
            for name in z.files:
                inputs[f'{name}_{i}'] = z[name]
    np.savez(buf,**inputs)
    proc = subprocess.run([sys.executable,'-I','-B',str(Path(reader.__file__).resolve())],input=buf.getvalue(),
                          capture_output=True,timeout=120)
    check(proc.returncode==0,proc.stderr[-1000:].decode(errors='replace'))
    result = json.loads(proc.stdout)
    check(result['images']==[d[k]['digest'] for k in KEYS] and result['u']==a['u'],'wrong frame order')
    return result


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    rows = {}
    for batch in GROUPS:
        rows[batch] = {n:one(batch,n) for n in SLOTS}
        print(batch,'ready',flush=True)
    check(spec==plan(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def validate(v):
    check(v['state']==reader.eye.direction(v['mm']) and 0.<v['ms']<1.e5,'wrong motion')
    if v['mm'] is not None:
        check(np.isfinite(v['mm']) and v['cycle_px']<=.75 and all(v[k]['coverage']>=.75 and
            v[k]['score']>=.8 for k in ('forward','reverse')),'invalid direction')


def compare(shot,original):
    check(shot['images']==original['ids'] and list(shot['results'])==['9','24'],'changed measurement')
    result = {}
    for radius,records in shot['results'].items():
        natural,artificial = [],[]
        check([(x['i'],x['j']) for x in records['real']]==list(reader.PAIRS)
              and [x['dx'] for x in records['shifted']]==list(reader.OFFSETS)
              and len(records['negatives'])==4,'missing controls')
        for v in records['negatives']:
            validate(v)
        for v,p in zip(records['real'],original['pairs'],strict=True):
            check((v['i'],v['j'])==(p['i'],p['j']),'mismatched interval')
            z = v['reading']
            validate(z)
            if radius=='9':
                check({k:x for k,x in z.items() if k!='ms'}==p['result']['right']['texture'],
                      'original texture not reproduced')
            natural.append(dict(actual_mm=p['tcp_mm'][1],state=z['state'],mm=z['mm'],ms=z['ms']))
        depth = float(np.mean(records['depth_m']))
        u = shot['u']
        check(.01<depth<.30 and abs(np.linalg.norm(u)-1.)<1.e-6,'unbound depth')
        for v in records['shifted']:
            dx = v['dx']
            z = v['reading']
            validate(z)
            expected = float(1000.*depth*dx*u[0]/reader.eye.F)
            error = None
            if z['mm'] is not None:
                uv = .5*np.subtract(z['forward']['uv'],z['reverse']['uv'])
                error = float(np.linalg.norm(uv-[dx,0.]))
            artificial.append(dict(dx=dx,expected_mm=expected,mm=z['mm'],state=z['state'],error_px=error))
        result[radius] = dict(real=natural,shifted=artificial,depth_m=depth,
                              negatives=[x['state'] for x in records['negatives']])
    return dict(pair=shot['images'][:2],results=result)


def summarize(rows):
    check(list(rows)==list(GROUPS) and all(list(paths)==list(SLOTS) for paths in rows.values()),
          'lost cohort')
    results = {}
    cases = [r for group in rows.values() for r in group.values()]
    for radius in ('9','24'):
        pairs = {}
        real = []
        for item in cases:
            a = item['results'][radius]
            key = tuple(item['pair'])
            check(len(key)==len(set(key))==2 and len(a['real'])==7 and len(a['negatives'])==4 and
                  [v['dx'] for v in a['shifted']]==list(reader.OFFSETS),'incomplete records')
            controls = {k:v for k,v in a.items() if k!='real'}
            check(pairs.setdefault(key,controls)==controls,'unequal duplicated controls')
            real.extend(a['real'])
        negatives = [v for p in pairs.values() for v in p['negatives']]
        trials = [v for p in pairs.values() for v in p['shifted']]
        check(all(v['state']==reader.eye.direction(v['mm']) for v in real+trials),'changed label')
        def accurate(v):
            return (v['error_px'] is not None and v['error_px']<=.75 and
                    v['state']==reader.eye.direction(v['expected_mm']))
        results[radius] = dict(real=len(real),correct=sum(v['state']==reader.eye.direction(v['actual_mm'])
                for v in real),missing=sum(v['mm'] is None for v in real),pairs=len(pairs),controls=len(trials),
            accurate=sum(accurate(v) for v in trials),missing_shift=sum(v['mm'] is None for v in trials),
            max_error_px=max((v['error_px'] for v in trials if v['error_px'] is not None),default=None),
            by_abs_shift={str(d):sum(accurate(v) for v in trials if abs(v['dx'])==d)
                          for d in reader.OFFSETS if d>=0},
            negatives=len(negatives),accepted=sum(v!='unresolved' for v in negatives),
            median_pair_ms=float(np.median([v['ms'] for v in real])))
    lost = wrong = changed = 0
    for item in cases:
        for a,b in zip(item['results']['9']['real'],item['results']['24']['real'],strict=True):
            check(a['actual_mm']==b['actual_mm'],'different motion')
            ref = reader.eye.direction(a['actual_mm'])
            lost += int(a['state']==ref and b['state']!=ref)
            wrong += int(b['state'] not in (ref,'unresolved') and a['state'] in (ref,'unresolved'))
            changed += int(a['mm'] is not None and (b['mm'] is None or abs(a['mm']-b['mm'])>.01))
    s = results['24']
    ready = bool(not (lost or wrong or changed or s['accepted']) and s['controls']==s['accurate']
                 and s['accurate']>results['9']['accurate'])
    return dict(results=results,lost=lost,new_wrong=wrong,changed=changed,screen_for_large_motion=ready,
                new_trials=0,authority=False,qualification=False)


def score(pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed observations')
    rows = {}
    for batch,items in read(OUT/'predictions.json').items():
        original = previous.inputs(batch)
        rows[batch] = {n:compare(v,original[n]['field']) for n,v in items.items()}
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print(s,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score LOCK')
        score(sys.argv[2])
