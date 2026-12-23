"""Evaluate a right instrument measurement independently of the control and support verdict."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_right_profile as eye
import phase4_bilateral_inward_audit as archive
import run_phase4_optical_bursts_v4 as trial
from phase4_optical_bursts_audit import HOME,ROOT,DATA,SLOTS,read,sha,emit,check,lock,wide,spans

ID = 'phase4_right_profile_v1'
OUT = DATA/ID
PIN = 'fb0a624662e9e284b70f3bfab7fa347087d2e0dee8f79be4386cdcca55cf9cbd'
BASE = 'phase4_rim_return_v1'
CAL = HOME/'phase4_uneven_views_v1/audit/start.json'
PINS = {archive.ID:'9f717f389a01932dff05eea5c53c4f9e63c969a249c3eff953db4ab905cdd77a',
        'phase4_inward_transfer_v2':'f685d9313231e4e0f36bbf325fccccb2b07ac9a74e32a5604c11ff48214e5738'}
GROUPS = ('historical','returns','online','transfer','v4_repeat','v4_new')
METHODS = ('texture','scaled','contour')


def plan():
    check(sha(trial.SPEC)==PIN==trial.PIN and
          sha(CAL)=='a9f2506e06c0802f01aac973dda8d424c60357be244e790df216b6930d55c7fc'
          and sha(HOME/BASE/'lock.json')==read(CAL)['baseline']==sha(DATA/BASE/'lock.json')
          and archive.reader.calibration()[0]==read(CAL)['calibration']['gains'],'changed calibration')
    for g,h in PINS.items():
        p = DATA/g
        check(sha(p/'summary.json')==h==sha(HOME/g/'summary.json') and
              sha(p/'lock.json')==read(p/'summary.json')['lock'] and read(p/'lock.json')==lock(p),
              'different record')
    files = [Path(__file__),trial.SPEC,CAL,archive.reader.SPEC,*(Path(m.__file__) for m in
             (eye,eye.shaft,archive,archive.reader,archive.reader.native,archive.teeth.history.prior,
              wide,trial)),ROOT/'scripts/analysis/phase4_pull_cadence.py']
    return dict(id=ID,parents=PINS,protocol=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                groups=list(GROUPS),methods=list(METHODS),bands=[list(x) for x in eye.BANDS],
                authority=False,qualification=False,independent_trials=0,
                design='Optical estimate of right tool displacement relative to the second park. '
                'A V3 slot was inspected while selecting the two 80-column strips. Retain the same '
                'four 1.5 mm optical calibration pairs. Exclude all repeated calibration wide pairs. '
                'Report all other paired inputs including repeated images, and the first appearance '
                'of every new wide pair. Keep all missing predictions. Compare raw wide texture, '
                'existing scaled texture and four signed contour shifts. Require lower MAE and no '
                'greater maximum absolute error than both references, no loss of coverage, and '
                'no error above 0.12 mm among distinct noncalibration views. Report held-out V4 '
                'pairs separately. As a falsification test add the native left reading, count '
                'false quiet when each jaw and their sum lie inside +/-0.12 mm but any of the '
                'three material spans disagrees. Never use that proxy to confirm, grant or restart.')


def keys(g,n):
    files = read(HOME/g/'lock.json') if g!=trial.ID else read(trial.OUT/'lock.json')
    p = DATA/g/n
    check(sha(p/'run.json')==files[n+'/run.json'],'different run')
    d = read(p/'run.json')
    return p,files,d


def right(p,files,d,j,digest):
    suffix = ('split_wide_'+str(j) if p.name+'/split_wide_0.npz' in files else
              'field_'+str(j) if j else 'field_reference')
    hd = 'second_park' if not j else 'recovery_'+str(j-1)
    if j==5 and suffix=='field_5' and suffix not in d:
        suffix = 'final_wide'
        check(d[suffix]['hd']==hd and d[suffix]['paired_digest']==d[hd]['digest'],'unpaired last exposure')
    a,b = d[hd],d[suffix]
    at = b.get('instant',b)
    check(at.get('tick',at.get('steps'))==a['steps'] and at['stamp']==a['stamp'] and
          b['serial']==j and b['digest']==digest,'unmatched wide exposure')
    image = wide.load(p,files,suffix)
    check(trial.task.camera.optics.fingerprint(image)==digest,'changed photons')
    return eye.profile(image)


def calibrate():
    pairs = read(CAL)['calibration']['images']
    values = []
    for n,ids in zip(SLOTS,pairs,strict=True):
        p,f,d = keys(BASE,n)
        a,b = [right(p,f,d,j,h) for j,h in enumerate((ids[2],ids[4]))]
        values.append(eye.shifts(a,b))
    return dict(images=[[x[2],x[4]] for x in pairs],pixels=values,gains=eye.calibrate(values))


def register(pin):
    check(pin==PIN and not (trial.REPORT/'lock.json').exists(),'late registration')
    cfg = plan()
    scale = calibrate()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',dict(cfg,scale=scale))
    print('seal',sha(OUT/'start.json'),flush=True)


def source():
    for x in read(DATA/archive.ID/'predictions.json')['records']:
        if len(x['images'])!=5:
            continue
        group = {'history':'historical','prior_after':'returns','after':'returns'}.get(x['cohort'],'online')
        yield (group,x['group'],x['slot'],x['tick'],x['images'],x['native']['mm'],
               x['channels']['wide_texture']['sides'][1])
    for x in read(DATA/'phase4_inward_transfer_v2/predictions.json')['records']:
        for r in x['occurrences']:
            yield ('transfer',r['group'],r['slot'],r['tick'],x['images'],x['native']['mm'],
                   x['channels']['wide_texture']['sides'][1])


def fresh():
    data = read(trial.REPORT/'predictions.json')
    for n,o in data.items():
        if not o:
            continue
        p,f,d = keys(trial.ID,n)
        axis = d['observations']['arrival']['call']['result']['u']
        def surface(key,h):
            pix,digest = archive.teeth.history.prior.frame(p,f,key)
            check(h==digest==d[key]['digest'],'changed texture')
            return archive.reader.native.surface((*pix,pix[1]>0.))
        ids = o['images']
        park = surface('second_park',ids[1])
        for i,item in enumerate(o['observations']):
            k = 'recovery_'+str(i)
            pair = ids[:3]+ids[3+2*i:5+2*i]
            left = archive.reader.native.measure(park,surface(k,pair[3]),axis)['mm']
            if i<2:
                channels = o['allocation']['samples'][i]['channels']
                check(left==o['allocation']['patches'][i]['mm'],'different native reference')
            else:
                channels = o['gates'][i-1]['view']['measurements']
            check(item['images']==[pair[0],pair[3]],'different observation')
            yield 'v4',trial.ID,n,d[k]['steps'],pair,left,channels['wide_texture']['sides'][1]


def evidence(stream,scale):
    known = {tuple(x) for x in scale['images']}
    cache = {}
    keys_at = None
    k = read(CAL)['calibration']['gains']['wide_texture'][1]
    rows = []
    for group,g,n,t,ids,left,raw in stream:
        pair = ids[2],ids[4]
        if pair in known:
            continue
        if keys_at!=(g,n):
            p,f,d = keys(g,n)
            keys_at = g,n
        matches = [i for i in range(8) if d.get('recovery_'+str(i),{}).get('steps')==t]
        check(len(matches)==1 and d['recovery_'+str(matches[0])]['digest']==ids[3] and
              ids[1]==d['second_park']['digest'],'incorrect camera pair')
        unique = pair not in cache
        if unique:
            first = right(p,f,d,0,pair[0])
            last = right(p,f,d,matches[0]+1,pair[1])
            cache[pair] = eye.shifts(first,last)
        px = cache[pair]
        result = eye.estimate(px,scale['gains'])
        if group=='v4':
            group = 'v4_new' if unique else 'v4_repeat'
        estimates = dict(texture=raw,scaled=None if raw is None else raw*k,contour=result['mm'])
        rows.append(dict(group=g,slot=n,tick=t,cohort=group,pair=list(pair),unique=unique,
                         left=left,pixels=px,result=result,estimates=estimates))
    return rows


def verify():
    check(dict(plan(),scale=calibrate())==read(OUT/'start.json') and
          read(trial.REPORT/'lock.json')==lock(trial.REPORT)
          and read(trial.REPORT/'start.json')['spec']==PIN and
          sha(trial.OUT/'lock.json')==read(trial.REPORT/'start.json')['physical'],'different optical source')
    return sha(trial.REPORT/'lock.json')


def predict(pin):
    check(verify()==pin and not (trial.REPORT/'scores.json').exists(),'unblinded prediction')
    new = list(fresh())
    rows = evidence([*source(),*new],read(OUT/'start.json')['scale'])
    check(verify()==pin and not (trial.REPORT/'scores.json').exists(),'different seal')
    emit(OUT/'predictions.json',dict(witness=pin,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    truth = []
    previous = None
    for r in rows:
        g,n,t = r['group'],r['slot'],r['tick']
        if previous!=(g,n):
            path = DATA/g/n/'support.npz'
            check(sha(path)==read(HOME/g/'lock.json')[n+'/support.npz'],'changed physical input')
            with np.load(path,allow_pickle=False) as f:
                x,tcp,u = f['nodes'],f['tcp'],f['u']
            previous = (g,n)
        check(t>353 and abs(np.linalg.norm(u)-1.)<1.e-6,'invalid park')
        right = float(1000.*(tcp[352,1,:,3]-tcp[t-1,1,:,3])@u)
        state = sha256(x[[143,352,t-1]].tobytes()).hexdigest()
        truth.append(dict(right=right,state=state,labels=[v['action'] for v in spans(x[143],x[t-1]).values()]))
    return truth


def report(pairs):
    counts = {}
    for method in METHODS:
        errors = []
        quiet = wrong = 0
        for r,y in pairs:
            v = r['estimates'][method]
            if v is None:
                continue
            errors.append(abs(y['right']-v))
            a = r['left']
            if a is not None and max(abs(a),abs(v),abs(a+v))<=.12:
                quiet += 1
                wrong += int(y['labels']!=['in_band']*3)
        counts[method] = dict(valid=len(errors),mae=float(np.mean(errors)) if errors else None,
                          maximum=max(errors,default=None),quiet=quiet,false_quiet=wrong)
    return dict(n=len(pairs),states=len({v['state'] for r,v in pairs}),results=counts)


def summarize(rows,truth,scale):
    seen = set()
    calibration = {tuple(v) for v in scale['images']}
    check(scale['gains']==eye.calibrate(scale['pixels']),'wrong optical scale')
    groups = {k:[] for k in GROUPS}
    groups['distinct'] = []
    factor = archive.reader.calibration()[0]['wide_texture'][1]
    for r,y in zip(rows,truth,strict=True):
        x = tuple(r['pair'])
        e = r['estimates']
        check(x not in calibration and r['unique']==(x not in seen) and len(set(x))==2 and
              list(e)==list(METHODS) and r['result']==eye.estimate(r['pixels'],scale['gains'])
              and e['contour']==r['result']['mm'] and e['scaled']==(
                  None if e['texture'] is None else e['texture']*factor)
              and len(y['labels'])==3 and np.isfinite(y['right']),'unverified comparison')
        seen.add(x)
        groups[r['cohort']].append((r,y))
        if r['unique']:
            groups['distinct'].append((r,y))
    counts = {k:report(v) for k,v in groups.items()}
    a,b,c = counts['distinct']['results'].values()
    ok = c['valid']>0 and c['maximum']<=.12 and all(
         c['valid']>=z['valid'] and c['mae']<z['mae'] and c['maximum']<=z['maximum'] for z in (a,b))
    return dict(results=counts,screen=ok,authority=False,qualification=False,independent_trials=0)


def score(pin):
    raw = read(OUT/'predictions.json')
    p = HOME/trial.ID/'audit'
    s = read(p/'summary.json')
    def validate():
        check(verify()==raw['witness']==s['lock'] and pin==sha(OUT/'lock.json') and
              lock(OUT)==read(OUT/'lock.json') and sha(p/'summary.json')==sha(trial.REPORT/'summary.json')
              and sha(p/'scores.json')==s['scores']==sha(trial.REPORT/'scores.json') and
              s['verified']==4 and not (OUT/'scores.json').exists(),'unverified or repeated')
    validate()
    truth = grade(raw['rows'])
    result = summarize(raw['rows'],truth,read(OUT/'start.json')['scale'])
    validate()
    emit(OUT/'scores.json',dict(raw,truth=truth))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json'),verification=sha(p/'summary.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    operations = {'--register':register,'--predict':predict,'--score':score}
    check(len(sys.argv)==3 and sys.argv[1] in operations,'expected input seal')
    operations[sys.argv[1]](sys.argv[2])
