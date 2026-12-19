"""Compare continuous and cut-bank interpolation on synchronized optical inputs only."""
from pathlib import Path
import json
import subprocess
import sys
from hashlib import sha256

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn')]
import phase4_bank_strain as eye
import phase4_split_span as geom
from phase4_split_span import HOME,DATA,SLOTS,read,emit,sha,check,SINGLE,DOUBLE,CURRENT,OLDER,WIDTH
from phase4_cross_view_directions import lock
import run_phase4_bank_stress_v1 as exp

ID = 'phase4_bank_strain_v2'
OUT = DATA/ID
LARGE = 'phase4_split_recovery_v1'
PINS = dict(geom.PINS,phase4_split_recovery_v1='f6f73e2eb8f0c54213a1ce8c5564cddf547b2e8d7617ec4e62d6717584a15cac')
GROUPS = (*PINS,exp.ID)
STAGES = {k:'views' if k==LARGE else 'field' for k in GROUPS}


def plan():
    paths = [Path(__file__),Path(eye.__file__),Path(geom.__file__),Path(geom.span.__file__),
             Path(geom.span.geometry.__file__),Path(exp.__file__),exp.SPEC]
    for group,pin in PINS.items():
        q = HOME/group/STAGES[group]
        check(sha(q/'summary.json')==pin and read(q/'summary.json')['lock']==sha(q/'lock.json')
              and read(q/'summary.json')['physical']==sha(q.parent/'lock.json'),'changed optical source')
    check(sha(HOME/OLDER/'summary.json')==geom.studies.PINS[OLDER] and sha(exp.SPEC)==exp.PIN,
          'changed parent')
    return dict(id=ID,sources={p.relative_to(exp.ROOT).as_posix():sha(p) for p in paths},
        pins=PINS,bank=geom.studies.PINS[OLDER],challenge=exp.ID,slots=list(SLOTS),
        columns=geom.PAIRS,rows=geom.ROWS,models=list(eye.MODELS),fraction=eye.FRACTION,
        design='Exploratory after a contact stop, before inspecting the new physical labels. '
            'Compare direct lip, continuous affine, piecewise affine and equal-weight mixed '
            'displacements at nominal optical gauges. Use the observed HD left jaw, right shaft '
            'and both lips. Positive means narrower. Estimate the left and right changes since '
            'the stationary reference independently. Only the left gauge has an absolute optical '
            'anchor. Treat the spread between alternatives as a consistency diagnostic, not a '
            'confidence interval. Report actual coverage and abstentions. For the three prior small '
            'motion studies and new stress fixture use 354 as reference and the next three paired '
            'views when available. For active bilateral recovery use the parked 353 frame and '
            '24 px range. No extrapolation to the unpaired last HD. Reject incomplete inputs. '
            'Use all old histories for development. Retain failed and truncated new trials and '
            'grade observed frames separately. Report joint action accuracy, missed vetoes, '
            'false normal, false pull, average absolute error by side and interval coverage. '
            'No control authority. Require complete new trajectories, all three true classes, no '
            'new false clear or missed veto vs lip, all absolute decisions correct, and lower '
            'errors on both local spans than lip for consideration.')


def sealed(path,pin):
    check(sha(path/'lock.json')==pin and read(path/'lock.json')==lock(path),'unsealed optical data')
    return read(path/'predictions.json')


def optical(group,pin):
    q = DATA/group/STAGES[group]
    if group==exp.ID:
        check(not (q/'scores.json').exists(),'new group already scored')
    else:
        check(pin==sha(HOME/group/STAGES[group]/'lock.json'),'changed historical outputs')
    records = sealed(q,pin)
    check(list(records)==list(SLOTS) and read(q/'start.json')['physical']==sha(q.parent/'lock.json'),
          'unbound physical archive')
    if group==SINGLE:
        extra = sealed(DATA/OLDER,sha(HOME/OLDER/'lock.json'))[SINGLE]
        for name,d in records.items():
            d['bank'] = extra[name]
    return records


def changes(a,b):
    def diff(x,y):
        return y-x if eye.finite(x) and eye.finite(y) else None
    return dict(jaw=diff(a['jaw'],b['jaw']),
                **{k:diff(a['change'][k+'_mm'],b['change'][k+'_mm']) for k in ('left','right')})


def sample(record,large):
    w = record['wide']
    if large:
        h = record['hd']
        wide = w['images']
        pairs = {(p['i'],p['j']):p['readings'][1]['mm'] for p in w['results']['24']['pairs']}
        first = dict(jaw=0.,change=dict(left_mm=0.,right_mm=0.))
        start = h['initial']['chord']
        initial = 0
    else:
        h = record['bank']
        wide = [a['digest'] for a in w['images']]
        pairs = {(p['i'],p['j']):p['result']['right']['texture']['mm'] for p in w['pairs']}
        if len(wide)<2:
            check(not record['hd'],'unexpected HD')
            return []
        # Match the full RGB/depth/validity digest, not the two-channel support worker's digest.
        full = [x['reply']['current']['transverse']['ids'] for x in record['hd'].values()]
        check(h and full==[[h['images'][0],k] for k in h['images'][2:]],'different HD history')
        first = h['steps'][0]
        start = first['widths'][WIDTH]
        initial = 1
    check(len(wide)<=5 and len(h['steps'])>=len(wide)-1 and len(h['images'])==len(h['steps'])+2
          and len(set(wide+h['images']))==len(wide)+len(h['images']),'reused image')
    results = []
    for j in range(initial+1,len(wide)):
        now = h['steps'][j-1]
        a = dict(changes(first,now),shaft=pairs[initial,j],anchor=start['mm'],mad=start['mad'])
        proc = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
             input=json.dumps(a,allow_nan=False).encode(),capture_output=True,timeout=30)
        check(proc.returncode==0,proc.stderr[-400:].decode(errors='replace'))
        value = json.loads(proc.stdout)
        check(value==eye.estimate(a),'different isolated result')
        results.append(dict(i=initial,j=j,ids=[wide[initial],wide[j],h['images'][initial+1],h['images'][j+1]],
                            inputs=a,result=value))
    return results


def predict(pin):
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'wrong plan')
    predictions = {}
    for group in GROUPS:
        source = pin if group==exp.ID else sha(HOME/group/STAGES[group]/'lock.json')
        records = optical(group,source)
        rows = {name:sample(v,group==LARGE) for name,v in records.items()}
        predictions[group] = dict(source=source,rows=rows)
        print(group,[len(r) for r in rows.values()],flush=True)
    check(spec==plan(),'changed optical program')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(group,data,challenge):
    root = DATA/group
    part = STAGES[group]
    q = HOME/group/part
    expected = challenge if group==exp.ID else PINS[group]
    report = read(q/'summary.json')
    check(sha(q/'summary.json')==expected and report['scores']==sha(q/'scores.json')
          and report['physical']==sha(root/'lock.json')==sha(q.parent/'lock.json')
          and data['source']==report['lock']==sha(q/'lock.json'),'different scored source')
    raw = read(root/'lock.json')
    scored = read(q/'scores.json')
    rows = {}
    for name,measurements in data['rows'].items():
        for k in ('support.npz','run.json'):
            check(sha(root/name/k)==raw[name+'/'+k],'changed physical data')
        d = read(root/name/'run.json')
        f = scored[name]
        if group==LARGE:
            ticks = f['ticks']
            complete = f['proof']['matched']
            keys = exp.study.KEYS
            origin = 0
        else:
            ticks = [r['tick'] for r in f['field']['shots']]
            complete = f['verified']
            keys = exp.live.KEYS
            origin = 1
        check([x['j'] for x in measurements]==list(range(origin+1,len(ticks)))
              and all(x['i']==origin for x in measurements),'missing measured frame')
        with np.load(root/name/'support.npz',allow_pickle=False) as z:
            nodes = z['nodes']
        def ids(i):
            h = d['second_park'] if i==0 else d['recovery_'+str(i-1)]
            w = d[keys[i]]
            check(ticks[i]==h['steps']==w['instant']['tick'] and h['stamp']==w['instant']['stamp'],
                  'unpaired observations')
            return [w['digest'],h['digest']]
        samples = []
        for x in measurements:
            i,j = x['i'],x['j']
            a,b = ids(i),ids(j)
            check(x['ids']==[a[0],b[0],a[1],b[1]] and eye.estimate(x['inputs'])==x['result'],
                  'changed measurement or timestamps')
            start,end = ticks[i],ticks[j]
            frames = nodes[[143,start-1,end-1]]
            change = {s:geom.span.measure(frames[1],frames[2],geom.ROWS,k) for s,k in geom.PAIRS.items()}
            absolute = geom.span.measure(frames[0],frames[2],geom.ROWS,geom.PAIRS['left'])
            samples.append(dict(x,first=start,last=end,history=sha256(frames.tobytes()).hexdigest(),
                                change=change,absolute=absolute))
        rows[name] = dict(complete=complete,ticks=ticks,samples=samples)
    return rows


def compare(samples,method):
    errors = {}
    for s in eye.SIDES:
        residuals = [x['result']['models'][method]['change'][s]-x['change'][s]['mm'] for x in samples
                     if x['result']['models'][method]['change'][s] is not None]
        errors[s] = dict(measured=len(residuals),mae_mm=float(np.mean(np.abs(residuals))) if residuals else None,
                         bias_mm=float(np.mean(residuals)) if residuals else None)
    def action(x,k):
        return x['result']['models'][k]['action']
    def risks(x,k):
        reported,expected = action(x,k),x['absolute']['action']
        return (reported=='in_band' and expected!='in_band',
                reported=='would_pull' and expected!='would_pull',
                expected=='overstretch_veto' and reported in ('would_pull','in_band'))
    issues = [risks(x,method) for x in samples]
    return dict(errors=errors,n=len(samples),
        correct=sum(action(x,method)==x['absolute']['action'] for x in samples),
        missing=sum(action(x,method) in ('missing','dispersion') for x in samples),
        false_normal=sum(a for a,b,c in issues),false_pull=sum(b for a,b,c in issues),
        missed_veto=sum(c for a,b,c in issues),
        additional=sum(any(a and not b for a,b in zip(v,risks(x,'lip'),strict=True))
                       for x,v in zip(samples,issues,strict=True)))


def summarize(rows):
    check(list(rows)==list(GROUPS),'wrong group order')
    def group(samples):
        covered = {}
        for side in eye.SIDES:
            pairs = [(x['result']['bounds'][side],x['change'][side]['mm']) for x in samples]
            covered[side] = sum(bool(p and p[0]<=mm<=p[1]) for p,mm in pairs)
        return dict(n=len(samples),unique=len({v['history'] for v in samples}),
            bounds_cover=covered,agree=sum(v['result']['agreement']!='unresolved' for v in samples),
            agree_correct=sum(v['result']['agreement']==v['absolute']['action'] for v in samples),
            actual={s:sum(v['absolute']['action']==s for v in samples)
                    for s in ('in_band','overstretch_veto','would_pull')},
            methods={k:compare(samples,k) for k in eye.MODELS})
    all_samples,by_group = [],{}
    for k,cases in rows.items():
        check(list(cases)==list(SLOTS),'missing slot')
        samples = []
        for r in cases.values():
            base = int(k!=LARGE)
            check([s['last'] for s in r['samples']]==r['ticks'][base+1:] and all(
                  s['first']==r['ticks'][base] and s['result']==eye.estimate(s['inputs'])
                  and len(s['history'])==64 for s in r['samples']),'incomplete observation set')
            samples.extend(r['samples'])
        by_group[k] = dict(group(samples),complete=sum(r['complete'] for r in cases.values()))
        if k!=exp.ID:
            all_samples.extend(samples)
    development = group(all_samples)
    new = by_group[exp.ID]
    def improved(g,k):
        entry,base = [g['methods'][key] for key in (k,'lip')]
        return entry['correct']==g['n'] and not entry['additional'] and all(
            entry['errors'][s]['measured']==base['errors'][s]['measured']==g['n'] and
            entry['errors'][s]['mae_mm']<base['errors'][s]['mae_mm'] for s in ('left','right'))
    ready = {k:bool(new['complete']==4 and new['n']==12 and all(new['actual'].values())
                 and improved(new,k) and improved(development,k)) for k in eye.MODELS[1:]}
    return dict(development=development,by_group=by_group,consider=ready,authority=False,qualification=False)


def score(pin,challenge):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed observations')
    data = read(OUT/'predictions.json')
    rows = {g:grade(g,d,challenge) for g,d in data.items()}
    summary = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),challenge=challenge))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--start']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif len(sys.argv)==3 and sys.argv[1]=='--predict':
        predict(sys.argv[2])
    else:
        check(len(sys.argv)==4 and sys.argv[1]=='--score','expected prediction and fixture receipts')
        score(*sys.argv[2:])
