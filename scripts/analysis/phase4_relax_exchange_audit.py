"""Score four within-mount development contrasts. No input to cutters or graspers."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import phase4_jaw_origin_audit as jaw
from phase4_jaw_origin_audit import read,sha,emit,check,lock,SLOTS
import phase4_repeat_paired_audit as baseline

PREFIX = 353
VISUAL = ('reference','stage','arrival','confirm','near','verify','adjusted','settled',
          'sweep/01_arrival_narrow','sweep/01_arrival_wide','sweep/01_park_narrow','sweep/01_park_wide',
          'sweep/02_park_narrow','sweep/02_park_wide','advanced','next_confirm','next_near','open',
          'park','post','second_arrival','second_open','second_park','second_post','setup',
          'split_wide_0','staged','staged_confirm')


def prefix(exp,name,d):
    """Only samples obtained before the exchange can be identical by design."""
    def load(root):
        files = read(root/'lock.json')
        def path(k):
            p = root/name/k
            check(sha(p)==files[name+'/'+k],'changed paired evidence')
            return p
        state = read(path('run.json'))
        outcome = read(path('result.json'))
        with np.load(path('support.npz'),allow_pickle=False) as z:
            arrays = {k:z[k][:PREFIX] for k in ('nodes','tcp')}
        pictures = {tag:sha(path(tag+'.npz')) for tag in VISUAL}
        return state,outcome,arrays,pictures
    check(sha(exp.parent_run.OUT/'lock.json')==read(exp.SPEC)['physical'],'different reference batch')
    x,a,first,old = load(exp.parent_run.OUT)
    y,b,second,now = load(exp.OUT)
    check(y==d and x['second_park']['steps']==y['second_park']['steps']==PREFIX and
          all(len(v)==PREFIX for v in [*first.values(),*second.values()]),'missing paired checkpoint')
    different = [k for k in VISUAL if old[k]!=now[k]]
    flags = {k:np.array_equal(first[k],second[k]) for k in first}
    flags.update(seed=x['seed']==y['seed'],images=not different,commands=a['moves'][:13]==b['moves'][:13],
                 observation=x['hold'].keys()==y['hold'].keys() and all(
                    x['hold'][k]['reply']==y['hold'][k]['reply'] for k in x['hold']),
                 support=a['monitor'][:PREFIX]==b['monitor'][:PREFIX],
                 tracking=a['tracking'][:PREFIX]==b['tracking'][:PREFIX])
    return dict(matched=all(flags.values()),flags=flags,images=len(VISUAL),different=different,
                seed=y['seed'],steps=PREFIX)


def endpoints(r):
    rec = r['recovery']
    third = r['damage']['events'][2] if r['closures']>=3 else None
    return dict(confirmed=baseline.independent.successful_hold(rec),resumed=rec['restarted'],
                third=bool(third and third['passed'] and third['exact']),
                cut=bool(r['damage']['lost']==18 and r['damage']['exact']),verified=r['verified'])


def summarize(rows,batch):
    report = baseline.base.summarize(rows,batch)
    cfg = batch['binding']['exchange']
    root = jaw.HOME/cfg['inherit']/'recovery'
    check(sha(root/'summary.json')==cfg['recovery'] and sha(root/'scores.json')==read(root/'summary.json')['scores']
          and list(rows)==list(SLOTS),'unbound baseline')
    old = read(root/'scores.json')
    results = {}
    for name,r in rows.items():
        prev = old[name]
        p = r['prefix']
        active = r['recovery']['scenario']=='relax_large'
        check(p['matched']==all(p['flags'].values()) and p['images']==len(VISUAL) and p['steps']==PREFIX
              and p['flags']['images']==(not p['different']) and prev['recovery']['injected']!=active
              and r['recovery']['scenario']==cfg['scenarios'][list(SLOTS).index(name)],'changed assignment')
        for tag,v in r['stationary'].items():
            check(tag in ('third_confirm','fourth_confirm') and v['accepted']==r['hold'][tag]['functional']
                  and v['verified']==bool(v['accepted'] and len(v['material'])==5 and
                  all(x and x['agrees'] for x in v['material'].values()) and r['hold'][tag]['verified']
                  and r['hold'][tag.replace('_confirm','_near')]['verified']),'different repeat credit')
        a,b = (prev,r) if active else (r,prev)
        results[name] = dict(matched=p['matched'],control=endpoints(a),relaxed=endpoints(b),
                             control_stop=a['error'],relaxed_stop=b['error'])
    pairs = [v for v in results.values() if v['matched']]
    counts = {k:dict(control=sum(v['control'][k] for v in pairs),relaxed=sum(v['relaxed'][k] for v in pairs),
                     both=sum(v['control'][k] and v['relaxed'][k] for v in pairs))
              for k in endpoints(next(iter(rows.values())))}
    return dict(report,matched=len(pairs),paired=results,counts=counts,independent_trials=0,
                paired_passed=len(pairs)==4 and report['passed'] and report['active_verified']==2,
                paired_auditor=sha(Path(__file__)))


def plan(exp,pin):
    out = exp.OUT
    q = out/'recovery'
    check(exp.registration()==read(out/'registration.json') and read(out/'lock.json')==exp.seal()
          and sha(q/'lock.json')==pin and read(q/'lock.json')==exp.independent.replay.lock(q)
          and read(q/'start.json')['physical']==sha(out/'lock.json'),'unsealed execution or observations')
    files = read(out/'lock.json')
    return dict(id=exp.ID,recovery=pin,physical=sha(out/'lock.json'),observer=read(exp.SPEC)['jaw'],
                spec=sha(exp.SPEC),frames={n:jaw.schedule(files,n) for n in SLOTS})


def predict(exp,pin):
    p = exp.OUT/'observation'
    spec = plan(exp,pin)
    check(not p.exists() and not (exp.OUT/'recovery/scores.json').exists(),'previous score or reading')
    p.mkdir(exist_ok=False)
    emit(p/'start.json',spec)
    rows = {}
    with patch.object(jaw,'HOME',exp.DATA):
        for name,keys in spec['frames'].items():
            if not keys:
                rows[name] = None
                continue
            arrays,ids = jaw.inputs(exp.ID,name,keys)
            buf = BytesIO()
            np.savez(buf,**arrays)
            del arrays
            job = subprocess.run([sys.executable,'-I','-B',str(Path(jaw.eye.__file__).resolve())],
                input=buf.getvalue(),capture_output=True,timeout=180)
            check(job.returncode==0,job.stderr[-700:].decode(errors='replace'))
            r = rows[name] = json.loads(job.stdout)
            check(r['images']==ids and not r['authority'] and r['negatives']==2*(len(keys)-1)
                  and len(r['outputs'])==len(keys)-2,'unbound observations')
            del buf
    check(plan(exp,pin)==spec,'inputs changed')
    emit(p/'predictions.json',rows)
    emit(p/'lock.json',lock(p))
    print('seal',sha(p/'lock.json'),flush=True)


def verify(exp,pin):
    p = exp.OUT/'observation'
    spec = read(p/'start.json')
    check(sha(p/'lock.json')==pin and read(p/'lock.json')==lock(p)
          and spec==plan(exp,spec['recovery']),'changed optical predictions')
    return spec


def score(exp,pin):
    spec = verify(exp,pin)
    check(not (exp.OUT/'recovery/scores.json').exists(),'previous score')
    with patch.multiple(baseline,prefix=prefix,summarize=summarize):
        baseline.score(exp,spec['recovery'])


def compact(exp,rows):
    with (patch.object(jaw,'HOME',exp.HOME),
          patch.dict(jaw.GROUPS,{exp.ID:['recovery',None]},clear=True)):
        return jaw.summarize({exp.ID:rows})


def compare(exp,pin):
    p,q = exp.OUT/'observation',exp.OUT/'recovery'
    spec = verify(exp,pin)
    observed = read(p/'predictions.json')
    batch = read(exp.OUT/'registration.json')
    with patch.object(exp.bridge,'conditions',exp.conditions):
        expected = summarize(read(q/'scores.json'),batch)
    check(list(observed)==list(SLOTS) and read(q/'summary.json')==dict(expected,physical=spec['physical'],
          lock=spec['recovery'],scores=sha(q/'scores.json'),scorer=sha(Path(exp.independent.__file__)),
          timing=sha(Path(exp.independent.timing.__file__))) and not (p/'scores.json').exists(),'unverified controls')
    with (patch.object(jaw,'HOME',exp.DATA),
          patch.dict(jaw.GROUPS,{exp.ID:['recovery',None]},clear=True)):
        rows = {n:jaw.grade(exp.ID,n,observed[n],spec['frames'][n]) for n in SLOTS}
        report = jaw.summarize({exp.ID:rows})
    check(spec==verify(exp,pin),'changed study')
    emit(p/'scores.json',rows)
    emit(p/'summary.json',dict(report,lock=pin,original=sha(q/'summary.json'),scores=sha(p/'scores.json')))
    print('seal',sha(p/'summary.json'),flush=True)
