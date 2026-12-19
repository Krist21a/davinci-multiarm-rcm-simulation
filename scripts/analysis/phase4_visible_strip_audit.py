"""Cross-cohort comparison of jaw-relative and observed face-relative optical stations."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_visible_strip as eye
import phase4_jaw_origin_audit as old
from phase4_jaw_origin_audit import ROOT,HOME,DATA,SLOTS,read,sha,check,emit,lock,policy,parent
import phase4_exchange_error as diagnosis

ID = 'phase4_visible_strip_v1'
OUT = DATA/ID
EXTRA = 'phase4_relax_exchange_v1'
PIN = '44793480c0c71e424ec46aeeac09f24d140744e8462085e0c27af682ccb693ca'
ERRORS = 'dff3cc3b1a5fc60b6a7a2ff47b65bbacc9f4d6ccef0a7a00cb2420260dab65c8'
METHODS = ('recorded','jaw_axis','jaw_chord',*eye.METHODS)
SETS = ('active','stops','third_stage','terminal','steady','changed','bilateral','approach','placed','third')


def plan():
    p = HOME/old.ID
    q = HOME/EXTRA
    study = old.plan()
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==study and
          sha(HOME/diagnosis.ID/'summary.json')==ERRORS and
          read(HOME/diagnosis.ID/'start.json')==diagnosis.plan(),'changed baseline')
    for folder,pin in [(p,PIN),(q/'observation',diagnosis.OBS),(HOME/diagnosis.ID,ERRORS)]:
        s = read(folder/'summary.json')
        check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==s['scores'],'wrong scores')
        if 'lock' in s:
            check(sha(folder/'lock.json')==s['lock'] and sha(folder/'start.json')==
                  read(folder/'lock.json')['start'],'unsealed observations')
    extra = read(q/'observation/start.json')
    check(extra['physical']==sha(q/'lock.json') and extra['frames']==
          {k:old.schedule(read(q/'lock.json'),k) for k in SLOTS},'different exchange')
    schedule = dict(study['frames'])
    schedule[EXTRA] = extra['frames']
    for cases in schedule.values():
        for n,keys in cases.items():
            if keys:
                check(keys[:2]==['arrival','second_park'],'missing reference view')
                cases[n] = keys[:1]+keys[2:]
    paths = [Path(__file__),Path(eye.__file__),Path(diagnosis.__file__),ROOT/'scripts/learn/s1b_planes_v4.py']
    return dict(id=ID,parents=[PIN,diagnosis.OBS,ERRORS],frames=schedule,methods=list(METHODS),
        inputs={**study['inputs'],**{f.relative_to(ROOT).as_posix():sha(f) for f in paths}},
        shifts=list(old.SHIFTS),post_hoc=True,
        design='After inspecting the strip geometry in three histories, retain all twelve cohorts. '
              'Use the measured loaded anchors and optical axes. Strip every current outer estimate '
              'from the worker input. Keep original inner surface points. Compare jaw translation '
              'with new surface depth, normalized position within wall-face-metal transects, and '
              'two-depth perspective correction. No filling holes or using the phase or an earlier '
              'current image. Use current native depth at each supported ray. Measure full chord '
              'and transverse widths. Require valid measured jaw, at least three rows, original '
              '8-18 mm range, 0.12 mm band and 0.15 mm MAD. Record every refusal, two missing-depth '
              'controls per pair, both row sets, repeated physical pairs and synthetic equal shifts '
              'as in the jaw-origin screen. Report seven known stops and all third placements '
              'separately. Exclude only passive final observations from the active screen. Reject '
              'as a replacement if any active reading is missing or wrong on either row set, '
              'any class absent or any added adverse decisions on shifted cases. No actuation, '
              'no slip inference, no new trial. Keep existing vetoes and the 200 ms comparison.')


def pack(name,k,keys):
    arrays,ids = old.inputs(name,k,keys)
    out = dict(axes=arrays['axes'][1:].copy())
    for i in range(len(keys)):
        for key in eye.FIELDS:
            field = f'{key}_{i}'
            x = arrays[field]
            if i and key=='stations':
                x = x.copy()
                x[:,0] = 0.
            out[field] = x
    return out,ids


def observe(name,k,keys):
    if not keys:
        return None
    data,ids = pack(name,k,keys)
    buf = BytesIO()
    np.savez(buf,**data)
    del data
    job = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
        input=buf.getvalue(),capture_output=True,timeout=180)
    check(job.returncode==0,job.stderr[-720:].decode(errors='replace'))
    r = json.loads(job.stdout)
    check(r['images']==ids and not r['authority'] and r['negatives']==2*(len(keys)-1)
          and len(r['outputs'])==len(keys)-1,'changed observations')
    return r


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'changed design')
    rows = {}
    for name,cases in spec['frames'].items():
        values = rows[name] = {k:observe(name,k,keys) for k,keys in cases.items()}
        print(name,sum(len(t['outputs']) for t in values.values() if t),flush=True)
    check(spec==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def prior_rows():
    result = read(HOME/old.ID/'scores.json')
    result[EXTRA] = read(HOME/EXTRA/'observation/scores.json')
    return result


def grade(name,k,keys,item,baseline):
    if not keys:
        check(item is baseline is None,'unexpected frame')
        return None
    p,files,d = old.history(name,k)
    check(item['images']==baseline['images'][:1]+baseline['images'][2:]==
          [parent.record(d,t)['digest'] for t in keys]
          and sha(p/'support.npz')==files[k+'/support.npz'],'different trajectory')
    with np.load(p/'support.npz',allow_pickle=False) as archive:
        nodes = archive['nodes']
    records = []
    for tag,f,b in zip(keys[1:],item['outputs'],baseline['frames'],strict=True):
        tick = d[tag]['steps']
        delta,history = old.material(nodes,tick)
        ref = policy(delta)
        check(tick==b['tick'] and b['key']==tag and b['reference']==ref and b['history']==history,
              'different material pair')
        methods = {m:b['methods'][m] for m in METHODS[:3]}
        same = {m:b['same'][m] for m in METHODS[:3]}
        for m,x in f['methods'].items():
            methods[m] = x
            same[m] = policy(np.where(np.isin(np.arange(4,8),x['rows']),delta,np.nan))
        records.append(dict(key=tag,tick=tick,section=b['section'],history=history,methods=methods,
                       same=same,reference=ref,strips=f['strips'],ms=f['ms'],match=f['match']))
    return dict(images=item['images'],negatives=item['negatives'],frames=records)


def group(frames):
    expected = [f['reference']['action'] for f in frames]
    return dict(n=len(frames),distinct=len({f['history'] for f in frames}),
        classes={k:expected.count(k) for k in ('in_band','overstretch_veto','would_pull')},
        metrics={m:old.metrics(frames,m) for m in METHODS})


def summarize(rows,spec):
    check(list(rows)==list(spec['frames']) and list(METHODS)==spec['methods'],'changed studies')
    stops = read(HOME/diagnosis.ID/'start.json')['stop']
    sets = {k:[] for k in SETS}
    n = reached = negatives = valid = 0
    times = []
    for name,cases in rows.items():
        check(list(cases)==list(SLOTS),'missing attempts')
        stage = 'recovery' if name==EXTRA else old.GROUPS[name][0]
        for k,r in cases.items():
            keys = spec['frames'][name][k]
            if not keys:
                check(r is None,'invented observation')
                continue
            reached += 1
            check(len(r['images'])==len(set(r['images']))==len(keys)
                  and [x['key'] for x in r['frames']]==keys[1:]
                  and r['negatives']==2*(len(keys)-1),'missing observation')
            negatives += r['negatives']
            stop = stops.get(name+'/'+k)
            for f in r['frames']:
                n += 1
                check(f['section']==old.category(stage,f['key']) and f['ms']>0. and
                      list(f['methods'])==list(f['same'])==list(METHODS) and len(f['strips'])==4,
                      'different measurement')
                times.append(f['ms'])
                for m in METHODS:
                    parent.validate(f['methods'][m])
                for i,strip in enumerate(f['strips']):
                    if strip is None:
                        check(all(i+4 not in f['methods'][m]['rows'] for m in eye.METHODS[2:]),
                              'width without strip')
                        continue
                    valid += 1
                    a,b = strip['before'],strip['after']
                    check(f['match'] and a['start']<0.<a['end'] and
                          all(3<=s['support']<=5 and s['end']-s['start']>=8. for s in (a,b)) and
                          strip['ratio']==-a['start']/(a['end']-a['start']) and
                          (strip['corrected'] is None or 0.<strip['corrected']<1.),'bad strip')
                sets[f['section']].append(f)
                if f['section']!='terminal':
                    sets['active'].append(f)
                if f['key']=='third_stage':
                    sets['third_stage'].append(f)
                if stop and f['key']==stop['key']:
                    check(f['tick']==stop['tick'],'changed stop')
                    sets['stops'].append(f)
    check(len(sets['stops'])==sum(bool(t) for t in stops.values()),'missing refusal')
    sections = {k:group(frames) for k,frames in sets.items()}
    active = sections['active']
    eligible = [m for m,x in active['metrics'].items() if m in eye.METHODS and
                all(active['classes'].values()) and x['correct']==x['same']==active['n']
                and not x['new_risks'] and not x['shift_added']]
    return dict(attempts=len(rows)*len(SLOTS),reached=reached,n=n,negatives=negatives,strip_rows=valid,
                sections=sections,eligible=eligible,ms=float(np.median(times)),
                within_200_ms=sum(t<=200. for t in times),authority=False,new_trials=0,qualification=False)


def score(pin):
    spec = plan()
    check(read(OUT/'start.json')==spec and sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'changed observations')
    values = read(OUT/'predictions.json')
    base = prior_rows()
    rows = {n:{k:grade(n,k,spec['frames'][n][k],x,base[n][k]) for k,x in cases.items()}
            for n,cases in values.items()}
    report = summarize(rows,spec)
    check(read(OUT/'lock.json')==lock(OUT) and plan()==spec,'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--start']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical lock')
        score(sys.argv[2])
