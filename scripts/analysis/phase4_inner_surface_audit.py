"""Matched attribution of measured depth on raw optical inner rays. No control role."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_inner_surface as eye
import phase4_visible_strip_audit as prior
from phase4_visible_strip_audit import ROOT,HOME,DATA,SLOTS,read,sha,check,emit,lock,policy,parent,old,diagnosis

ID = 'phase4_inner_surface_v1'
OUT = DATA/ID
PIN = '7a68ef109a171d2fbb52ae307eca41dada7550ec4c09f1f7313eccdc63d42cbd'
CADENCE = '00365d0334945e8adc01b2ba06c23732fcf86e3baaee7d56c6ac7b283d9e8e2f'
METHODS = ('recorded',*eye.METHODS)
SETS = ('active','stops','after_stops','third_stage','terminal',*old.CATEGORIES[:-1])


def plan():
    p = HOME/prior.ID
    summary = read(p/'summary.json')
    previous = prior.plan()
    check(sha(p/'summary.json')==PIN and summary['scores']==sha(p/'scores.json') and
          summary['lock']==sha(p/'lock.json') and read(p/'start.json')==previous and
          sha(HOME/'phase4_pull_cadence_v1/summary.json')==CADENCE,'different baseline')
    paths = [Path(__file__),Path(eye.__file__),Path(prior.__file__)]
    return dict(id=ID,parents=[PIN,CADENCE],frames=previous['frames'],methods=list(METHODS),
        shifts=list(old.SHIFTS),post_hoc=True,
        inputs={**previous['inputs'],**{f.relative_to(ROOT).as_posix():sha(f) for f in paths}},
        design='Fixed-ray retrospective diagnostics on all 12 cohorts, with the seven known stops '
               'and three post-third stops reported separately. Optical inputs only. Retain the '
               'recorded decision as system comparator. Optical ablation reconstructs the direct '
               'station chord before cross-branch decisions with centre depth required on both '
               'frames. Do not restore any missing coordinates. Keep outer XYZ, inner sightlines '
               'and row identities unchanged across ablations. Use the eroded central connected '
               'face in the original angular radius. Compare inverse-depth plane and quadratic. '
               'Compare the same fits for a midsurface ray translated to the illuminated face '
               'using only the loaded rim half-thickness and measured normal. Reject inconsistent '
               'projection >0.5 pixels. Require 3 rows, 8-18 mm chord, original MAD and band. '
               'Blank either depth. After optical sealing, use actual nodes only to measure inner '
               'axial change error and gauge decisions. Report paired common rows as well as '
               'each method separately. For a post-third diagnostic improvement require lower '
               'common-row axial MAE and chord MAE, all post-third decisions correct on full '
               'and used row sets and no increase in missing observations or added shifted risks '
               'against the recorded controller. Full substitution requires all original active '
               'classes, complete correct decisions on both row sets and no added risks on real '
               'or shifted samples. Shifts are arithmetic checks. Report passive terminal views, '
               'repeated physical states and timings separately. No motion or qualification.')


def pack(name,k,keys):
    arrays,ids = old.inputs(name,k,keys)
    arrays['axes'] = arrays['axes'][1:].copy()
    return arrays,ids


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


def grade(name,k,keys,item,baseline):
    if not keys:
        check(item is baseline is None,'unexpected frame')
        return None
    p,files,d = old.history(name,k)
    check(item['images']==baseline['images']==[parent.record(d,t)['digest'] for t in keys]
          and sha(p/'support.npz')==files[k+'/support.npz'] and not item['authority'],'different trajectory')
    with np.load(p/'support.npz',allow_pickle=False) as archive:
        nodes = archive['nodes']
    station = read(HOME/name/'registration.json')['station']
    rotation,_ = diagnosis.depth.prior.previous.work.sensor.validate_camera(station)
    records = []
    for tag,f,b in zip(keys[1:],item['outputs'],baseline['frames'],strict=True):
        tick = d[tag]['steps']
        delta,history = old.material(nodes,tick)
        ref = policy(delta)
        check(tick==b['tick'] and b['key']==tag and b['reference']==ref and b['history']==history,
              'different material pair')
        actual = 1000.*(nodes[tick-1,4:8,14]-nodes[143,4:8,14])@rotation[:,2]
        methods = dict(recorded=b['methods']['recorded'],**f['methods'])
        same = dict(recorded=b['same']['recorded'])
        for m,x in f['methods'].items():
            same[m] = policy(np.where(np.isin(np.arange(4,8),x['rows']),delta,np.nan))
        records.append(dict(key=tag,tick=tick,section=b['section'],history=history,methods=methods,
                       same=same,reference=ref,dz_mm=actual.tolist(),ms=f['ms']))
    return dict(images=item['images'],negatives=item['negatives'],setup_ms=item['setup_ms'],frames=records)


def paired(frames,m):
    errs = {k:[] for k in ('original','new')}
    chords = {k:[] for k in errs}
    for f in frames:
        base,x = [f['methods'][t] for t in ('optical',m)]
        for i,truth in enumerate(f['dz_mm']):
            if all(i+4 in s['rows'] for s in (base,x)):
                for label,s in zip(errs,(base,x),strict=True):
                    errs[label].append(abs(s['dz_mm'][i]-truth))
        if all(s['mm'] is not None for s in (base,x,f['reference'])):
            for label,s in zip(chords,(base,x),strict=True):
                chords[label].append(abs(s['mm']-f['reference']['mm']))
    def table(v):
        return dict(n=len(v['new']),**{label:float(np.mean(xs)) if xs else None for label,xs in v.items()})
    return dict(axial=table(errs),chord=table(chords))


def group(frames):
    expected = [f['reference']['action'] for f in frames]
    return dict(n=len(frames),distinct=len({f['history'] for f in frames}),
        classes={k:expected.count(k) for k in ('in_band','overstretch_veto','would_pull')},
        metrics={m:old.metrics(frames,m) for m in METHODS},paired={m:paired(frames,m) for m in eye.METHODS})


def advances(section,m):
    x = section['metrics'][m]
    return (section['n']>0 and x['correct']==x['same']==section['n']
            and not x['new_risks'] and not x['shift_added'] and
            all(p['n'] and p['new']<p['original'] for p in section['paired'][m].values()))


def summarize(rows,spec):
    check(list(rows)==list(spec['frames']) and list(METHODS)==spec['methods'],'changed studies')
    stops = read(HOME/diagnosis.ID/'start.json')['stop']
    sets = {k:[] for k in SETS}
    n = reached = negatives = 0
    times,setup = [],[]
    for name,cases in rows.items():
        check(list(cases)==list(SLOTS),'missing attempts')
        stage = 'recovery' if name==prior.EXTRA else old.GROUPS[name][0]
        for k,r in cases.items():
            keys = spec['frames'][name][k]
            if not keys:
                check(r is None,'invented observation')
                continue
            reached += 1
            check(len(r['images'])==len(set(r['images']))==len(keys)
                  and [x['key'] for x in r['frames']]==keys[1:] and r['setup_ms']>0.
                  and r['negatives']==2*(len(keys)-1),'missing observation')
            negatives += r['negatives']
            setup.append(r['setup_ms'])
            stop = stops.get(name+'/'+k)
            for f in r['frames']:
                n += 1
                check(f['section']==old.category(stage,f['key']) and f['ms']>0. and
                      list(f['methods'])==list(f['same'])==list(METHODS)
                      and len(f['dz_mm'])==4 and np.isfinite(f['dz_mm']).all(),'different measurement')
                times.append(f['ms'])
                for m in eye.METHODS:
                    v = f['methods'][m]
                    parent.validate(v)
                    check(len(v['dz_mm'])==4 and all(v['dz_mm'][i-4] is not None and
                          np.isfinite(v['dz_mm'][i-4]) for i in v['rows']),'absent depth')
                    check(all(a is None or b is not None for a,b in
                              zip(v['dz_mm'],f['methods']['optical']['dz_mm'],strict=True)),'invented point')
                sets[f['section']].append(f)
                if f['section']!='terminal':
                    sets['active'].append(f)
                if f['key']=='third_stage':
                    sets['third_stage'].append(f)
                if stop and f['key']==stop['key']:
                    check(f['tick']==stop['tick'],'changed stop')
                    sets['stops'].append(f)
                    if f['section']=='third':
                        sets['after_stops'].append(f)
    check(len(sets['stops'])==7 and len(sets['after_stops'])==3,'missing refusal')
    sections = {k:group(frames) for k,frames in sets.items()}
    active = sections['active']
    eligible = [m for m,x in active['metrics'].items() if m in eye.METHODS and
                all(active['classes'].values()) and x['correct']==x['same']==active['n']
                and not x['new_risks'] and not x['shift_added']]
    return dict(attempts=len(rows)*len(SLOTS),reached=reached,n=n,negatives=negatives,sections=sections,
                advances=[m for m in eye.METHODS[1:] if advances(sections['third'],m)],eligible=eligible,
                setup_ms=float(np.median(setup)),ms=float(np.median(times)),
                within_200_ms=sum(t<=200. for t in times),authority=False,new_trials=0,qualification=False)


def score(pin):
    spec = plan()
    check(read(OUT/'start.json')==spec and sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'changed observations')
    values = read(OUT/'predictions.json')
    base = read(HOME/prior.ID/'scores.json')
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
