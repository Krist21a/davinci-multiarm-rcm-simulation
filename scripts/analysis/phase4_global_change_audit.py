"""Does observed jaw separation follow the whole sheet after the cut? No motor interface."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_global_change as eye
import phase4_jaw_origin_audit as prior
from phase4_jaw_origin_audit import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock
import phase4_pull_cadence as material

ID = 'phase4_global_change_v1'
OUT = DATA/ID
NEW = 'phase4_third_crossover_v1'
GROUPS = {k:v for k,v in prior.GROUPS.items() if v[0] in ('field','recovery')}
GROUPS['phase4_relax_exchange_v1'] = [
    'recovery','9739d67e4c428486544e7a755965760a065cba7f706bf6364532c0476f3c23ea']
CLASSES = dict(would_pull='inward',in_band='quiet',overstretch_veto='outward',dispersion='dispersion')


def schedule(batch,files,name):
    names = {k.split('/')[1][:-4] for k in files if k.startswith(name+'/') and k.endswith('.npz') and k.count('/')==1}
    if batch==NEW:
        pairs = [['third_park','third_fixture_wide_0'],['third_fixture','third_fixture_wide_1']]
        extra = []
    else:
        split = 'split_wide_0' in names
        w = sorted(k for k in names if k.startswith('split_wide_' if split else 'field_'))
        expected = (['split_wide_'+str(i) for i in range(len(w))] if split else
                    ['field_reference']+['field_'+str(i) for i in range(1,len(w))])
        hd = ['second_park']+sorted(k for k in names if k.startswith('recovery_'))
        check(sorted(expected)==w and len(hd)>=len(w) and hd[1:]==
              ['recovery_'+str(i) for i in range(len(hd)-1)],'missing exposure')
        pairs = [list(t) for t in zip(hd[:len(w)],expected,strict=True)]
        extra = hd[len(w):]
    check(2<=len(pairs)<=5 and all(k in names for row in pairs for k in row),'unpaired views')
    return dict(pairs=pairs,unpaired=extra)


def plan(pin=None):
    groups = GROUPS if pin is None else {NEW:['fixture',pin]}
    inputs,frames = {},{}
    for name,(tag,digest) in groups.items():
        p = HOME/name/tag
        s = read(p/'summary.json')
        files = read(p.parent/'lock.json')
        check(sha(p/'summary.json')==digest and s['physical']==sha(p.parent/'lock.json')
              and s['lock']==sha(p/'lock.json') and s['scores']==sha(p/'scores.json')
              and files['registration.json']==sha(p.parent/'registration.json') and
              (name!=NEW or s['crossover_passed']),'unsealed parent')
        inputs[name] = s['physical']
        frames[name] = {k:schedule(name,files,k) for k in SLOTS}
    sources = [Path(__file__),*(Path(m.__file__) for m in (eye,eye.jaw,eye.jaw.bank,eye.jaw.local,
               eye.shaft,prior,prior.parent,material))]
    sources.extend(ROOT/'scripts/vision'/('phase4_'+s+'.py') for s in
                   ('left_motion','shaft_range','parallax_edge','endpoint_motion','narrow_observer'))
    return dict(id=ID,parents=groups,physical=inputs,frames=frames,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        methods=list(eye.METHODS),radius=eye.RADIUS,prospective=NEW,protocol=sha(ROOT/'config/task'/(NEW+'.json')),
        design='Development only. Preserve all co-timed exposures from seven earlier series, then apply '
          'the identical code to four third-park crossover cases. Do not tune. Record HD-only epochs separately. '
          'Primary is HD left jaw change plus right wide texture, inward-positive. Compare both wide texture '
          'and both outlines. Agreement requires all three sums in the same fixed 0.12 mm band. Record '
          'missing features and disagreement. No actuation, absolute support estimate or slip inference. '
          'Grade against the median of four full chord changes from the park, and separately against the '
          'loaded sheet to test the arbitrary-zero risk. Preserve the 0.15 mm dispersion veto. Report local '
          'left and right disagreement, unique histories, unresolved, false quiet and false movement by cohort, '
          'holdout and aggregate. Retain a direction cue only if there are no false quiet or wrong direction '
          'in any cohort and all holdout pairs resolve correctly. 200 ms is a comparison only.')


def observe(batch,name,scheme):
    folder,files,d = prior.history(batch,name)
    ref = prior.parent.record(d,'arrival')
    info = ref['call']['result']
    check(info['observed'] and info['bound'] and info['digest']==ref['digest'] and ref['steps']==144,
          'different reference')
    *base,stations = prior.load(folder,files,d,'arrival')
    arrays = dict(axis=np.asarray(info['u'],float),stations=stations)
    for k,x in zip(eye.FIELDS,base,strict=True):
        arrays['ref_'+k] = x
    ids,ticks = [ref['digest']],[]
    for i,(hd,wide) in enumerate(scheme['pairs']):
        a,b = d[hd],d[wide]
        stamp = b.get('instant',b)
        check(a['steps']==stamp.get('tick',stamp.get('steps')) and a['stamp']==stamp['stamp']
              and b['serial']==i and a['steps']>(ticks[-1] if ticks else 144),'unmatched timestamps')
        ticks.append(a['steps'])
        for key,role in ((hd,'hd'),(wide,'wide')):
            p = folder/(key+'.npz')
            check(files[name+'/'+p.name]==sha(p),'changed pixels')
            with np.load(p,allow_pickle=False) as f:
                check(f.files==list(eye.FIELDS),'extra channels')
                for k in eye.FIELDS:
                    arrays[f'{role}_{i}_{k}'] = f[k]
            ids.append(d[key]['digest'])
    buf = BytesIO()
    np.savez(buf,**arrays)
    del arrays
    job = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                         input=buf.getvalue(),capture_output=True,timeout=180)
    check(job.returncode==0,job.stderr[-1000:].decode(errors='replace'))
    result = json.loads(job.stdout)
    check(result['images']==ids and not result['authority'] and len(result['observations'])==len(ticks)-1,
          'unbound optical stream')
    return dict(result,ticks=ticks,unpaired=scheme['unpaired'])


def predict(pin=None):
    setup = plan(pin)
    if pin:
        check(read(OUT/'start.json')==plan() and read(OUT/'lock.json')==lock(OUT),'changed development inputs')
    dest = OUT/'third' if pin else OUT
    dest.mkdir(exist_ok=False)
    emit(dest/'start.json',setup)
    rows = {}
    for batch,schemes in setup['frames'].items():
        rows[batch] = {name:observe(batch,name,scheme) for name,scheme in schemes.items()}
        print('observed',batch,flush=True)
    check(plan(pin)==setup,'changed sources')
    emit(dest/'predictions.json',rows)
    emit(dest/'lock.json',lock(dest))
    print('seal',sha(dest/'lock.json'),flush=True)


def grade(batch,name,raw,scheme):
    folder,files,d = prior.history(batch,name)
    path = folder/'support.npz'
    ticks = [d[hd]['steps'] for hd,_ in scheme['pairs']]
    ids = [prior.parent.record(d,'arrival')['digest']]+[d[k]['digest'] for pair in scheme['pairs'] for k in pair]
    check(sha(path)==files[name+'/'+path.name] and raw['images']==ids and not raw['authority']
          and raw['unpaired']==scheme['unpaired'] and ticks==raw['ticks']
          and ticks[0]==(463 if batch==NEW else 353),'wrong physical timeline')
    with np.load(path,allow_pickle=False) as f:
        nodes = f['nodes']
    check(nodes.shape[1:]==(14,24,3) and len(nodes)>=ticks[-1] and np.isfinite(nodes).all(),'missing material')
    loaded,origin = nodes[143],nodes[ticks[0]-1]
    frames = []
    for t,x in zip(ticks[1:],raw['observations'],strict=True):
        current = nodes[t-1]
        digest = sha256(np.stack([loaded,origin,current]).tobytes()).hexdigest()
        frames.append(dict(x,tick=t,history=digest,relative=material.spans(origin,current),
                           absolute=material.spans(loaded,current)))
    return dict(origin=ticks[0],frames=frames,unpaired=raw['unpaired'],images=ids)


def stats(rows):
    frames = [x for v in rows for x in v['frames']]
    def item(mode,method):
        truth = [CLASSES[x[mode]['full']['action']] for x in frames]
        pred = [x['results'][method] for x in frames]
        errors = [abs(v['mm']-x[mode]['full']['mm']) for v,x in zip(pred,frames,strict=True)
                  if v['mm'] is not None]
        states = [v['state'] for v in pred]
        pairs = list(zip(truth,states,strict=True))
        return dict(correct=sum(a==b for a,b in pairs),unknown=states.count('unresolved'),
            false_quiet=sum(b=='quiet' and a!='quiet' for a,b in pairs),
            false_motion=sum(a=='quiet' and b in ('inward','outward') for a,b in pairs),
            opposite=sum({a,b}=={'inward','outward'} for a,b in pairs),
            p95_mm=float(np.percentile(errors,95)) if errors else None,
            counts={a:[sum(i==j==a for i,j in pairs),truth.count(a)] for a in CLASSES.values()})
    for x in frames:
        check(list(x['results'])==list(eye.METHODS) and x['missing']==4 and x['ms']>0.,
              'failed feature control')
        for k,v in x['results'].items():
            check(eye.direction(v['mm'])==v['state'],'changed optical grade')
            if k!='agreement':
                expected = None if None in v['sides'] else sum(v['sides'])
                check(expected==v['mm'],'inconsistent sum')
        values = [x['results'][m]['mm'] for m in eye.METHODS[:-1]]
        bounds = [min(values),max(values)] if None not in values else None
        agreed = bounds is not None and len({eye.direction(v) for v in values})==1
        check(x['results']['agreement']['bounds']==bounds and
              x['results']['agreement']['mm']==(float(np.median(values)) if agreed else None),
              'changed agreement')
    metrics = {}
    for mode in ('relative','absolute'):
        metrics[mode] = {k:item(mode,k) for k in eye.METHODS}
        metrics[mode]['local_disagrees'] = {k:sum(x[mode][k]['action']!=x[mode]['full']['action'] for x in frames)
                                            for k in ('left','right')}
    return dict(slots=len(rows),comparisons=len(frames),unique=len({x['history'] for x in frames}),
        negatives=sum(x['missing'] for x in frames),within_200_ms=sum(x['ms']<=200. for x in frames),
        hd_only=sum(len(v['unpaired']) for v in rows),origin_changes_class=sum(
            x['relative']['full']['action']!=x['absolute']['full']['action'] for x in frames),**metrics)


def summarize(rows):
    check(list(rows)==[*GROUPS,NEW] and all(list(cases)==list(SLOTS) for cases in rows.values()),'missing cohort')
    groups = {k:stats(list(v.values())) for k,v in rows.items()}
    all_rows = [item for v in rows.values() for item in v.values()]
    total = stats(all_rows)
    viable = [m for m in eye.METHODS if
              all(not any(g['relative'][m][k] for k in ('false_quiet','opposite','false_motion')) for g in groups.values())
              and groups[NEW]['relative'][m]['correct']==groups[NEW]['comparisons']==4]
    return dict(groups=groups,total=total,direction_candidates=viable,authority=False,qualification=False,
                autonomous_completions=0)


def score(early,third):
    rows = {}
    for dest,pin in ((OUT,early),(OUT/'third',third)):
        cfg = read(dest/'start.json')
        expected = plan() if dest==OUT else plan(cfg['parents'][NEW][1])
        check(sha(dest/'lock.json')==pin and read(dest/'lock.json')==lock(dest) and cfg==expected
              and not (OUT/'scores.json').exists(),'unsealed visual predictions')
        data = read(dest/'predictions.json')
        check(list(data)==list(cfg['frames']),'wrong inputs')
        for batch,scenes in data.items():
            rows[batch] = {k:grade(batch,k,r,cfg['frames'][batch][k]) for k,r in scenes.items()}
    report = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'third/lock.json')==lock(OUT/'third'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=early,third=third,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--history',action='store_true')
    mode.add_argument('--third')
    mode.add_argument('--score',nargs=2)
    args = parser.parse_args()
    if args.score:
        score(*args.score)
    else:
        predict(args.third)
