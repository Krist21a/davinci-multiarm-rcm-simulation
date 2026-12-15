"""Chronological replay of the 176 historical off-axis exposures with two isolated readers."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_closed_sections_replay as closed
from phase4_closed_sections_replay import ROOT, read, sha, require, prior
from phase4_closed_profile_replay import archive, legacy, write
import phase4_work_sequence as optics

ID = 'phase4_work_sequence_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
CLOSED = HOME.parent/closed.ID
HISTORY = archive.PROOF/'predictions.json'
SLOTS = [f'view_{i}' for i in range(8)]
ORDER = ['000_work']
for i in range(4):
    ORDER.extend([legacy.MAIN[2*i+1],legacy.AUX[3*i],legacy.MAIN[2*i+2],
                  legacy.AUX[3*i+1],legacy.AUX[3*i+2]])
ORDER.append(legacy.MAIN[-1])


def sources():
    spec = read(SPEC)
    evidence = read(CLOSED/'summary.json')
    opened = prior.fit.opened.HOME/'precision.json'
    trial = prior.pilot.trial
    require(spec['id']==ID and sha(HISTORY)==spec['history'] and sha(opened)==spec['open']
            and read(opened)['passed'] and sha(CLOSED/'summary.json')==spec['closed']
            and evidence['passed'] and sha(CLOSED/'lock.json')==evidence['lock']
            and sha(CLOSED/'scores.json')==evidence['scores']
            and sha(CLOSED/'start.json')==read(CLOSED/'lock.json')['start']
            and closed.sources()==read(CLOSED/'start.json')['sources'],'changed optical record')
    pilot = read(trial.HOME/'summary.json')
    require(sha(trial.PLAN)==pilot['schedule'] and pilot['passed']
            and all(sha(ROOT/f)==h for f,h in read(trial.PLAN)['sources'].items()),
            'changed REVIEW optics')
    files = [SPEC,Path(__file__),Path(optics.__file__),Path(optics.packet.__file__),
             Path(optics.review.__file__),Path(closed.__file__),Path(archive.__file__),
             Path(legacy.__file__),Path(archive.damage.__file__),HISTORY,archive.PROOF/'summary.json',
             trial.PLAN,trial.HOME/'summary.json',opened,
             *[CLOSED/(k+'.json') for k in ('start','scores','lock','summary')]]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def setup(views):
    earlier = archive.setup(views)
    require(earlier==read(CLOSED/'start.json')['previous']['previous']['off_axis']
            and list(read(HISTORY))==SLOTS and [k for k in ORDER if k.endswith('work')]==archive.ORDER,
            'changed archive')
    return dict(protocol=read(SPEC),sources=sources(),archive=earlier,frames=ORDER,slots=SLOTS)


def frame(folder,key,ref):
    path = folder/(key+'.npz')
    require(sha(path)==ref[key]['sha256'],'image changed')
    rgb,depth,valid = legacy.sensor(path)
    return np.ascontiguousarray(rgb[::-1])[::-1],depth,valid


def attempt(host,role,stamp,arrays):
    if host.stopped:
        return dict(issue='blocked')
    start = perf_counter_ns()
    try:
        call = host.read(role,stamp,arrays)
    except (ValueError,KeyError,TypeError,TimeoutError,EOFError,OSError) as exc:
        return dict(issue=type(exc).__name__,ms=(perf_counter_ns()-start)*1.e-6)
    ms = (perf_counter_ns()-start)*1.e-6
    if not call['bound'] or ms>200.:
        host.stopped = True
        return dict(issue='refused' if ms<=200. else 'late',ms=ms)
    return dict(issue=None,ms=ms,call=call)


def negatives(host,folder,ref):
    first = frame(folder,'000_work',ref)
    review = frame(folder,'001_review',ref)
    x,z,valid = first
    tests = {}
    for name,role,stamp,bad in [('repeat','work',1,first),('time','review',0,review),
                                ('shape','work',1,(x[:-1],z,valid)),
                                ('opaque','work',1,(np.zeros_like(x),z,valid))]:
        host.reset()
        initial = attempt(host,'work',0,first)
        rejected = attempt(host,role,stamp,bad)
        blocked = attempt(host,'review',2,review)
        host.reset()
        fresh = attempt(host,'work',0,first)
        tests[name] = dict(first=initial['issue'],refusal=rejected['issue'],next=blocked['issue'],
                           reset=fresh['issue'])
    return tests


def predict(views,out):
    start = setup(views)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    refs = read(HISTORY)
    files = {}
    with optics.channel(*archive.constants()) as work, optics.review.channel() as review:
        host = optics.Sequence(work,review)
        for slot in SLOTS:
            host.reset()
            results = {}
            for i,key in enumerate(ORDER):
                role = key.split('_')[-1]
                inputs = frame(views/slot,key,refs[slot])
                rec = attempt(host,role,i,inputs)
                results[key] = dict(rec,sha256=refs[slot][key]['sha256'])
            path = out/(slot+'.json')
            write(path,results)
            files[slot] = sha(path)
            print('sealed',slot,flush=True)
        write(out/'negatives.json',negatives(host,views/SLOTS[0],refs[SLOTS[0]]))
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files,negatives=sha(out/'negatives.json')))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(views,out,pin):
    lock = read(out/'lock.json')
    require(sha(out/'lock.json')==pin and sha(out/'start.json')==lock['start']
            and read(out/'start.json')==setup(views) and list(lock['files'])==SLOTS
            and all(sha(out/(k+'.json'))==h for k,h in lock['files'].items())
            and sha(out/'negatives.json')==lock['negatives'],'changed calls')


def assess(views,slot,refs,calls,seen):
    path = views/slot['name']
    require(list(calls)==ORDER and sha(path/'run.json')==slot['run_sha256']
            and sha(path/'result.json')==slot['result_sha256']
            and sha(path/'support.npz')==read(path/'result.json')['support_sha256'],'bad input')
    log = read(path/'run.json')
    with np.load(path/'support.npz',allow_pickle=False) as support:
        axes = np.stack([support['u'],support['v']])
    rows,stamps = [],[]
    for key,rec in calls.items():
        role = key.split('_')[-1]
        pose = (log['aux'] if key.startswith('aux/') else log)['captures'][Path(key).name]
        stamps.append(pose['stamp'])
        require(rec['sha256']==refs[key]['sha256'],'unbound input')
        jaw,tcp,nodes,side = legacy.labels(path,log,key,rec['sha256'])
        if key=='000_work':
            baseline = archive.damage.DamageBaseline(side['edges'])
        label = baseline.score(side['edges'])
        prefix = label['prefix_rows']
        require(archive.damage.exact_endpoint(label,prefix),'unverified endpoint')
        row = dict(key=key,role=role,prefix=prefix,ms=rec.get('ms'),issue=rec['issue'],ok=False)
        rows.append(row)
        if rec['issue']:
            continue
        call = rec['call']
        obs = call['observation']
        inputs = legacy.sensor(path/(key+'.npz'))
        require(obs['digest']==optics.work.bridge.optics.fingerprint(inputs) and obs['digest'] not in seen
                and 0.<=call['reader_ms']<=call['ms']<=rec['ms']<=200. and call['bound']
                and not call['late'] and obs['bound'],'wrong image or timing')
        seen.add(obs['digest'])
        agreement = key in prior.FRAMES[1::2]
        row['agreement'] = call['agreement']
        ok = call['agreement']==agreement
        if role=='review':
            row['wall'] = obs['wall']
            row['ok'] = (ok and prefix==(0,3,5,7,9)[legacy.MAIN.index(key)//2] and obs['prefix']==prefix
                         and obs['wall']==('FULL' if prefix else 'UNCUT') and obs['head']=='unknown'
                         and obs['candidate'] is False and obs['decision']==('UNKNOWN' if prefix else 'UNCUT'))
            continue
        mode = 'measured' if key in prior.FRAMES else 'open' if jaw=='open' else 'tracking'
        row.update(mode=obs['mode'],tip_mm=archive.distance(obs['tip_m'],tcp))
        ok &= obs['mode']==mode and obs['jaw']==jaw
        if jaw=='closed':
            row['front_mm'] = archive.distance(obs['front_m'],nodes[prefix,11:13].mean(0))
        if mode=='measured':
            ok &= prefix==(0,3,5,7)[prior.FRAMES.index(key)//2] and 'distance' not in obs
            if ok:
                measured = prior.measure(slot['name'],key,dict(result=obs,ms=rec['ms']),
                                         tcp,nodes,axes@np.array(pose['cam_R']),prefix)
                ok &= measured['correct'] and not obs['landmark']['cross_checked']
                if ok:
                    row.update(target_mm=measured['target_mm'],vector_mm=measured['vector_mm'])
                    ok &= max(row[k+'_mm'] for k in ('tip','target','vector'))<.05
        else:
            ok &= obs['landmark'] is None and obs['chart'] is None
            if mode=='open' and ok:
                reading = obs['distance']
                actual = 1000.*(nodes[-1,11:13].mean(0)-tcp)
                row['vector_mm'] = float(np.linalg.norm(actual-reading['vector_mm']))
                ok &= (obs['front_m'] is None and reading['observed'] and reading['tip_m']==obs['tip_m']
                       and archive.close(1000.*np.subtract(reading['edge_m'],obs['tip_m']),reading['vector_mm'])
                       and max(row['tip_mm'],row['vector_mm'])<.05)
            else:
                ok &= 'distance' not in obs
        row['ok'] = bool(ok)
    require(np.all(np.diff(stamps)>0),'wrong sequence')
    return rows


def stats(rows):
    closed_rows = [x for x in rows if 'front_mm' in x]
    errors = {k:legacy.stats([x[k] for x in closed_rows],13) for k in ('tip_mm','front_mm')}
    modes = {k:sum(x.get('mode')==k for x in rows) for k in ('open','measured','tracking')}
    agreement = sum(x.get('agreement',False) for x in rows)
    ok = (len(rows)==22 and all(x['ok'] for x in rows) and all(x['passed'] for x in errors.values())
          and modes==dict(open=4,measured=8,tracking=5) and agreement==4
          and sum(x['role']=='review' for x in rows)==5)
    return dict(modes=modes,agreement=agreement,coarse=errors,passed=ok)


def score(views,out,pin):
    verify(views,out,pin)
    refs = read(HISTORY)
    slots = read(archive.PROOF/'summary.json')['slots']
    require([s['name'] for s in slots]==SLOTS,'missing trial')
    seen,rows,results = set(),{},{}
    for slot in slots:
        name = slot['name']
        rows[name] = assess(views,slot,refs[name],read(out/(name+'.json')),seen)
        results[name] = stats(rows[name])
        print(name,results[name]['passed'],[r['key'] for r in rows[name] if not r['ok']][:3],flush=True)
    write(out/'scores.json',rows)
    tests = read(out/'negatives.json')
    expected = dict(repeat='refused',opaque='refused',time='InvalidExposure',shape='InvalidExposure')
    checks = {k:(v['first'] is None and v['refusal']==expected[k]
                 and v['next']=='blocked' and v['reset'] is None) for k,v in tests.items()}
    times = {}
    for role in ('work','review'):
        values = [x['ms'] for items in rows.values() for x in items if x['role']==role and x['ms'] is not None]
        times[role] = archive.timing(values) if values else None
    ok = (all(v['passed'] for v in results.values()) and len(seen)==176
          and set(checks)=={'repeat','shape','time','opaque'} and all(checks.values()))
    report = dict(lock=pin,scores=sha(out/'scores.json'),slots=results,timing=times,digests=len(seen),
                  negatives=checks,passed=ok,posthoc=True,online=False,closure_authority=False,
                  qualification=False,new_families=0)
    write(out/'summary.json',report)
    print('summary',sha(out/'summary.json'),ok,len(seen),checks,times,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.views,args.out)
    else:
        score(args.views,args.out,args.pin)
