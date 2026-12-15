"""Ordered optical, joint-only and mechanical audits for extra return-to-WORK images."""
import argparse
from pathlib import Path

import numpy as np

import phase4_optical_reach_replay as reach
from phase4_optical_reach_replay import ROOT,read,require,sha,write,seq,archive,legacy,history,projection
import run_phase4_return_view as capture
import phase4_return_sequence as fresh

HOME = ROOT/'validation/task'/capture.ID
SPEC = ROOT/'config/learn'/(capture.ID+'.json')
DATA = capture.DATA/capture.ID
PRIOR = capture.DATA/history.ID
VIEWS = capture.VIEWS
LIGHT = DATA/'optical'
JOINTS = DATA/'reach'
NEW = [f'return/{i:03}_work' for i in range(4)]
ORDER = list(seq.ORDER)
for i,key in enumerate(NEW):
    ORDER.insert(6*i+2,key)


def verify_history(pin):
    spec = read(SPEC)
    require(spec['id']==capture.ID and sha(capture.SPEC)==spec['source']
            and sha(Path(capture.__file__))==spec['capture']
            and sha(history.HOME/'summary.json')==sha(PRIOR/'summary.json')==spec['parent']
            and sha(reach.HOME/'summary.json')==spec['prior'] and not read(reach.HOME/'summary.json')['passed']
            and sha(DATA/'finish.json')==pin,'wrong history')
    previous = reach.setup(VIEWS,PRIOR)
    done = read(DATA/'finish.json')
    start = read(DATA/'start.json')
    require(list(done['matched'])==seq.SLOTS and sha(DATA/'start.json')==done['start']
            and start['protocol']==read(capture.SPEC) and
            sha(DATA/'registration.json')==sha(VIEWS/'registration.json')==start['protocol']['prior']
            and all(sha(ROOT/k)==v for k,v in start['sources'].items()),'unverified experiment')
    for slot,p in done['matched'].items():
        folder,old = DATA/slot,VIEWS/slot
        check = read(folder/'matched.json')
        require(p==sha(folder/'matched.json') and check['name']==slot and len(check['originals'])==44
                and sha(folder/'run.json')==check['run'] and sha(folder/'result.json')==check['result']
                and sha(old/'run.json')==check['reference'],'unbound repeat')
        log = read(folder/'run.json')
        capture.validate_logs(log,read(old/'run.json'))
        for path,digest in check['originals'].items():
            require((old/path).resolve().is_relative_to(old) and sha(old/path)==digest,'changed original')
        for key,meta in log['return']['captures'].items():
            require(sha(folder/'return'/(key+'.npz'))==meta['sha256']
                    and sha(folder/'return/scoring'/(key+'.npz'))==log['return']['scoring_sidecars'][key]['sha256'],
                    'changed return image')
    files = [SPEC,Path(__file__),Path(fresh.__file__),Path(seq.__file__),Path(history.camera.__file__),
             Path(reach.__file__),Path(projection.__file__),Path(capture.__file__),reach.HOME/'scores.json']
    require(sha(reach.HOME/'scores.json')==read(reach.HOME/'summary.json')['scores'],'changed baseline')
    return dict(protocol=spec,finish=pin,previous=previous,order=ORDER,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def lock(folder,files,**extra):
    write(folder/'lock.json',dict(start=sha(folder/'start.json'),files=files,**extra))
    print(folder.name,sha(folder/'lock.json'),flush=True)


def verify(folder,pin):
    seal = read(folder/'lock.json')
    require(sha(folder/'lock.json')==pin and sha(folder/'start.json')==seal['start']
            and list(seal['files'])==seq.SLOTS and
            all(sha(folder/(s+'.json'))==h for s,h in seal['files'].items()),'changed predictions')
    if folder==LIGHT:
        require(sha(folder/'negatives.json')==seal['negatives'],'changed probes')
    return read(folder/'start.json')


def source(log,key):
    group = log[key.split('/')[0]] if '/' in key else log
    return group['captures'][Path(key).name]


def predict(pin):
    start = verify_history(pin)
    LIGHT.mkdir(exist_ok=False)
    write(LIGHT/'start.json',start)
    files = {}
    with history.camera.channel(*archive.constants()) as work,seq.optics.review.channel() as review:
        host = fresh.ReturnSequence(work,review)
        for slot in seq.SLOTS:
            log = read(DATA/slot/'run.json')
            host.reset()
            calls = {}
            for i,key in enumerate(ORDER):
                role = 'return' if key in NEW else key.split('_')[-1]
                ref = source(log,key)
                folder = (DATA if role=='return' else VIEWS)/slot
                raw = seq.frame(folder,key,{key:ref})
                rec = seq.attempt(host,role,i,raw)
                calls[key] = dict(rec,sha256=ref['sha256'])
            path = LIGHT/(slot+'.json')
            write(path,calls)
            files[slot] = sha(path)
            print('sealed',slot,flush=True)
        tests = seq.negatives(host,VIEWS/seq.SLOTS[0],read(seq.HISTORY)[seq.SLOTS[0]])
        write(LIGHT/'negatives.json',tests)
    lock(LIGHT,files,negatives=sha(LIGHT/'negatives.json'))


def registered(pin):
    start = verify(LIGHT,pin)
    require(verify_history(start['finish'])==start,'changed source or calibration')


def project(pin):
    registered(pin)
    JOINTS.mkdir(exist_ok=False)
    write(JOINTS/'start.json',dict(optical=pin))
    config = reach.constants()
    files = {}
    for slot in seq.SLOTS:
        pictures = read(LIGHT/(slot+'.json'))
        log = read(DATA/slot/'run.json')['return']
        results = {}
        for key in NEW:
            rec = pictures[key]
            row = results[key] = dict(sha256=rec['sha256'])
            if rec['issue']:
                row['issue'] = rec['issue']
                continue
            try:
                require(rec['call']['matched_return'] and not rec['call']['agreement'],'missing new reading')
                measurement = projection.visible(rec['call'])
                q = reach.joint(DATA/slot/'return',log,Path(key).name,rec['sha256'])
                row['joints'] = q.tolist()
                row['estimate'] = projection.project(*config,q,measurement)
            except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
                row['issue'] = str(exc)
        path = JOINTS/(slot+'.json')
        write(path,results)
        files[slot] = sha(path)
    lock(JOINTS,files)


def verify_both(pin):
    plan = verify(JOINTS,pin)
    registered(plan['optical'])
    return plan['optical']


def original_agreement(rows,reference):
    for a,b in zip(rows,reference,strict=True):
        require(a['key']==b['key'],'wrong original')
        if not a['ok']:
            continue
        for k in ('role','prefix','agreement','mode','wall'):
            a['ok'] &= a.get(k)==b.get(k)
        for k in ('tip_mm','front_mm','target_mm','vector_mm'):
            if k in b:
                a['ok'] &= k in a and abs(a[k]-b[k])<=1.e-7


def assess(slot,config,pictures,observed,predictions,old,seen):
    name = slot['name']
    folder = DATA/name
    log = read(folder/'run.json')
    orig = VIEWS/name
    with np.load(orig/'support.npz',allow_pickle=False) as f:
        u,v = f['u'],f['v']
    basis = projection.orthogonal([u,v,np.cross(u,v)])
    require(list(pictures)==ORDER and list(predictions)==NEW and
            np.all(np.diff([source(log,k)['stamp'] for k in ORDER])>0.),'wrong timeline')
    _,_,_,state = legacy.labels(orig,log,'000_work',pictures['000_work']['sha256'])
    damage = archive.damage.DamageBaseline(state['edges'])
    rows = []
    for i,key in enumerate(NEW):
        park,review,_,stage,opened = ORDER[6*i:6*i+5]
        p = (0,3,5,7)[i]
        row = dict(slot=name,key=key,station=(3,5,7,9)[i],ok=False)
        rows.append(row)
        rec,pred = pictures[key],predictions[key]
        before = old[2*i]
        require(rec['sha256']==pred['sha256']==source(log,key)['sha256'] and before['key']==park,
                'unbound return view')
        row.update(previous_mm=before['error_mm'],previous_ok=before['ok'],ms=rec.get('ms'))
        if rec['issue'] or 'issue' in pred:
            row['issue'] = rec['issue'] or pred['issue']
            continue
        call = rec['call']
        obs = call['observation']
        inputs = legacy.sensor(folder/(key+'.npz'))
        require(obs['digest']==seq.optics.work.bridge.optics.fingerprint(inputs) and obs['digest'] not in seen
                and call['matched_return'] and not call['agreement'] and 0.<=call['reader_ms']<=call['ms']
                <=rec['ms']<=200. and not call['late'] and call['bound'] and obs['bound'],'bad return evidence')
        seen.add(obs['digest'])
        jaw,tcp,nodes,side = legacy.labels(folder/'return',log['return'],Path(key).name,rec['sha256'])
        parked = legacy.labels(orig,log,park,pictures[park]['sha256'])[3]
        after = legacy.labels(orig,log,stage,pictures[stage]['sha256'])[3]
        same = jaw=='closed' and np.allclose(side['q'],parked['q'],atol=1.e-6,rtol=0.)
        require(archive.damage.exact_endpoint(damage.score(side['edges']),p),'unexpected physical progress')
        measurement = seq.prior.measure(name,key,dict(result=obs,ms=rec['ms']),tcp,nodes,
                                        basis[:2]@np.array(source(log,key)['cam_R']),p)
        estimate = reach.assess(*config,dict(pred,key=key),side,after,basis,i,False)
        agreement = all(observed[k]['ok'] and observed[k]['prefix']==p for k in (park,review,stage,opened))
        good = (same and agreement and measurement['correct'] and obs['mode']=='measured'
                and max(measurement[k+'_mm'] for k in ('tip','target','vector'))<.05 and estimate['ok'])
        row.update(measurement=measurement,estimate=estimate,same_joints=bool(same),agreement=agreement,
                   ok=bool(good))
    return rows


def summarize(data,tests):
    require(list(data['originals'])==seq.SLOTS and
            [(x['slot'],x['key']) for x in data['new']]==[(s,k) for s in seq.SLOTS for k in NEW],
            'incomplete returns')
    previous = {s:seq.stats(v) for s,v in data['originals'].items()}
    expected = dict(repeat='refused',opaque='refused',time='InvalidExposure',shape='InvalidExposure')
    checks = {k:(v['first'] is None and v['refusal']==expected[k] and v['next']=='blocked'
                 and v['reset'] is None) for k,v in tests.items()}
    rows = data['new']
    compared = [x for x in rows if 'estimate' in x]
    times = [x['ms'] for x in rows if x['ms'] is not None]
    n = sum(x['ok'] for x in rows)
    better = sum(x['estimate']['error_mm']<x['previous_mm'] for x in compared)
    ok = (n==32 and data['digests']==208 and all(x['passed'] for x in previous.values())
          and set(checks)==set(expected) and all(checks.values()))
    return dict(original=previous,negatives=checks,matched=len(compared),ok=n,improved=better,
                previous_misses=sum(not x['previous_ok'] for x in rows),
                maximum_mm=max((x['estimate']['error_mm'] for x in compared),default=None),
                timing=archive.timing(times) if times else None,passed=ok)


def score(pin):
    light = verify_both(pin)
    config = reach.constants()
    refs = read(seq.HISTORY)
    earlier = read(history.HOME/'scores.json')['frames']
    old = read(reach.HOME/'scores.json')
    closed = history.index(history.PARENTS['closed'])
    opened = history.index(history.PARENTS['open'])
    seen,originals,rows = set(),{},[]
    for item in read(archive.PROOF/'summary.json')['slots']:
        name = item['name']
        calls = read(LIGHT/(name+'.json'))
        original = {k:r for k,r in calls.items() if k in seq.ORDER}
        old_rows = originals[name] = seq.assess(VIEWS,item,refs[name],original,seen)
        history.check_single(VIEWS/name,name,original,old_rows,closed,opened)
        original_agreement(old_rows,earlier[name])
        observed = {x['key']:x for x in old_rows}
        estimates = read(JOINTS/(name+'.json'))
        group = assess(item,config,calls,observed,estimates,old[name],seen)
        rows.extend(group)
        print(name,sum(x['ok'] for x in old_rows),sum(x['ok'] for x in group),flush=True)
    data = dict(originals=originals,new=rows,digests=len(seen))
    report = summarize(data,read(LIGHT/'negatives.json'))
    require(verify_both(pin)==light,'changed evidence')
    write(JOINTS/'scores.json',data)
    write(JOINTS/'summary.json',dict(optical=light,lock=pin,scores=sha(JOINTS/'scores.json'),
                                    **report,qualification=False,online=False,closure_authority=False,
                                    new_families=0))
    print('summary',sha(JOINTS/'summary.json'),report['passed'],report['ok'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(predict=predict,project=project,score=score)[args.action](args.pin)
