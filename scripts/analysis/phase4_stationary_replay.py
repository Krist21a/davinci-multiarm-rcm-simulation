"""Paired noisy WORK images on repeated archived paths. Never sends commands."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_arc_recovery as previous
from phase4_arc_recovery import ROOT, read, sha, require, baseline, camera
from phase4_position_transfer import write, archive, legacy, native, prior, opened, physical, distance
import phase4_stationary_pair as sensor

ID = 'phase4_stationary_pair_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
REF = previous.HOME/'replay'
FRAMES = baseline.FRAMES[::2]
PAIRS = [(f'probe_{i}_0',f'probe_{i}_1') for i in range(4)]
UNITS = [(family,first,second) for family in baseline.FAMILIES for first,second in PAIRS]
RADII = (0.,.025,.0375,.05)
METHODS = ('first','second','combined')


def register(base):
    plan = read(SPEC)
    report = read(REF/'summary.json')
    require(plan['id']==ID and sha(REF/'summary.json')==plan['history'] and report['passed']
            and not report['online'] and sha(REF/'scores.json')==report['scores']
            and sha(REF/'lock.json')==report['lock'],'unsealed earlier transfer')
    original = previous.run('verify',base,base/previous.trial.ID/'replay',report['lock'])
    require(read(REF/'start.json')==original and len(original['groups'])==3
            and len(UNITS)==16 and len(FRAMES)==5,'changed history')
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(sensor.packets.__file__),
             Path(previous.__file__),Path(camera.__file__),Path(baseline.__file__),
             *[REF/(k+'.json') for k in ('start','lock','scores','summary')]]
    return dict(protocol=plan,groups=original['groups'],frames=FRAMES,units=[list(k) for k in UNITS],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def attempt(reader,images):
    reader.reset()
    begin = perf_counter_ns()
    result = {}
    try:
        averaged,noise = sensor.combine(*images)
        call = reader.read(averaged)
        result['noise'] = noise
        if call['late'] or not call['result']['bound']:
            result['issue'] = 'late' if call['late'] else 'refused'
        else:
            result.update(issue=None,result=call['result'],reader_ms=call['ms'])
    except sensor.Incompatible as exc:
        result['issue'] = str(exc)
    except (ValueError,KeyError,TypeError,EOFError,OSError,TimeoutError) as exc:
        result['issue'] = type(exc).__name__
    ms = (perf_counter_ns()-begin)*1.e-6
    if ms>200.:
        return dict(issue='late',ms=ms)
    if result['issue'] is None:
        require(result['result']['digest']==camera.work.bridge.optics.fingerprint(averaged),'wrong frame')
    return dict(result,ms=ms)


def predict(base,out):
    registration = register(base)
    out.mkdir(exist_ok=False)
    write(out/'start.json',registration)
    files = {}
    with camera.channel(*archive.constants()) as reader:
        for name in registration['groups']:
            pins = read(REF.parent.parent/name/'start.json')['sensors']
            groups = []
            for family,first,second in UNITS:
                shots = {}
                for key in FRAMES:
                    paths = [slot+'/'+key for slot in (first,second)]
                    hashes = [pins[family][p] for p in paths]
                    require(hashes[0]!=hashes[1],'identical exposure')
                    images = [native.exposure(base/name/family/(p+'.npz'),h)
                              for p,h in zip(paths,hashes,strict=True)]
                    shots[key] = dict(pins=hashes,**attempt(reader,images))
                groups.append(dict(family=family,pair=[first,second],shots=shots))
            dest = out/(name+'.json')
            write(dest,groups)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(base,out,pin):
    registration = register(base)
    lock = read(out/'lock.json')
    require(pin==sha(out/'lock.json') and lock['start']==sha(out/'start.json')
            and read(out/'start.json')==registration and list(lock['files'])==list(registration['groups'])
            and all(sha(out/(k+'.json'))==v for k,v in lock['files'].items()),'incomplete joint lock')
    return registration


def record(folder,expected):
    require(sha(folder/'run.json')==expected['run_sha256']
            and sha(folder/'result.json')==expected['result_sha256']
            and sha(folder/'support.npz')==read(folder/'result.json')['support_sha256'],'changed episode')
    log = read(folder/'run.json')
    with np.load(folder/'support.npz',allow_pickle=False) as ref:
        axes = np.stack([ref['u'],ref['v'],np.cross(ref['u'],ref['v'])])
    return folder,log,axes


def truth(data,key,pin):
    folder,log,axes = data
    jaw,tcp,nodes,side = legacy.labels(folder,log,key,pin)
    shutter = log['captures'][key]
    require(shutter['role']=='work' and jaw==('closed' if key==FRAMES[0] else 'open'),'wrong aperture')
    values = dict(cam_R=np.asarray(shutter['cam_R']),cam_t=np.asarray(shutter['cam_t']),**side)
    return tcp,nodes,axes@values['cam_R'],values


def same_scene(a,b):
    require(a.keys()==b.keys() and set(a)=={'cam_R','cam_t','q','tcp','grip','nodes','edges'},
            'incomplete state')
    return all(x.shape==b[k].shape and np.allclose(x,b[k],atol=1.e-9,rtol=0.) for k,x in a.items())


def measure(slot,key,call,instance,station):
    tcp,nodes,axes,_ = instance
    result = call['result']
    if station==0:
        check = prior.measure(slot,key,call,tcp,nodes,axes[:2],0)
        if check['correct'] and result['mode']=='measured':
            errors = {k:check[k+'_mm'] for k in ('tip','target','vector')}
            return dict(errors=errors,ok=max(errors.values())<.05)
    elif result['jaw']=='open' and result['mode']=='open':
        check = opened.measure(slot,key,call,tcp,nodes,axes[1],station,.10)
        geo = baseline.compare(result,tcp,nodes,axes,station,.10)
        return dict(errors=check['errors_mm'],visual=geo['visual'],physical=geo['physical'],
                    ok=check['passed'] and geo['visual_match'] and geo['actual_match'])
    return dict(ok=False)

def score_group(base,name,groups,singles,seen):
    old = REF.parent.parent/name
    pins = read(old/'start.json')['sensors']
    historical = read(old/'summary.json')['groups']
    rows = []
    for unit,g in zip(UNITS,groups,strict=True):
        family,first,second = unit
        require(g['family']==family and g['pair']==[first,second] and list(g['shots'])==FRAMES,
                'bad pair order')
        folder = base/name/family
        original = historical[baseline.FAMILIES.index(family)]
        episodes = {v['name']:v for v in original['episodes']}
        require(original['acquired']==sha(folder/'acquired.json') and original['passed']
                and episodes[first]['through_three_sha256']==episodes[second]['through_three_sha256']
                and {episodes[k]['actual'] for k in (first,second)}=={'PARTIAL','FULL'},'invalid pair')
        pair = [record(folder/k,episodes[k]) for k in (first,second)]
        for i,key in enumerate(FRAMES):
            call = g['shots'][key]
            require(call['pins']==[pins[family][k+'/'+key] for k in (first,second)],'wrong pair of images')
            states = [truth(data,key,h) for data,h in zip(pair,call['pins'],strict=True)]
            if i==0:
                refs = [archive.damage.DamageBaseline(data[3]['edges']) for data in states]
            labels = [physical.endpoint(ref.score(data[3]['edges'])) for ref,data in zip(refs,states,strict=True)]
            same = same_scene(states[0][3],states[1][3])
            shift = distance(1000.*(states[0][3]['tcp'][:,3]-states[1][3]['tcp'][:,3]))
            expected = (0,0,3,5,7)[i]
            valid = all(x==('FULL' if expected else 'UNCUT',expected) for x in labels)
            control = i==4
            confirmed = valid and (shift>=.10 if control else same)
            role = 'moved' if control else 'open' if i else 'closed'
            row = dict(group=name,family=family,slots=[first,second],key=key,role=role,physical_ok=confirmed,
                       same=same,shift_mm=shift,issue=call['issue'],ms=call['ms'],ok=False)
            rows.append(row)
            if control:
                row['ok'] = confirmed and call['issue'] in ('color','validity','depth') and 0<=call['ms']<=200.
                continue
            source = [singles[family+'/'+k][2*i] for k in (first,second)]
            require(all(x['key']==key and x['role']==role and x['ok'] for x in source),'changed singles')
            for tag,x in zip(METHODS[:2],source,strict=True):
                row[tag] = dict(errors=x['errors_mm'])
                if i:
                    row[tag].update(visual=x['visual'],physical=x['physical'])
            if call['issue'] is not None or not confirmed:
                continue
            result = call['result']
            require(result['digest'] not in seen and result['bound']
                    and 0.<=call['reader_ms']<=call['ms']<=200.,'bad binding')
            seen.add(result['digest'])
            station = (0,3,5,7)[i]
            checks = [measure(slot,key,call,s,station) for slot,s in zip((first,second),states,strict=True)]
            row.update(combined=checks[0],other=checks[1],noise=call['noise'],ok=all(v['ok'] for v in checks))
            if i and 'physical' in checks[0]:
                require(all(np.allclose(x['physical'],y['physical'],rtol=0.,atol=1.e-9)
                            for x,y in zip(source,checks,strict=True)),'archived target drift')
    return rows


def accuracy(items,method):
    key = 'vector' if items[0]['role']=='closed' else 'relative'
    values = [x[method]['errors'][key] for x in items if 'errors' in x.get(method,{})]
    return dict(n=len(values),missing=len(items)-len(values),maximum=max(values,default=None),
                rms=float(np.sqrt(np.mean(np.square(values)))) if values else None)


def positions(items,method,radius):
    outcomes = {}
    exceed = 0
    for size in (0.,*baseline.SHIFTS):
        counts = dict(inside=0,outside=0,false_inside=0,false_outside=0,uncertain_inside=0,
                      uncertain_outside=0,missing=0,unverified=0)
        offsets = [np.zeros(3)] if size==0. else np.vstack([np.eye(3),-np.eye(3)])*size
        for x in items:
            if not x['physical_ok']:
                counts['unverified'] += len(offsets)
                continue
            record = x.get(method,{})
            truth = np.asarray(x['second' if method=='second' else 'first']['physical'])
            value = record.get('visual')
            if value is not None and size==0.:
                exceed += int(distance(value-truth)>radius)
            for delta in offsets:
                actual = 'inside' if distance(truth-delta)<.05 else 'outside'
                estimate = None if value is None else distance(value-delta)
                result = sensor.interval(estimate,radius)
                if value is None:
                    counts['missing'] += 1
                if result=='unresolved':
                    counts['uncertain_'+actual] += 1
                elif result==actual:
                    counts[actual] += 1
                else:
                    counts['false_'+result] += 1
        outcomes[str(size)] = counts
    return dict(exceeded=exceed,counts=outcomes)


def summarize(rows):
    groups = {}
    passed = True
    for role,n in [('closed',48),('open',144),('moved',48)]:
        items = [x for x in rows if x['role']==role]
        require(len(items)==n,'missing pairs')
        total = sum(x['ok'] for x in items)
        passed &= total==n
        groups[role] = dict(n=n,ok=total,verified=sum(x['physical_ok'] for x in items),
                            timing=archive.timing([x['ms'] for x in items]))
        if role!='moved':
            groups[role]['accuracy'] = {m:accuracy(items,m) for m in METHODS}
    items = [x for x in rows if x['role']=='open']
    diagnostic = {}
    for m in METHODS:
        comparisons = diagnostic[m] = {}
        for r in RADII:
            trial = positions(items,m,r)
            ok = all(not (x['false_inside'] or x['false_outside'] or x['missing'] or x['unverified'])
                     for x in trial['counts'].values())
            trial['utility'] = bool(passed and ok and trial['counts']['0.0']['inside']>=.8*len(items))
            comparisons[str(r)] = trial
    return dict(groups=groups,diagnostic=diagnostic,measurement_passed=passed)


def score(base,out,pin):
    start = verify(base,out,pin)
    singles = read(REF/'scores.json')
    rows,seen = [],set()
    for name in start['groups']:
        part = score_group(base,name,read(out/(name+'.json')),singles[name],seen)
        rows.extend(part)
        print(name,sum(x['ok'] for x in part),'of',len(part),flush=True)
    require(len(rows)==240 and sha(out/'lock.json')==pin,'incomplete comparison')
    audit = summarize(rows)
    write(out/'scores.json',rows)
    report = dict(lock=pin,scores=sha(out/'scores.json'),digests=len(seen),**audit,posthoc=True,
                  online=False,qualification=False,closure_authority=False,new_families=0)
    write(out/'summary.json',report)
    print('summary',sha(out/'summary.json'),audit['measurement_passed'],len(seen),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.base,args.out)
    else:
        score(args.base,args.out,args.pin)
