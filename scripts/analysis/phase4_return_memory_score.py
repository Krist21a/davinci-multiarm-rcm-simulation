"""Open physics only after sealing independent optical streams. No controller entry points."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_return_memory_audit as study
import phase4_support_refusal as refusal
import phase4_hold_adjacent as adjacent
import phase4_return_isolated as isolated
from phase4_return_memory_audit import (ROOT,HOME,DATA,read,check,sha,emit,lock,SLOTS,OUT,eye,dual,
                                        LARGE,HISTORY,PAIRED,run,shaft,live)
from phase4_pull_cadence import spans


def lips(x,u,j,arms):
    check(352<j<len(x) and abs(np.linalg.norm(u)-1.)<1.e-7,'invalid material basis')
    delta = x[j,4:8]-x[352,4:8]
    moves = [float(1000.*sign*np.median(delta[:,column]@u)) for sign,column in ((1,11),(-1,12))]
    return [v-q for v,q in zip(moves,arms,strict=True)]


def grade(seq,truth):
    prefix = []
    result = []
    for x,y in zip(seq,truth,strict=True):
        prefix.append(x['sides'])
        answers = eye.observe(prefix,x['local'],x['frozen'])
        check(not x['authority'] and x['negatives']==4 and all(x[k]==v for k,v in answers.items())
              and x['tick']==y['tick'] and x['images']==y['images'] and len(set(x['images']))==5
              and len(y['arms'])==2 and np.isfinite(y['arms']).all(),'unpaired optical stream')
        if 'edge' in x:
            check(x['edge']==eye.edge(x['change'],x['sides']),'changed edge calculation')
        a,b = y['relative']['full'],y['loaded']
        target = dual.LABEL[a['action']]
        reference = (target=='quiet' and set(b)=={'left','right','full'}
                     and all(t['action']=='in_band' for t in b.values())
                     and all(abs(v)<=.12 for v in y['arms']))
        check(y.get('reference',reference)==reference and set(b)=={'left','right','full'},
              'reference mismatch')
        row = dict(answers,tick=x['tick'],images=x['images'],arms=y['arms'],target=target,
                   reference=reference,mm=a['mm'],history=y['history'],loaded={k:v['mm'] for k,v in b.items()})
        if 'edge' in x:
            row.update(tag=x['tag'],edge=x['edge'],read_ms=x['read_ms'],local=x['local'],
                       relative_lips=y['relative_lips'])
        if 'stop' in y:
            row['stop'] = y['stop']
        result.append(row)
    return result


def stats(seq):
    normal = sum(v['reference'] for v in seq)
    checks = {}
    labels = {}
    for k in eye.METHODS:
        obs = [v['labels'][k] for v in seq]
        labels[k] = dict(correct=sum(a==b['target'] for a,b in zip(obs,seq,strict=True)),
             unknown=obs.count(eye.UNKNOWN),false_quiet=sum(a=='quiet' and b['target']!='quiet'
                for a,b in zip(obs,seq,strict=True)),false_motion=sum(a in ('inward','outward')
                and b['target']=='quiet' for a,b in zip(obs,seq,strict=True)))
    for k in eye.TESTS:
        ok = [v for v in seq if v['tests'][k]]
        true = sum(x['reference'] for x in ok)
        checks[k] = dict(true=true,false=len(ok)-true,missed=normal-true)
    timed = [x['read_ms'] for x in seq if 'read_ms' in x]
    edge = {}
    for i,side in enumerate(('left','right')):
        residual = [abs(x['edge']['relative'][i]-x['relative_lips'][i]) for x in seq
                    if 'edge' in x and x['edge']['relative'][i] is not None]
        edge[side] = dict(n=len(residual),missing=len(timed)-len(residual),
            median_mm=float(np.median(residual)) if residual else None,
            max_mm=max(residual,default=None))
    return dict(n=len(seq),normal=normal,edge=edge,unique_images=len({tuple(v['images']) for v in seq}),
                unique_geometry=len({v['history'] for v in seq}),width=labels,tests=checks,
                timed=len(timed),within_200_ms=sum(v<=200. for v in timed),negative_controls=4*len(seq))


def flatten(rows,groups):
    return [x for name in groups for seq in rows[name].values() for x in seq]


def refusals():
    """Describe existing stops, counting the four later reproductions only once."""
    seen = {}
    repeats = []
    parents = {}
    for g in ('phase4_split_recovery_v1','phase4_relax_exchange_v1',LARGE):
        p = HOME/g/'recovery'
        pin = study.PINS[LARGE+'/recovery'] if g==LARGE else shaft.past.GROUPS[g][1]
        info = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'scores.json')==info['scores'] and
              info['physical']==sha(DATA/g/'lock.json')==sha(p.parent/'lock.json'),'unbound stop')
        parents[g] = pin
        files = read(DATA/g/'lock.json')
        cases = read(p/'scores.json')
        check(list(cases)==list(SLOTS),'missing recovery case')
        for n,r in cases.items():
            if r['verified']:
                continue
            d = read(dual.evidence(DATA/g/n,files,'run.json'))
            err = r['error']
            if err.startswith('support refused at '):
                tag = err.split()[-1]
                event = d['cycles']['2']['hold'][tag]
            else:
                tag = d['recovery']['observed'][-1]
                event = d[tag]['event']
            digest = d[tag]['digest']
            frame = dual.image(DATA/g/n,files,tag,digest)
            crop = adjacent.source.select(frame[:2],adjacent.source.axes(adjacent.CHOICE))
            check(adjacent.source.sensor.optics.fingerprint(crop)==event['ids'][-1],
                  'unpaired support refusal')
            item = dict(case=n,stage=tag,tick=d[tag]['steps'],original=err,**refusal.describe(event))
            if g==LARGE:
                check(digest in seen and seen[digest]==dict(item,group=seen[digest]['group']),
                      'different replay of refusal')
                repeats.append(digest)
            else:
                check(digest not in seen,'duplicate initial stop')
                seen[digest] = dict(item,group=g)
    check(len(seen)==7 and len(set(repeats))==len(repeats)==4,'incomplete rejection history')
    causes = [v['cause'] for v in seen.values()]
    return dict(cases=seen,reproductions=repeats,parents=parents,
                counts={k:causes.count(k) for k in sorted(set(causes))},authority=False)


def prior(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==study.plan(),'unknown visual seal')
    for k in study.PINS:
        check(sha(HOME/k/'scores.json')==read(HOME/k/'summary.json')['scores'],'different reference')
    data = read(OUT/'predictions.json')['series']
    balance = read(shaft.BALANCE/'scores.json')
    past = read(HOME/shaft.past.ID/'scores.json')
    large = read(HOME/LARGE/'dual/scores.json')
    terminals = read(HOME/LARGE/'recovery/scores.json')
    check(list(data)==list(HISTORY),'missing comparison')
    rows = {}
    for g,batch in data.items():
        results = rows[g] = {}
        check(list(batch)==list(SLOTS),'different population')
        for n,seq in batch.items():
            truth = []
            if g==LARGE:
                d,nodes,tcp,u = trace(g,n)
                for x,v,z in zip(seq,large[n]['rows'],balance[g][n],strict=True):
                    check(v['images']==z['views'] and v['tag']==x['tag'] and v['inward_mm']==z['arms']
                          and v['geometry']==z['history'] and v['tick']==z['tick'],'changed context')
                    ids = [d['observations']['arrival']['digest'],d['second_park']['digest'],
                           d['split_wide_0']['digest'],*v['images']]
                    j = v['tick']-1
                    check(sha256(nodes[[143,352,j]].tobytes()).hexdigest()==z['history']
                          and np.allclose(1000.*((tcp[j,:,:,3]-tcp[352,:,:,3])@u)*[1.,-1.],
                                          z['arms'],atol=1.e-8,rtol=0.),'different material or arms')
                    truth.append(dict(images=ids,tick=v['tick'],relative=v['relative'],loaded=v['loaded'],
                        relative_lips=lips(nodes,u,j,z['arms']),
                        arms=z['arms'],reference=z['reference'],history=z['history']))
                truth[-1]['stop'] = terminals[n]['error']
            else:
                record = past[g][n]
                ids = record['images']
                for j,(v,z) in enumerate(zip(record['frames'],balance[g][n],strict=True)):
                    check(v['history']==z['history'] and z['tick']==v['tick']
                          and z['views']==ids[3+j*2:5+j*2],'different reference image')
                    truth.append(dict(images=ids[:3]+z['views'],tick=v['tick'],relative=v['relative'],
                        loaded=v['absolute'],arms=z['arms'],reference=z['reference'],history=z['history']))
            results[n] = grade(seq,truth)
    a,b = flatten(rows,shaft.GROUPS),flatten(rows,[LARGE])
    check(len(a)==104 and len(b)==23,'incomplete development population')
    return rows,dict(history=stats(a),large=stats(b),terminals=stats([v[-1] for v in rows[LARGE].values()]))


def trace(group,n):
    p = isolated.ROOT/group if group in PAIRED else DATA/group
    files = read(p/'lock.json')
    folder = p/n
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        x,tcp,u = (f[k] for k in ('nodes','tcp','u'))
    check(len(x)==len(tcp) and x.shape[1:]==(14,24,3) and tcp.shape[1:]==(2,3,4)
          and np.isfinite(x).all() and np.isfinite(tcp).all() and abs(np.linalg.norm(u)-1.)<1.e-7,
          'missing or invalid trajectory')
    return d,x,tcp,u


def trajectory(group,n,observations,receipt):
    d,x,t,u = trace(group,n)
    record = receipt['field']
    names = list(live.HD_KEYS[:4])
    check(receipt['verified'] and receipt['closures']==2 and len(x)==383 and not d['cycles']
          and record['complete'] and record['matched_hd'] and record['motion']['verified']==14
          and record['prefix']==dict(images=28,identical=28,physical=True,matched=True)
          and record['motion']['order']==list(run.orders(group)[SLOTS.index(n)]) and
          [r['tag'] for r in observations]==names and [r['tick'] for r in observations]==list(live.TICKS[1:]),
          'incomplete approach or continued cutting')
    truth = []
    for i,(h,w) in enumerate(zip(names,live.KEYS[1:],strict=True)):
        j = live.TICKS[i+1]-1
        ids = [d['observations']['arrival']['digest'],d['second_park']['digest'],d[live.KEYS[0]]['digest'],
               d[h]['digest'],d[w]['digest']]
        a = record['bank'][i]
        check(a['tick']==j+1 and a['key']==h and observations[i]['change']==a['change'] and
              record['ids'][i+1]==ids[4] and record['hd'][i]['digest']==ids[3],
              'unreproduced cut edge')
        actual = (1000.*((t[j,:,:,3]-t[352,:,:,3])@u)*[1.,-1.]).tolist()
        change = spans(x[352],x[j])
        loaded = spans(x[143],x[j])
        check(all(abs(loaded[k]['mm']-a['loaded_spans'][q]['mm'])<1.e-7
              for k,q in (('left','left'),('right','right'),('full','outer'))),'chord mismatch')
        history = sha256(x[[143,352,j]].tobytes()).hexdigest()
        truth.append(dict(images=ids,tick=j+1,relative=change,loaded=loaded,history=history,arms=actual,
                          relative_lips=lips(x,u,j,actual)))
    result = grade(observations,truth)
    endpoint = t[381,:,:,3]
    return result,dict(before=sha256(x[:354].tobytes()+t[:354].tobytes()+u.tobytes()).hexdigest(),
                       origin=sha256(x[351:353].tobytes()+t[352].tobytes()).hexdigest(),
                       xyz=endpoint.tolist(),complete=receipt['verified'],events=record['motion']['verified'],
                       deep=min(p[a]['second_mm'] for p in record['deep_trace'] for a in ('psm1','psm3')),
                       drift=max(p[a]['drift_mm'] for p in record['deep_trace'] for a in ('psm1','psm3')))


def paired(rows,proof):
    cfg = read(run.SPEC)
    def detect(x):
        return x['flags'][1] in ('outward','both') and x['flags'][0]=='none'
    pairs = {}
    for i,n in enumerate(SLOTS):
        record = {cfg['paired'][j][i]:rows[g][n] for j,g in enumerate(PAIRED)}
        a,b = (proof[g][n] for g in PAIRED)
        for v in (a,b):
            check(v['complete'] and v['events']==14 and v['deep']>=2.5 and 0.<=v['drift']<.15,
                  'different contact or movement')
        check(a['origin']==b['origin'] and a['before']==b['before'] and
              record['direct'][0]['images']==record['reversed'][0]['images'] and
              record['direct'][0]['history']==record['reversed'][0]['history'] and
              all([x['tick'] for x in seq]==list(live.TICKS[1:]) for seq in record.values()),
              'different pair start or time base')
        direct,rev = (record[k][-1] for k in ('direct','reversed'))
        separation = (1000.*np.linalg.norm(np.subtract(a['xyz'],b['xyz']),axis=1)).tolist()
        valid = max(separation)<=.01 and all(np.allclose(x['arms'],[0.,.10],rtol=0.,atol=.01)
                                              for x in (direct,rev))
        def difference(x,y):
            return None if x is None or y is None else y-x
        delta = {k:difference(direct['edge'][k][1],rev['edge'][k][1]) for k in ('lips','relative')}
        delta['material'] = rev['relative_lips'][1]-direct['relative_lips'][1]
        pairs[n] = dict(matched=bool(valid),distance_mm=separation,origin=a['origin'],
            distinct=direct['images'][3:]!=rev['images'][3:],recognized=[not detect(direct) and
            direct['flags']==['none','none'],detect(rev)],right_delta=delta,
            width_mm=[x['mm'] for x in (direct,rev)],target=[x['target'] for x in (direct,rev)],
            optical=[x['labels'] for x in (direct,rev)],tests=[x['tests'] for x in (direct,rev)])
    return pairs


def summarize(rows,proof):
    check(list(rows)==[*HISTORY,*PAIRED] and list(proof)==list(PAIRED)
          and all(list(x)==list(SLOTS) for x in (*rows.values(),*proof.values())),'different series')
    for table in rows.values():
        for seq in table.values():
            prefix = []
            for x in seq:
                prefix.append(x['sides'])
                labels,tests = x['labels'],x['tests']
                check(not x['authority'] and x['flags']==eye.prior_excursion(prefix)
                      and labels['outline']==eye.cue(x['sides']) and set(labels)==set(eye.METHODS)
                      and set(tests)==set(eye.TESTS) and len(set(x['images']))==5 and
                      tests['intersection']==(tests['frozen'] and tests['outward']),'changed decision')
                if 'local' in x:
                    v = eye.observe(prefix,x['local'],labels['frozen'])
                    check(v['tests']==tests and v['labels']==labels,'changed support hypothesis')
    earlier = flatten(rows,HISTORY)
    fresh = flatten(rows,PAIRED)
    end = [seq[-1] for g in PAIRED for seq in rows[g].values()]
    check(len(earlier)==127 and len(fresh)==32 and len(end)==8,'missing observations')
    old_ids = {tuple(x['images']) for x in earlier}
    old_geo = {x['history'] for x in earlier}
    tr = [v for g in proof.values() for v in g.values()]
    pairs = paired(rows,proof)
    return dict(history=stats(flatten(rows,shaft.GROUPS)),large=stats(flatten(rows,[LARGE])),
        terminals=stats([v[-1] for v in rows[LARGE].values()]),paired=stats(fresh),endpoints=stats(end),
        unseen_endpoints=stats([v for v in end if tuple(v['images']) not in old_ids]),
        repeated_images=sum(tuple(v['images']) in old_ids for v in fresh),
        repeated_material=sum(v['history'] in old_geo for v in fresh),
        pairs=pairs,starts=len({v['origin'] for v in tr}),matched=sum(v['matched'] for v in pairs.values()),
        recognized=sum(sum(v['recognized']) for v in pairs.values()),
        differing=sum(v['target'][0]!=v['target'][1] for v in pairs.values()),
        min_second_mm=min(v['deep'] for v in tr),max_slip_mm=max(v['drift'] for v in tr),
        steps=383*len(tr),verified_bites=2*len(tr),transactions=sum(v['events'] for v in tr),
        authority=False,qualification=False,independent_trials=0,autonomous_completions=0)


def attempts():
    """Keep first-attempt denominators. Compare only the common exposures of the B runs."""
    cfg = read(isolated.ROOT/'start.json')
    source = cfg['original']
    entries = {}
    initial,second = DATA/isolated.B,isolated.ROOT/isolated.B
    files,repeat = read(initial/'lock.json'),read(second/'lock.json')
    for name,record in source[isolated.B]['cases'].items():
        one,two = (read(dual.evidence(p/name,index,'run.json'))
                   for p,index in ((initial,files),(second,repeat)))
        same = {}
        for k in record['readings']:
            v,w = one[k],two[k]
            keys = ['wide_hash','narrow_hash']
            a,b = v['wide'],w['wide']
            same[k] = dict(pixels=all(v[key]==w[key] for key in keys),
                optical=all(a[key]==b[key] for key in ('raw_action','certificate','interval_mm','s_hat_mm'))
                    and v['narrow']['result']==w['narrow']['result'],
                first=a['action'],repeat=b['action'],raw=a['raw_action'],accepted=[v['accepted'],w['accepted']],
                observer_ms=[a['observer_wall_ms'],b['observer_wall_ms']])
        compare = []
        for tag in one.get('recovery',{}).get('observed',[]):
            compare.append(one[tag]['digest']==two[tag]['digest'])
        entries[name] = dict(visits=same,paired_hd=compare,closures=[one['closures'],two['closures']])
    return dict(original={g:[x['outcome'] for x in v['cases'].values()] for g,v in source.items()},
                matched_reads=entries,original_n=8,replication_n=4,extra_independent_trials=0)


def score(plan,pin,physical):
    isolated.verify(plan)
    with isolated.patch.object(study,'DATA',isolated.Folders()):
        compare(plan,pin,physical)


def compare(plan,pin,physical):
    f = OUT/'paired'
    setup = read(f/'start.json')
    pins = [setup['historical'],*[setup['sources'][k]['images'] for k in PAIRED]]
    check(sha(f/'lock.json')==pin and read(f/'lock.json')==lock(f) and study.fresh(pins)==setup
          and not (OUT/'scores.json').exists(),'changed evidence')
    rows,earlier = prior(pins[0])
    outputs = read(f/'predictions.json')
    check(outputs['fit']['train']==list(shaft.FIT[:-1]),'wrong calibration family')
    proof = {}
    for group,p in zip(PAIRED,physical,strict=True):
        folder = isolated.ROOT/group/'field'
        summary = read(folder/'summary.json')
        check(sha(folder/'summary.json')==p and summary['lock']==sha(folder/'lock.json')
              and summary['physical']==setup['sources'][group]['physical'] and summary['verified']==4
              and summary['reproduced'] and summary['scores']==sha(folder/'scores.json'),
              'incomplete physical evidence')
        tests = read(folder/'scores.json')
        records = rows[group] = {}
        samples = proof[group] = {}
        for n in SLOTS:
            records[n],samples[n] = trajectory(group,n,outputs['series'][group][n],tests[n])
    summary = summarize(rows,proof)
    check(earlier=={k:summary[k] for k in earlier} and study.fresh(pins)==setup
          and read(f/'lock.json')==lock(f),'changed comparison')
    stops = refusals()
    trials = attempts()
    emit(OUT/'scores.json',dict(rows=rows,proof=proof))
    emit(OUT/'summary.json',dict(summary,replication=plan,refusals=stops,attempts=trials,
          diagnostic=sha(Path(refusal.__file__)),history_pin=pins[0],lock=pin,parents=physical,
          scorer=sha(Path(__file__)),scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--score',nargs=4,required=True)
    args = parser.parse_args()
    score(args.score[0],args.score[1],args.score[2:])
